"""
轻量 GraphRAG 实体与关系抽取器。
优先使用可配置 LLM 抽取文档切片中的核心实体与语义关系；
当未配置 LLM（GRAPH_USE_LLM=false）或调用失败时，自动降级为规则抽取，确保入库链路高可用。
"""

import json
import os
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from app.core.logger_handler import logger
from app.utils.prompt_loader import load_prompt

_TECH_TERM_PATTERN = re.compile(
    r"\b[A-Z][A-Za-z0-9_.\-]{1,24}\b|《([^》]{2,20})》|「([^」]{2,20})」"
)
_RELATION_SENTENCE_PATTERN = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9_\-]{2,16})(?:基于|使用|依赖|包含|采用|集成|连接|构建|支持)([\u4e00-\u9fa5A-Za-z0-9_\-]{2,16})"
)


class EntityExtractor:
    """文档切片实体与关系抽取器"""

    def __init__(self, chat_model=None, use_llm: bool | None = None):
        self.use_llm = (
            use_llm
            if use_llm is not None
            else os.getenv("GRAPH_USE_LLM", "true").lower() == "true"
        )
        self._chat_model = chat_model
        self.max_chunks = int(os.getenv("GRAPH_MAX_CHUNKS_PER_DOC", "20"))
        try:
            self._prompt_template = load_prompt("entity_extract_prompt")
        except Exception:
            self._prompt_template = (
                "请从以下文本中抽取核心实体和关系，严格输出JSON "
                '{{"entities":[{{"name":"","type":"concept","description":""}}],'
                '"relations":[{{"source":"","target":"","relation":""}}]}}：\n{text}'
            )

    def _get_chat_model(self):
        if not self.use_llm:
            return None
        if self._chat_model is not None:
            return self._chat_model
        try:
            from app.core.background_init import init_manager

            if init_manager.chat_model is not None:
                self._chat_model = init_manager.chat_model
                return self._chat_model
        except Exception:
            pass
        try:
            from app.utils.factory import ChatModelFactory

            self._chat_model = ChatModelFactory().generator()
            return self._chat_model
        except Exception as e:
            logger.warning(f"【GraphRAG】初始化抽取 LLM 失败，将降级为规则抽取: {e}")
            return None

    @staticmethod
    def _extract_json_block(raw_text: str) -> dict[str, Any]:
        from app.utils.text_utils import parse_llm_json

        data = parse_llm_json(raw_text)
        return {
            "entities": data.get("entities", []) if isinstance(data.get("entities"), list) else [],
            "relations": data.get("relations", []) if isinstance(data.get("relations"), list) else [],
        }

    @staticmethod
    def _heuristic_extract(text: str) -> dict[str, list[dict[str, str]]]:
        """无 LLM 或调用异常时的轻量规则兜底抽取"""
        entity_names: list[str] = []
        seen: set[str] = set()

        for match in _TECH_TERM_PATTERN.finditer(text):
            term = (match.group(1) or match.group(2) or match.group(0)).strip()
            if len(term) < 2 or term.isdigit() or term in seen:
                continue
            seen.add(term)
            entity_names.append(term)
            if len(entity_names) >= 8:
                break

        relations: list[dict[str, str]] = []
        for match in _RELATION_SENTENCE_PATTERN.finditer(text):
            src, tgt = match.group(1).strip(), match.group(2).strip()
            if src == tgt or len(src) < 2 or len(tgt) < 2:
                continue
            for name in (src, tgt):
                if name not in seen:
                    seen.add(name)
                    entity_names.append(name)
            rel_word = match.group(0)[len(src) : len(match.group(0)) - len(tgt)]
            relations.append({"source": src, "target": tgt, "relation": rel_word or "关联"})
            if len(relations) >= 10:
                break

        # 若仅有多个实体但未匹配到显式动词，则建立相邻共现关系
        if not relations and len(entity_names) >= 2:
            for idx in range(min(len(entity_names) - 1, 5)):
                relations.append(
                    {
                        "source": entity_names[idx],
                        "target": entity_names[idx + 1],
                        "relation": "共现",
                    }
                )

        entities = [
            {"name": name, "type": "concept", "description": ""}
            for name in entity_names[:10]
        ]
        return {"entities": entities, "relations": relations}

    def extract_from_text_sync(self, text: str) -> dict[str, list[dict[str, str]]]:
        """同步抽取单段文本的实体与关系（供 Celery Worker 调用）"""
        cleaned = (text or "").strip()
        if len(cleaned) < 10:
            return {"entities": [], "relations": []}

        model = self._get_chat_model()
        if model is not None:
            try:
                prompt = self._prompt_template.format(text=cleaned[:1500])
                resp = model.invoke([HumanMessage(content=prompt)])
                raw = resp.content if hasattr(resp, "content") else str(resp)
                parsed = self._extract_json_block(str(raw))
                if parsed["entities"] or parsed["relations"]:
                    return parsed
            except Exception as e:
                logger.warning(f"【GraphRAG】LLM 实体抽取失败，降级为规则抽取: {e}")

        return self._heuristic_extract(cleaned)

    def extract_from_documents_sync(
        self, documents: list[Document]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """批量从文档切片抽取并去重合并实体与关系"""
        entities_map: dict[str, dict[str, str]] = {}
        relations_seen: set[tuple[str, str, str]] = set()
        relations_list: list[dict[str, str]] = []

        for doc in documents[: self.max_chunks]:
            extracted = self.extract_from_text_sync(doc.page_content)
            for ent in extracted.get("entities", []):
                name = str(ent.get("name", "")).strip()
                if not name:
                    continue
                if name not in entities_map:
                    entities_map[name] = {
                        "name": name,
                        "type": str(ent.get("type", "concept")).strip() or "concept",
                        "description": str(ent.get("description", "")).strip(),
                    }
                elif not entities_map[name]["description"] and ent.get("description"):
                    entities_map[name]["description"] = str(ent["description"]).strip()

            for rel in extracted.get("relations", []):
                src = str(rel.get("source", "")).strip()
                tgt = str(rel.get("target", "")).strip()
                rel_label = str(rel.get("relation", "关联")).strip() or "关联"
                if not src or not tgt or src == tgt:
                    continue
                for node_name in (src, tgt):
                    if node_name not in entities_map:
                        entities_map[node_name] = {
                            "name": node_name,
                            "type": "concept",
                            "description": "",
                        }
                key = (src, tgt, rel_label)
                if key not in relations_seen:
                    relations_seen.add(key)
                    relations_list.append(
                        {"source": src, "target": tgt, "relation": rel_label}
                    )

        return list(entities_map.values()), relations_list
