"""
通用文本与 LLM JSON 输出清洗工具（消除多处重复正则提取代码）。
"""

import json
import re
from typing import Any


def extract_json_str(raw_text: str) -> str:
    """从 LLM 输出中提取 JSON 子串（兼容 markdown ```json 代码块与前后解释文本）"""
    text = (raw_text or "").strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """解析 LLM 返回的 JSON 对象"""
    data = json.loads(extract_json_str(raw_text))
    return data if isinstance(data, dict) else {}
