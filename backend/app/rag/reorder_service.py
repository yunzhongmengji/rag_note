import asyncio
import os
from typing import Any

from dotenv import load_dotenv

from app.core.logger_handler import logger

# 加载环境变量
load_dotenv()

'''ReorderService 使用 CrossEncoder 对初步召回的候选文档进行问题级精确打分，弥补向量相似度和关键词排序较粗糙的问题，并在重排失败时退回原检索结果'''

def find_model_path(base_path: str) -> str:
    if os.path.exists(os.path.join(base_path, 'config.json')):
        return base_path

    for root, dirs, files in os.walk(base_path):
        if 'config.json' in files:
            return root

    logger.info(f"✅ 模型路径：{base_path}")
    logger.info(f"✅ 模型路径：{root}")
    return base_path


def check_and_download_reranker_model() -> None:
    """检查并重排序模型，在FastAPI启动时执行"""
    from modelscope import snapshot_download
    from tqdm import tqdm

    LOCAL_MODEL_PATH = os.getenv("RERANKER_MODEL_PATH", "./data/models/Qwen3-Reranker-0.6B")
    MODELSCOPE_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"

    try:
        if os.path.exists(LOCAL_MODEL_PATH) and os.path.isdir(LOCAL_MODEL_PATH):
            logger.info(f"✅ 检测到本地重排序模型：{LOCAL_MODEL_PATH}")
        else:
            logger.warning(f"⚠️  本地模型未找到：{LOCAL_MODEL_PATH}")
            logger.info(f"🔄 开始从魔搭社区下载模型：{MODELSCOPE_MODEL_NAME}")

            os.makedirs(LOCAL_MODEL_PATH, exist_ok=True)

            with tqdm(total=100, desc='下载模型', leave=True, bar_format='{l_bar}{bar}| {n_fmt}%') as pbar:
                pbar.update(10)
                snapshot_download(
                    model_id=MODELSCOPE_MODEL_NAME,
                    cache_dir=LOCAL_MODEL_PATH,
                    revision='master'
                )
                pbar.update(90)

            logger.info(f"✅ 模型下载完成，保存路径：{LOCAL_MODEL_PATH}")

    except Exception as e:
        logger.error(f"❌ 模型检查失败: {str(e)}")
        raise RuntimeError(f"重排序模型检查失败: {str(e)}")


class ReorderService:
    """文档重排序服务"""

    def __init__(self):
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

        self.LOCAL_MODEL_PATH = os.getenv("RERANKER_MODEL_PATH", "./data/models/Qwen3-Reranker-0.6B")
        self.MODELSCOPE_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
        self.enabled = os.getenv("RERANK_ENABLED", "true").lower() == "true"
        self.timeout_seconds = float(os.getenv("RERANK_TIMEOUT_SECONDS", "15.0"))
        self._model = None

    def _predict_sync(self, model, pairs: list[tuple[str, str]]):
        import torch

        with torch.no_grad():
            return model.predict(pairs, batch_size=1)

    @staticmethod
    def _build_degraded_result(
        documents: list[str], reason: str, top_k: int | None = None
    ) -> dict[str, Any]:
        sliced = documents[:top_k] if top_k is not None else documents
        return {
            "success": False,
            "degraded": True,
            "degrade_reason": reason,
            "documents": [
                {"document": doc, "similarity": 0.0, "degraded": True}
                for doc in sliced
            ],
            "error": reason,
        }

    async def _get_model(self):
        """懒加载模型实例"""
        from sentence_transformers import CrossEncoder

        if self._model is None:
            actual_model_path = find_model_path(self.LOCAL_MODEL_PATH)
            logger.info(f"✅ 加载重排序模型：{actual_model_path}")
            self._model = await asyncio.to_thread(
                CrossEncoder,
                actual_model_path,
                max_length=512,
                device=self.device,
                local_files_only=True,
            )
            self._model.eval()
            logger.info(f"✅ 模型加载成功，使用设备：{self.device}")
        return self._model

    @property
    async def model(self):
        """获取模型实例（懒加载）"""
        return await self._get_model()

    async def reorder_documents(
        self,
        query: str,
        documents: list[str],
        thinking_callback=None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        对文档进行重排序（内置开关、超时控制与异常自动平滑降级）。
        :return: {"success": bool, "degraded": bool, "degrade_reason": str, "documents": List[Dict], "error": str}
        """
        if not documents:
            return {
                "success": True,
                "degraded": False,
                "degrade_reason": "",
                "documents": [],
                "error": "",
            }

        if not self.enabled:
            reason = "CrossEncoder 重排已通过配置关闭（RERANK_ENABLED=false），保持混合召回原序"
            logger.info(f"【重排序降级】{reason}")
            return self._build_degraded_result(documents, reason, top_k=top_k)

        try:
            if thinking_callback:
                await thinking_callback({
                    "type": "thinking",
                    "stage": "reorder",
                    "content": f"正在计算 {len(documents)} 个文档的相关性分数..."
                })

            pairs = [(query, doc) for doc in documents]
            model = await asyncio.wait_for(self.model, timeout=self.timeout_seconds)
            scores = await asyncio.wait_for(
                asyncio.to_thread(self._predict_sync, model, pairs),
                timeout=self.timeout_seconds,
            )

            scored_documents = []
            for doc, score in zip(documents, scores):
                scored_documents.append({
                    "document": doc,
                    "similarity": float(score),
                })
                logger.info(f"【重排序服务】文档相似度分数: {score:.4f}")

            if thinking_callback:
                score_details = []
                for i, (doc, score) in enumerate(zip(documents, scores), 1):
                    score_details.append({
                        "index": i,
                        "score": round(float(score), 4),
                        "preview": doc[:100] + "..." if len(doc) > 100 else doc,
                    })
                await thinking_callback({
                    "type": "thinking",
                    "stage": "reorder",
                    "content": f"已计算完成 {len(documents)} 个文档的相关性分数，按分数降序排序",
                    "details": {"scores": score_details},
                })

            sorted_docs = sorted(scored_documents, key=lambda x: x["similarity"], reverse=True)
            if top_k is not None:
                sorted_docs = sorted_docs[:top_k]
            logger.info(f"【重排序服务】文档重排序成功，返回 {len(sorted_docs)} 个文档")

            return {
                "success": True,
                "degraded": False,
                "degrade_reason": "",
                "documents": sorted_docs,
                "error": "",
            }
        except TimeoutError:
            reason = f"CrossEncoder 推理超时（>{self.timeout_seconds}s），自动降级为混合召回原序"
            logger.warning(f"【重排序降级】{reason}")
            return self._build_degraded_result(documents, reason, top_k=top_k)
        except Exception as e:
            reason = f"CrossEncoder 推理异常（{e}），自动降级为混合召回原序"
            logger.warning(f"【重排序降级】{reason}")
            return self._build_degraded_result(documents, reason, top_k=top_k)

    @staticmethod
    async def format_reorder_result(sorted_docs: list[dict]) -> str:
        """
        格式化重排序结果
        :param sorted_docs: 重排序后的文档列表
        :return: 格式化后的字符串
        """
        formatted_result = "重排序后的文档列表：\n"
        for i, doc in enumerate(sorted_docs, 1):
            formatted_result += f"{i}. 相似度: {doc.get('similarity', 0):.4f}\n"
            formatted_result += f"   内容: {doc.get('document', '')}\n\n"
        return formatted_result


# 全局重排序服务实例
reorder_service = ReorderService()
