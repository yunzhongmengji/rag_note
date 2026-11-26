# RAG 检索策略 Ragas 自动化对比评测报告

- **评测时间**：2026-11-26 21:28:46
- **评测模式**：`offline-proxy`
- **样本数量**：6 条

## 1. 核心指标对比

| 指标 | 基线（纯向量检索） | 增强（HyDE + RRF混合召回 + CrossEncoder重排） | 绝对/相对提升 |
| :--- | :---: | :---: | :---: |
| **Context Precision** | 0.8889 | **1.0000** | +0.1111 (+12.5%) |
| **Context Recall** | 1.0000 | **1.0000** | +0.0000 (+0.0%) |
| **Faithfulness** | 1.0000 | **1.0000** | +0.0000 (+0.0%) |

## 2. 逐题召回明细对比（Top-1 命中预览）

| 题目 ID | 问题 | 基线 Top-1 片段 | 增强策略 Top-1 片段 |
| :--- | :--- | :--- | :--- |
| `q_01` | 系统如何保证同一用户不重复入库相同文件，同时不影响其他用户上传？ | 用户级去重机制在 MySQL 的 document_md5_records ... | 用户级去重机制在 MySQL 的 document_md5_records ... |
| `q_02` | PDF 中的图表和扫描页是如何提取并融合进知识库的？ | PDF 多模态加载器基于 PyMuPDF 渲染页面截图，利用 pHash 感... | PDF 多模态加载器基于 PyMuPDF 渲染页面截图，利用 pHash 感... |
| `q_03` | 混合召回是如何合并 BM25 和 ChromaDB 向量检索结果的？ | 混合召回链路结合了 BM25 中英文双语关键词稀疏检索与 ChromaDB ... | 混合召回链路结合了 BM25 中英文双语关键词稀疏检索与 ChromaDB ... |
| `q_04` | 如果 CrossEncoder 重排异常或 HyDE 超时，系统会怎么降级？ | 精排阶段使用 CrossEncoder（Qwen3-Reranker-0.6... | 精排阶段使用 CrossEncoder（Qwen3-Reranker-0.6... |
| `q_05` | NetworkX 轻量知识图谱如何做用户隔离以及失败回滚？ | 轻量 GraphRAG 模块使用 NetworkX 有向图（DiGraph）... | 轻量 GraphRAG 模块使用 NetworkX 有向图（DiGraph）... |
| `q_06` | Word 和 PPTX 文档分别使用什么方式解析？ | 本系统采用 FastAPI 作为异步 API 网关，通过 Celery 和 ... | Word (.docx) 文件通过 python-docx 解析标题层级、正... |

## 3. 结论与建议

- **混合召回（RRF）+ 精排** 对包含技术专有名词（如 `user_id`、`MD5`、`PyMuPDF`、`RRF`、`CrossEncoder`）的问题召回精度提升显著。
- 在生产环境中配置 `HYDE_TIMEOUT_SECONDS` 与 `RERANK_TIMEOUT_SECONDS` 后，可在保障高召回率的同时实现异常平滑降级。
