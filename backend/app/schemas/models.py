
from pydantic import BaseModel


class QueryRequest(BaseModel):
    """查询请求模型"""
    session_id: str | None = None
    query: str


class RAGRequest(BaseModel):
    """RAG检索请求模型"""
    query: str


class SessionResponse(BaseModel):
    """会话响应模型"""
    session_id: str
    history: list[tuple[str, str]]


class RAGResponse(BaseModel):
    """RAG检索响应模型"""
    response: str


class ReorderRequest(BaseModel):
    """重排序请求模型"""
    query: str
    documents: list[str]


class ReorderResponse(BaseModel):
    """重排序响应模型"""
    documents: list[dict]


class KnowledgeDocument(BaseModel):
    """知识库文档信息模型"""
    id: str
    filename: str
    original_filename: str | None = None
    user_id: str | None = None
    chunk_count: int
    preview: str
    created_at: str | None = None


class KnowledgeListResponse(BaseModel):
    """知识库文档列表响应模型"""
    documents: list[KnowledgeDocument]
    total_count: int


class ChunkDetail(BaseModel):
    """
    文档切片详情（含对应图片）。
    images 字段保存该切片所涉及的所有图片URL，前端可据此在切片旁边展示图片。
    """
    chunk_id: str
    index: int
    content: str
    page: int | None = None
    images: list[str] = []


class KnowledgeDocumentDetail(BaseModel):
    """
    知识库文档详情响应模型。
    相比旧版本新增了 chunks（切片级详情，包含每段文本对应的图片）和 images（文档全量图片列表）字段，
    前端可以在文档详情页同时展示文本和图片。
    """
    id: str
    filename: str
    user_id: str | None = None
    chunk_count: int
    content: str
    chunks: list[ChunkDetail] = []
    images: list[str] = []
    created_at: str | None = None


class ChunkInfo(BaseModel):
    """
    文档切片信息模型。
    images 字段保存该切片关联的图片URL，前端在"查看切片"页面中可以按切片展示对应的图片。
    """
    chunk_id: str
    index: int
    content: str
    metadata: dict
    images: list[str] = []


class DocumentChunksResponse(BaseModel):
    """文档切片列表响应模型"""
    filename: str
    total_chunks: int
    chunks: list[ChunkInfo]


class MD5Record(BaseModel):
    """MD5记录模型"""
    md5: str
    filename: str | None = None
    original_filename: str | None = None
    upload_time: str | None = None


class MD5ListResponse(BaseModel):
    """MD5记录列表响应模型"""
    records: list[MD5Record]
    total_count: int


class NoteCreate(BaseModel):
    """创建笔记请求模型"""
    title: str
    content: str


class NoteUpdate(BaseModel):
    """更新笔记请求模型（所有字段可选）"""
    title: str | None = None
    content: str | None = None


class NoteResponse(BaseModel):
    """笔记响应模型"""
    id: str
    user_id: str
    title: str
    content: str
    tags: list[str] | None = None
    category: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class NoteListResponse(BaseModel):
    """笔记列表响应模型"""
    notes: list[NoteResponse]
    total_count: int


class NoteSearchRequest(BaseModel):
    """笔记搜索请求模型"""
    query: str


class RelatedNoteItem(BaseModel):
    """关联笔记项模型"""
    id: str
    title: str
    content_preview: str
    similarity: float
    source: str  # 来源：knowledge_base 或 note


class RelatedNotesResponse(BaseModel):
    """关联笔记列表响应模型"""
    notes: list[RelatedNoteItem]


class PageRequest(BaseModel):
    """分页请求模型"""
    page: int = 1
    page_size: int = 20
    category: str | None = None
    tag: str | None = None


class AsyncUploadResponse(BaseModel):
    """异步文档上传响应模型"""
    task_id: str
    md5: str
    filename: str
    status: str
    message: str


class DocumentTaskResponse(BaseModel):
    """异步文档入库任务状态模型"""
    task_id: str
    user_id: str
    md5: str
    filename: str
    status: str
    progress: int
    chunk_count: int = 0
    graph_nodes: int = 0
    graph_edges: int = 0
    error_message: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class DocumentTaskListResponse(BaseModel):
    """用户异步任务列表响应模型"""
    tasks: list[DocumentTaskResponse]
    total_count: int


class GraphStatsResponse(BaseModel):
    """用户知识图谱统计模型"""
    user_id: str
    node_count: int
    edge_count: int
    top_entities: list[dict] = []
    graph_json_exists: bool = False
    graphml_exists: bool = False


class GraphSubgraphResponse(BaseModel):
    """用户知识图谱子图检索响应模型"""
    query: str
    nodes: list[dict] = []
    edges: list[dict] = []
    triples: list[str] = []


class SessionCreateRequest(BaseModel):
    """创建新对话会话请求模型"""
    title: str | None = "新的对话"


class SessionCreateResponse(BaseModel):
    """创建新对话会话响应模型"""
    session_id: str
    user_id: str
    title: str


class ConfirmActionRequest(BaseModel):
    """LangGraph 人工确认恢复执行请求模型"""
    session_id: str
    approved: bool
    feedback: str | None = None
    modified_title: str | None = None
    modified_content: str | None = None


class AutocompleteRequest(BaseModel):
    """内联补全请求模型"""
    context: str


class AssistRequest(BaseModel):
    """写作辅助请求模型"""
    content: str
    action: str = "continue"
