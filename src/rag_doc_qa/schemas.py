"""领域模型与 API 数据结构（Pydantic）。"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """切块结果，同时作为向量库/BM25 的最小存储单元。"""

    doc_id: str = Field(..., description="文档唯一标识（由内容哈希生成）")
    source: str = Field(..., description="文档名，如 leave_policy.md")
    section: str = Field(..., description="章节标题，如 年假")
    chunk_id: str = Field(..., description="切块唯一标识")
    text: str = Field(..., description="切块文本")
    position: int = Field(default=0, description="切块在文档内的序号，从 0 开始")

    def metadata(self) -> Dict[str, object]:
        """展平的元数据，可直接写入 Chroma。"""
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "position": int(self.position),
        }


class RetrievedChunk(BaseModel):
    """检索结果：包含三路分数，便于前端展示与评估。"""

    source: str
    section: str
    chunk_id: str
    text: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    fusion_score: float = 0.0


class Citation(BaseModel):
    """引用来源，由程序根据检索片段 metadata 构造，不信任 LLM 输出。"""

    source: str
    section: str
    chunk_id: str
    text: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    citations: List[Citation] = Field(default_factory=list)
    retrieved: List[RetrievedChunk] = Field(default_factory=list)
    generator: str
    degraded: bool = False


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    chunks: int
    status: str = "indexed"
    message: Optional[str] = None


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    chunks: int


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "ok"
