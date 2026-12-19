"""向量存储抽象：ChromaVectorStore 用于运行，InMemoryVectorStore 用于测试。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Union

from .schemas import Chunk, DocumentInfo


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class VectorStore(ABC):
    """向量库接口。BM25 需要全量 chunk，因此额外暴露 all_chunks()。"""

    @abstractmethod
    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """写入切块与对应向量（相同 chunk_id 时覆盖）。"""

    @abstractmethod
    def search(self, query_vector: Sequence[float], top_k: int = 10) -> List[SearchHit]:
        """按余弦相似度返回 Top-K。"""

    @abstractmethod
    def all_chunks(self) -> List[Chunk]:
        """返回全量切块（按 doc_id、position 排序）。"""

    @abstractmethod
    def clear(self) -> None:
        """清空向量库。"""

    def count(self) -> int:
        return len(self.all_chunks())

    def documents(self) -> List[DocumentInfo]:
        """按文档聚合切块数量，用于 GET /documents。"""
        grouped: Dict[str, DocumentInfo] = {}
        for chunk in self.all_chunks():
            info = grouped.get(chunk.doc_id)
            if info is None:
                grouped[chunk.doc_id] = DocumentInfo(
                    doc_id=chunk.doc_id, source=chunk.source, chunks=1
                )
            else:
                grouped[chunk.doc_id] = info.model_copy(
                    update={"chunks": info.chunks + 1}
                )
        return sorted(grouped.values(), key=lambda item: (item.source, item.doc_id))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemoryVectorStore(VectorStore):
    """纯 Python 实现，零依赖，适合测试与小规模数据。"""

    def __init__(self) -> None:
        self._chunks: Dict[str, Chunk] = {}
        self._vectors: Dict[str, List[float]] = {}

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        for chunk, vector in zip(chunks, vectors):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = list(vector)

    def search(self, query_vector: Sequence[float], top_k: int = 10) -> List[SearchHit]:
        if top_k <= 0:
            return []
        hits = [
            SearchHit(chunk=self._chunks[chunk_id], score=_cosine(query_vector, vector))
            for chunk_id, vector in self._vectors.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits[:top_k]

    def all_chunks(self) -> List[Chunk]:
        return sorted(
            self._chunks.values(), key=lambda chunk: (chunk.doc_id, chunk.position)
        )

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()


class ChromaVectorStore(VectorStore):
    """基于 chromadb 的持久化向量库（余弦距离）。"""

    def __init__(
        self,
        persist_dir: Union[str, Path],
        collection_name: str = "rag_doc_qa",
        client=None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        if client is not None:
            self._client = client
        else:
            try:
                import chromadb
            except ImportError as exc:  # pragma: no cover - 依赖缺失路径
                raise RuntimeError(
                    "运行期向量库需要安装 chromadb；测试请使用 InMemoryVectorStore"
                ) from exc
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[[float(value) for value in vector] for vector in vectors],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata() for chunk in chunks],
        )

    def search(self, query_vector: Sequence[float], top_k: int = 10) -> List[SearchHit]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []
        result = self._collection.query(
            query_embeddings=[[float(value) for value in query_vector]],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: List[SearchHit] = []
        for index, chunk_id in enumerate(ids):
            metadata = metadatas[index] or {}
            hits.append(
                SearchHit(
                    chunk=Chunk(
                        doc_id=str(metadata.get("doc_id", "")),
                        source=str(metadata.get("source", "")),
                        section=str(metadata.get("section", "")),
                        chunk_id=str(metadata.get("chunk_id", chunk_id)),
                        text=str(documents[index] or ""),
                        position=int(metadata.get("position", 0) or 0),
                    ),
                    score=1.0 - float(distances[index]),
                )
            )
        return hits

    def all_chunks(self) -> List[Chunk]:
        payload = self._collection.get(include=["documents", "metadatas"])
        documents = payload.get("documents") or []
        metadatas = payload.get("metadatas") or []
        chunks: List[Chunk] = []
        for text, metadata in zip(documents, metadatas):
            metadata = metadata or {}
            chunks.append(
                Chunk(
                    doc_id=str(metadata.get("doc_id", "")),
                    source=str(metadata.get("source", "")),
                    section=str(metadata.get("section", "")),
                    chunk_id=str(metadata.get("chunk_id", "")),
                    text=str(text or ""),
                    position=int(metadata.get("position", 0) or 0),
                )
            )
        return sorted(chunks, key=lambda chunk: (chunk.doc_id, chunk.position))

    def clear(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # 集合不存在时忽略
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )


def create_vector_store(settings) -> VectorStore:
    return ChromaVectorStore(
        persist_dir=settings.chroma_dir, collection_name=settings.chroma_collection
    )
