"""混合检索：向量检索 + BM25 关键词检索，使用 RRF 融合。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .embeddings import EmbeddingProvider
from .schemas import Chunk, RetrievedChunk
from .text_utils import tokenize
from .vector_store import SearchHit, VectorStore

logger = logging.getLogger(__name__)


class BM25Index:
    """对全量切块建立 BM25 索引。"""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self._bm25 = None
        if self.chunks:
            try:
                from rank_bm25 import BM25Okapi
            except ImportError as exc:  # pragma: no cover - 依赖缺失路径
                raise RuntimeError("BM25 检索需要安装 rank-bm25") from exc
            corpus = [tokenize(chunk.text) for chunk in self.chunks]
            # 全部为空 token 时 BM25 无法计算（avgdl=0），直接跳过索引
            if any(corpus):
                self._bm25 = BM25Okapi(corpus, k1=k1, b=b)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        if self._bm25 is None or top_k <= 0:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        scored = [
            (self.chunks[index], float(score))
            for index, score in enumerate(scores)
            if float(score) > 0.0
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]


@dataclass
class RetrievalOutcome:
    """检索结果与拒答判断所需的最大向量相似度。"""

    results: List[RetrievedChunk]
    max_vector_score: float
    vector_hits: int = 0
    bm25_hits: int = 0


class HybridRetriever:
    """向量 Top-N + BM25 Top-N，RRF(k=60) 融合后返回 Top-K。"""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        rrf_k: int = 60,
        vector_top_n: int = 10,
        bm25_top_n: int = 10,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.rrf_k = max(rrf_k, 1)
        self.vector_top_n = max(vector_top_n, 1)
        self.bm25_top_n = max(bm25_top_n, 1)
        self._bm25: Optional[BM25Index] = None

    def invalidate(self) -> None:
        """写入新文档后失效 BM25 缓存。"""
        self._bm25 = None

    def _get_bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.vector_store.all_chunks())
        return self._bm25

    def retrieve(self, question: str, top_k: int = 5) -> RetrievalOutcome:
        question = (question or "").strip()
        if not question or top_k <= 0:
            return RetrievalOutcome(results=[], max_vector_score=0.0)

        query_vector = self.embedding_provider.embed_query(question)
        vector_hits: List[SearchHit] = self.vector_store.search(
            query_vector, self.vector_top_n
        )
        bm25_hits = self._get_bm25().search(question, self.bm25_top_n)

        max_vector_score = max((hit.score for hit in vector_hits), default=0.0)

        fused: Dict[str, Dict[str, object]] = {}

        def accumulate(hit: Chunk, rank: int, field: str, score: float) -> None:
            entry = fused.setdefault(
                hit.chunk_id,
                {
                    "chunk": hit,
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "fusion_score": 0.0,
                },
            )
            entry[field] = score
            entry["fusion_score"] = float(entry["fusion_score"]) + 1.0 / (
                self.rrf_k + rank
            )

        for rank, hit in enumerate(vector_hits, start=1):
            accumulate(hit.chunk, rank, "vector_score", hit.score)
        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            accumulate(chunk, rank, "bm25_score", score)

        ranked = sorted(
            fused.values(),
            key=lambda entry: (
                -float(entry["fusion_score"]),
                -float(entry["vector_score"]),
                str(entry["chunk"].chunk_id),
            ),
        )[:top_k]

        results = [
            RetrievedChunk(
                source=entry["chunk"].source,
                section=entry["chunk"].section,
                chunk_id=entry["chunk"].chunk_id,
                text=entry["chunk"].text,
                vector_score=float(entry["vector_score"]),
                bm25_score=float(entry["bm25_score"]),
                fusion_score=float(entry["fusion_score"]),
            )
            for entry in ranked
        ]
        logger.debug(
            "retrieve question_len=%d vector_hits=%d bm25_hits=%d max_vector=%.4f",
            len(question),
            len(vector_hits),
            len(bm25_hits),
            max_vector_score,
        )
        return RetrievalOutcome(
            results=results,
            max_vector_score=max_vector_score,
            vector_hits=len(vector_hits),
            bm25_hits=len(bm25_hits),
        )
