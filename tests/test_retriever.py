"""混合检索测试：Top-K、字段完整性、RRF 融合与空库行为。"""

from __future__ import annotations

from typing import List

from rag_doc_qa.chunking import chunk_document
from rag_doc_qa.embeddings import (
    FakeEmbeddingProvider,
    LocalEmbeddingProvider,
    create_embedding_provider,
)
from rag_doc_qa.retriever import HybridRetriever
from rag_doc_qa.schemas import Chunk
from rag_doc_qa.vector_store import InMemoryVectorStore

DOCS = [
    (
        "travel.md",
        "# 住宿标准\n\n一线城市出差住宿费每晚不超过 600 元，省会城市不超过 450 元。",
    ),
    (
        "security.md",
        "# 密码管理\n\n公司账号密码长度不少于 12 位，每 90 天更换一次密码。",
    ),
    (
        "leave.md",
        "# 年假\n\n员工累计工作满 1 年不满 10 年的，年休假为 5 天。",
    ),
]


def _build_store() -> InMemoryVectorStore:
    embedder = FakeEmbeddingProvider(dim=128)
    store = InMemoryVectorStore()
    chunks: List[Chunk] = []
    for source, text in DOCS:
        chunks.extend(
            chunk_document(text, doc_id=source.split(".")[0], source=source, chunk_size=800, overlap=100)
        )
    store.add(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    return store


def _build_retriever() -> HybridRetriever:
    return HybridRetriever(
        vector_store=_build_store(),
        embedding_provider=FakeEmbeddingProvider(dim=128),
        rrf_k=60,
        vector_top_n=3,
        bm25_top_n=3,
    )


def test_hybrid_retrieval_returns_relevant_document_first() -> None:
    outcome = _build_retriever().retrieve("一线城市出差住宿费每晚多少钱", top_k=3)
    assert outcome.results
    top = outcome.results[0]
    assert top.source == "travel.md"
    assert top.section == "住宿标准"
    assert 0.0 < top.vector_score <= 1.0
    assert top.bm25_score > 0.0
    assert top.fusion_score > 0.0
    assert outcome.max_vector_score >= top.vector_score - 1e-9


def test_bm25_keyword_match_finds_it_security_document() -> None:
    outcome = _build_retriever().retrieve("密码多久更换一次", top_k=3)
    assert outcome.results
    assert outcome.results[0].source == "security.md"
    assert outcome.results[0].bm25_score > 0.0


def test_results_respect_top_k_and_contain_all_score_fields() -> None:
    outcome = _build_retriever().retrieve("年假有几天", top_k=2)
    assert len(outcome.results) <= 2
    for item in outcome.results:
        payload = item.model_dump()
        for field in (
            "source",
            "section",
            "chunk_id",
            "text",
            "vector_score",
            "bm25_score",
            "fusion_score",
        ):
            assert field in payload


def test_empty_store_returns_empty_outcome() -> None:
    retriever = HybridRetriever(
        vector_store=InMemoryVectorStore(),
        embedding_provider=FakeEmbeddingProvider(dim=64),
    )
    outcome = retriever.retrieve("年假有几天", top_k=3)
    assert outcome.results == []
    assert outcome.max_vector_score == 0.0


def test_retriever_fusion_orders_by_fusion_score() -> None:
    outcome = _build_retriever().retrieve("年假 5 天 密码 12 位", top_k=3)
    scores = [item.fusion_score for item in outcome.results]
    assert scores == sorted(scores, reverse=True)


def test_local_embedding_provider_resolves_onnx_repo(settings) -> None:
    local_settings = settings.with_overrides(
        embedding_provider="local",
        embedding_onnx_file="onnx/model_quint8_avx2.onnx",
    )
    provider = create_embedding_provider(local_settings)

    assert isinstance(provider, LocalEmbeddingProvider)
    assert provider.repo_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert provider.onnx_file == "onnx/model_quint8_avx2.onnx"
    assert provider.batch_size == local_settings.embedding_batch_size
    assert provider.pooling == "mean"
