"""pytest 公共 fixture：全部使用 fake provider，完全离线。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra_path in (PROJECT_ROOT / "src", PROJECT_ROOT / "eval"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from rag_doc_qa.config import Settings  # noqa: E402
from rag_doc_qa.embeddings import FakeEmbeddingProvider  # noqa: E402
from rag_doc_qa.generator import (  # noqa: E402
    ExtractiveGenerator,
    LLMAnswerGenerator,
)
from rag_doc_qa.llm import FakeLLM  # noqa: E402
from rag_doc_qa.pipeline import RAGPipeline  # noqa: E402
from rag_doc_qa.vector_store import InMemoryVectorStore  # noqa: E402

SAMPLE_TEXT = """# 年假

员工入职满一年后可享受 5 天年假，未休完年假可顺延至次年 3 月 31 日。

# 病假

请病假需要提供医院出具的病假证明，超过 7 天需人力资源部备案。

# 密码管理

公司账号密码长度不少于 12 位，每 90 天更换一次。
"""


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """隔离的测试配置：fake embedding + fake LLM，数据目录指向 tmp_path。"""
    return Settings.from_env(env={}).with_overrides(
        llm_provider="fake",
        embedding_provider="fake",
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        chunk_size=200,
        chunk_overlap=20,
        top_k=3,
        vector_top_n=5,
        bm25_top_n=5,
        refusal_min_vector_score=0.25,
        fallback_to_extractive=True,
    )


@pytest.fixture()
def embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(dim=128)


def make_pipeline(
    settings: Settings,
    embedding_provider=None,
    generator=None,
    fallback_generator="default",
    vector_store=None,
) -> RAGPipeline:
    """构造测试用流水线（默认 fake LLM + 抽取式降级）。"""
    embedder = embedding_provider or FakeEmbeddingProvider(dim=settings.fake_embedding_dim)
    main_generator = generator or LLMAnswerGenerator(
        FakeLLM(), max_citations=settings.max_citations
    )
    if fallback_generator == "default":
        fallback = ExtractiveGenerator(max_citations=settings.max_citations)
    else:
        fallback = fallback_generator
    return RAGPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=vector_store or InMemoryVectorStore(),
        generator=main_generator,
        fallback_generator=fallback,
    )


@pytest.fixture()
def pipeline(settings: Settings) -> RAGPipeline:
    instance = make_pipeline(settings)
    instance.ingest_text(SAMPLE_TEXT, "policy.md")
    return instance


@pytest.fixture()
def ingested_chunks() -> List[str]:
    return SAMPLE_TEXT.strip().split("\n\n")
