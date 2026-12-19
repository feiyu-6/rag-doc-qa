"""RAG 流水线：解析 -> 切块 -> embedding -> 索引 -> 混合检索 -> 生成/拒答。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from .chunking import chunk_document
from .config import Settings, get_settings
from .embeddings import EmbeddingProvider, create_embedding_provider
from .generator import (
    AnswerGenerator,
    ExtractiveGenerator,
    GenerationError,
    create_generator,
)
from .ingest import (
    SUPPORTED_EXTENSIONS,
    parse_document,
    parsed_to_chunks,
    save_upload,
)
from .llm import LLMClient
from .retriever import HybridRetriever
from .schemas import Citation, DocumentInfo, QueryResponse
from .vector_store import VectorStore, create_vector_store

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    source: str
    chunks: int


class RAGPipeline:
    """把各组件装配成可复用的问答流水线，API、UI、评估脚本共用同一实现。"""

    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        generator: AnswerGenerator,
        fallback_generator: Optional[AnswerGenerator] = None,
        retriever: Optional[HybridRetriever] = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.generator = generator
        self.fallback_generator = fallback_generator
        self.retriever = retriever or HybridRetriever(
            vector_store=vector_store,
            embedding_provider=embedding_provider,
            rrf_k=settings.rrf_k,
            vector_top_n=settings.vector_top_n,
            bm25_top_n=settings.bm25_top_n,
        )

    # ------------------------------------------------------------------ ingest
    def ingest_text(self, text: str, source: str) -> IngestResult:
        """直接对文本切块入库（评估脚本/测试使用）。"""
        text = (text or "").strip()
        if not text:
            raise ValueError("文档内容为空")
        from .ingest import compute_doc_id

        doc_id = compute_doc_id(source, text)
        chunks = chunk_document(
            text=text,
            doc_id=doc_id,
            source=source,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("未能从文档中切分出任何片段")
        vectors = self.embedding_provider.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, vectors)
        self.retriever.invalidate()
        logger.info("ingested source=%s doc_id=%s chunks=%d", source, doc_id, len(chunks))
        return IngestResult(doc_id=doc_id, source=source, chunks=len(chunks))

    def ingest_file(
        self, path: Union[str, Path], source: Optional[str] = None
    ) -> IngestResult:
        parsed = parse_document(path, source=source)
        chunks = parsed_to_chunks(
            parsed,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("未能从文档中切分出任何片段")
        vectors = self.embedding_provider.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, vectors)
        self.retriever.invalidate()
        logger.info(
            "ingested source=%s doc_id=%s chunks=%d", parsed.source, parsed.doc_id, len(chunks)
        )
        return IngestResult(doc_id=parsed.doc_id, source=parsed.source, chunks=len(chunks))

    def ingest_bytes(self, filename: str, data: bytes) -> IngestResult:
        """保存上传文件并入库。"""
        if not data:
            raise ValueError("上传文件为空")
        path = save_upload(filename, data, self.settings.uploads_dir)
        return self.ingest_file(path, source=Path(filename).name)

    def ingest_directory(self, docs_dir: Union[str, Path]) -> List[IngestResult]:
        results: List[IngestResult] = []
        for path in sorted(Path(docs_dir).iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(path, source=path.name))
        return results

    # ------------------------------------------------------------------- query
    def query(self, question: str, top_k: Optional[int] = None) -> QueryResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")
        k = int(top_k or self.settings.top_k)
        outcome = self.retriever.retrieve(question, top_k=k)

        # 拒答判断在调用 LLM 之前完成，避免无意义的 token 消耗
        if (
            not outcome.results
            or outcome.max_vector_score < self.settings.refusal_min_vector_score
        ):
            logger.info(
                "refused question_len=%d max_vector=%.4f threshold=%.4f",
                len(question),
                outcome.max_vector_score,
                self.settings.refusal_min_vector_score,
            )
            return QueryResponse(
                answer=self.settings.refusal_answer,
                refused=True,
                citations=[],
                retrieved=outcome.results,
                generator=self.generator.name,
                degraded=False,
            )

        try:
            generated = self.generator.generate(question, outcome.results)
            generator_name = self.generator.name
            degraded = False
        except GenerationError as exc:
            if self.fallback_generator is None:
                logger.error("generation failed and fallback disabled: %s", exc)
                raise
            logger.warning(
                "generation failed, fallback to %s: %s",
                self.fallback_generator.name,
                exc,
            )
            generated = self.fallback_generator.generate(question, outcome.results)
            generator_name = self.fallback_generator.name
            degraded = True

        citations: List[Citation] = generated.citations
        return QueryResponse(
            answer=generated.answer,
            refused=False,
            citations=citations,
            retrieved=outcome.results,
            generator=generator_name,
            degraded=degraded,
        )

    # --------------------------------------------------------------- documents
    def documents(self) -> List[DocumentInfo]:
        return self.vector_store.documents()


def build_pipeline(
    settings: Optional[Settings] = None, llm_client: Optional[LLMClient] = None
) -> RAGPipeline:
    """按配置构造生产用流水线（Chroma 持久化 + 配置指定的 embedding/LLM）。"""
    settings = settings or get_settings()
    embedding_provider = create_embedding_provider(settings)
    vector_store = create_vector_store(settings)
    main_generator = create_generator(settings, llm_client=llm_client)
    fallback_generator: Optional[AnswerGenerator] = None
    if settings.fallback_to_extractive and main_generator.name != "extractive":
        fallback_generator = ExtractiveGenerator(max_citations=settings.max_citations)
    return RAGPipeline(
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        generator=main_generator,
        fallback_generator=fallback_generator,
    )
