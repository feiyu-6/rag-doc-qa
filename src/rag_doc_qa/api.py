"""FastAPI 应用：/health、/ingest、/query、/documents。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile

from . import __version__
from .config import Settings, get_settings
from .generator import GenerationError
from .ingest import DocumentParseError, UnsupportedFileTypeError
from .pipeline import RAGPipeline, build_pipeline
from .schemas import (
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def create_app(
    settings: Optional[Settings] = None, pipeline: Optional[RAGPipeline] = None
) -> FastAPI:
    """构造 FastAPI 应用；测试可通过 pipeline 参数注入 fake 组件。"""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings)

    app = FastAPI(
        title="rag-doc-qa",
        description="带引用的混合检索 RAG 文档问答服务",
        version=__version__,
    )
    app.state.settings = resolved_settings
    app.state.pipeline = pipeline

    def get_pipeline() -> RAGPipeline:
        # 懒加载：仅在首次请求时加载 embedding 模型/连接向量库
        if app.state.pipeline is None:
            app.state.pipeline = build_pipeline(app.state.settings)
        return app.state.pipeline

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(file: UploadFile = File(...)) -> IngestResponse:
        filename = file.filename or ""
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件过大，最大支持 25MB")
        try:
            result = get_pipeline().ingest_bytes(filename, data)
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (DocumentParseError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            doc_id=result.doc_id,
            source=result.source,
            chunks=result.chunks,
            status="indexed",
        )

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="问题不能为空")
        try:
            return get_pipeline().query(question, top_k=request.top_k)
        except GenerationError as exc:
            # 不伪装答案：生成失败且未开启降级时返回 502
            logger.error("query generation failed: %s", exc)
            raise HTTPException(
                status_code=502,
                detail="回答生成失败：{0}".format(exc),
            ) from exc

    @app.get("/documents", response_model=DocumentListResponse)
    def documents() -> DocumentListResponse:
        return DocumentListResponse(documents=get_pipeline().documents())

    return app


app = create_app()


def main() -> None:  # pragma: no cover - 手动启动入口
    import uvicorn

    settings = get_settings()
    Path(settings.uploads_dir).mkdir(parents=True, exist_ok=True)
    uvicorn.run("rag_doc_qa.api:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()
