"""FastAPI 接口测试：使用 fake provider + TestClient，离线运行。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_doc_qa.api import create_app
from rag_doc_qa.generator import LLMAnswerGenerator
from rag_doc_qa.llm import FailingLLM

from conftest import make_pipeline


@pytest.fixture()
def client(settings, pipeline) -> TestClient:
    return TestClient(create_app(settings=settings, pipeline=pipeline))


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ingest_documents_and_query(client: TestClient) -> None:
    content = (
        "# 报销流程\n\n出差结束后 15 个工作日内提交报销，"
        "逾期超过 30 天需部门负责人说明原因。"
    ).encode("utf-8")
    ingest = client.post(
        "/ingest", files={"file": ("travel.md", content, "text/markdown")}
    )
    assert ingest.status_code == 200, ingest.text
    body = ingest.json()
    assert body["source"] == "travel.md"
    assert body["chunks"] >= 1
    assert body["status"] == "indexed"
    assert body["doc_id"]

    documents = client.get("/documents")
    assert documents.status_code == 200
    sources = [item["source"] for item in documents.json()["documents"]]
    assert "travel.md" in sources and "policy.md" in sources

    query = client.post(
        "/query", json={"question": "出差报销需要在多久内提交？", "top_k": 3}
    )
    assert query.status_code == 200, query.text
    payload = query.json()
    assert payload["refused"] is False
    assert payload["answer"]
    assert payload["citations"]
    assert payload["generator"] == "fake"
    assert payload["degraded"] is False
    assert payload["retrieved"]
    first = payload["retrieved"][0]
    for field in ("source", "section", "chunk_id", "text", "vector_score", "bm25_score", "fusion_score"):
        assert field in first


def test_query_refuses_out_of_scope_question(client: TestClient) -> None:
    response = client.post("/query", json={"question": "公司食堂有几层？", "top_k": 3})
    assert response.status_code == 200
    payload = response.json()
    assert payload["refused"] is True
    assert payload["citations"] == []


def test_ingest_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/ingest", files={"file": ("virus.exe", b"binary", "application/octet-stream")}
    )
    assert response.status_code == 400


def test_ingest_rejects_empty_document(client: TestClient) -> None:
    response = client.post(
        "/ingest", files={"file": ("empty.md", b"   \n\n", "text/markdown")}
    )
    assert response.status_code == 400


def test_query_rejects_blank_question(client: TestClient) -> None:
    response = client.post("/query", json={"question": "   ", "top_k": 3})
    assert response.status_code == 422


def test_query_returns_502_when_generation_fails_without_fallback(settings) -> None:
    pipeline = make_pipeline(
        settings,
        generator=LLMAnswerGenerator(FailingLLM()),
        fallback_generator=None,
    )
    pipeline.ingest_text("# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md")
    strict_settings = settings.with_overrides(fallback_to_extractive=False)
    failing_client = TestClient(create_app(settings=strict_settings, pipeline=pipeline))

    response = failing_client.post("/query", json={"question": "年假有几天？", "top_k": 3})

    assert response.status_code == 502
    assert "回答生成失败" in response.json()["detail"]
