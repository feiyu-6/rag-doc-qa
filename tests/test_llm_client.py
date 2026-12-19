"""LLM 客户端测试：超时、重试、降级、引用校验（全部 mock，无网络）。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_doc_qa.generator import (
    CitationValidationError,
    ExtractiveGenerator,
    GenerationError,
    LLMAnswerGenerator,
    validate_citations,
)
from rag_doc_qa.llm import FakeLLM, FailingLLM, LLMError, OpenAICompatibleLLM
from rag_doc_qa.schemas import RetrievedChunk

from conftest import make_pipeline


def _response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class StubCompletions:
    def __init__(self, outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StubClient:
    def __init__(self, outcomes) -> None:
        self.chat = SimpleNamespace(completions=StubCompletions(outcomes))


def _retrieved() -> list:
    return [
        RetrievedChunk(
            source="leave.md",
            section="年假",
            chunk_id="d1#0001",
            text="员工入职满一年享有 5 天年假。",
        ),
        RetrievedChunk(
            source="travel.md",
            section="住宿标准",
            chunk_id="d2#0001",
            text="一线城市住宿费每晚不超过 600 元。",
        ),
    ]


def test_successful_completion_passes_timeout_and_limits() -> None:
    stub = StubClient([_response("根据文档[1]，年假为 5 天。")])
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="http://localhost:9999/v1",
        model="test-model",
        timeout=12.0,
        max_retries=2,
        temperature=0.0,
        max_tokens=99,
        client=stub,
    )

    result = llm.complete("system", "user")

    assert "年假" in result
    kwargs = stub.chat.completions.calls[0]
    assert kwargs["model"] == "test-model"
    assert kwargs["timeout"] == 12.0
    assert kwargs["max_tokens"] == 99
    assert kwargs["temperature"] == 0.0


def test_retries_then_succeeds() -> None:
    stub = StubClient([RuntimeError("boom"), RuntimeError("boom"), _response("ok")])
    sleeps = []
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="http://localhost:9999/v1",
        model="test-model",
        max_retries=2,
        client=stub,
        sleep_fn=sleeps.append,
    )

    assert llm.complete("system", "user") == "ok"
    assert len(stub.chat.completions.calls) == 3
    assert len(sleeps) == 2


def test_raises_llm_error_after_exhausting_retries() -> None:
    stub = StubClient([RuntimeError("boom"), RuntimeError("boom")])
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="http://localhost:9999/v1",
        model="test-model",
        max_retries=1,
        client=stub,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(LLMError):
        llm.complete("system", "user")
    assert len(stub.chat.completions.calls) == 2


def test_empty_response_is_retried() -> None:
    stub = StubClient([_response(""), _response("有效回答[1]")])
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="http://localhost:9999/v1",
        model="test-model",
        max_retries=1,
        client=stub,
        sleep_fn=lambda _: None,
    )

    assert llm.complete("system", "user") == "有效回答[1]"
    assert len(stub.chat.completions.calls) == 2


def test_missing_api_key_raises_llm_error() -> None:
    llm = OpenAICompatibleLLM(
        api_key="",
        base_url="http://localhost:9999/v1",
        model="test-model",
        max_retries=0,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(LLMError):
        llm.complete("system", "user")


def test_citation_validation_rejects_out_of_range_marker() -> None:
    with pytest.raises(CitationValidationError):
        validate_citations("答案引用不存在片段[9]。", _retrieved())


def test_citation_validation_accepts_valid_markers() -> None:
    validate_citations("依据[1]与[2]可以回答。", _retrieved())


def test_generator_raises_on_invalid_citation() -> None:
    generator = LLMAnswerGenerator(FakeLLM("编造引用[7]"))
    with pytest.raises(CitationValidationError):
        generator.generate("年假有几天？", _retrieved())


def test_generator_builds_citations_from_metadata_not_llm_text() -> None:
    generator = LLMAnswerGenerator(
        FakeLLM("答案[1]，来源：伪造文档.md。")
    )
    result = generator.generate("年假有几天？", _retrieved())

    assert [citation.source for citation in result.citations] == ["leave.md", "travel.md"]
    assert result.citations[0].chunk_id == "d1#0001"


def test_pipeline_degrades_to_extractive_on_llm_failure(settings) -> None:
    pipeline = make_pipeline(
        settings,
        generator=LLMAnswerGenerator(FailingLLM()),
        fallback_generator=ExtractiveGenerator(),
    )
    pipeline.ingest_text("# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md")

    response = pipeline.query("年假有几天？", top_k=3)

    assert response.refused is False
    assert response.degraded is True
    assert response.generator == "extractive"
    assert "根据文档内容" in response.answer
    assert response.citations


def test_pipeline_raises_when_fallback_disabled(settings) -> None:
    strict = settings.with_overrides(fallback_to_extractive=False)
    pipeline = make_pipeline(
        strict,
        generator=LLMAnswerGenerator(FailingLLM()),
        fallback_generator=None,
    )
    pipeline.ingest_text("# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md")

    with pytest.raises(GenerationError):
        pipeline.query("年假有几天？", top_k=3)
