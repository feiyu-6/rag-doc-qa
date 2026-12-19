"""拒答机制测试：低置信度/空检索必须拒答，且不得调用 LLM。"""

from __future__ import annotations

from rag_doc_qa.generator import AnswerGenerator, GeneratedAnswer
from rag_doc_qa.schemas import RetrievedChunk

from conftest import make_pipeline


class SpyGenerator(AnswerGenerator):
    """记录是否被调用的生成器。"""

    name = "spy"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question: str, retrieved) -> GeneratedAnswer:  # type: ignore[override]
        self.calls += 1
        return GeneratedAnswer(answer="不应被调用", citations=[])


def test_low_similarity_question_is_refused_without_llm_call(settings) -> None:
    spy = SpyGenerator()
    pipeline = make_pipeline(settings, generator=spy, fallback_generator=None)
    pipeline.ingest_text(
        "# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md"
    )

    response = pipeline.query("如何申请公司股票期权？")

    assert response.refused is True
    assert response.answer == settings.refusal_answer
    assert response.citations == []
    assert spy.calls == 0


def test_empty_vector_store_is_refused(settings) -> None:
    spy = SpyGenerator()
    pipeline = make_pipeline(settings, generator=spy, fallback_generator=None)

    response = pipeline.query("年假有几天？")

    assert response.refused is True
    assert response.retrieved == []
    assert spy.calls == 0


def test_refusal_threshold_is_configurable(settings) -> None:
    relaxed = settings.with_overrides(refusal_min_vector_score=0.0)
    spy = SpyGenerator()
    pipeline = make_pipeline(relaxed, generator=spy, fallback_generator=None)
    pipeline.ingest_text("# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md")

    response = pipeline.query("年假有几天？")

    assert response.refused is False
    assert spy.calls == 1


def test_high_threshold_refuses_relevant_question(settings) -> None:
    strict = settings.with_overrides(refusal_min_vector_score=0.99)
    spy = SpyGenerator()
    pipeline = make_pipeline(strict, generator=spy, fallback_generator=None)
    pipeline.ingest_text("# 年假\n\n员工入职满一年享有 5 天年假。", "leave.md")

    response = pipeline.query("年假有几天？")

    assert response.refused is True
    assert spy.calls == 0
