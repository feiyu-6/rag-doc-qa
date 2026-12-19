"""评估指标测试：使用构造数据验证四类指标计算。"""

from __future__ import annotations

from run_eval import citation_doc_hit, retrieval_hit, summarize


def _record(
    expected_doc: str,
    should_refuse: bool,
    refused: bool,
    retrieved_sources,
    citation_sources,
) -> dict:
    return {
        "expected_doc": expected_doc,
        "should_refuse": should_refuse,
        "refused": refused,
        "retrieved": [{"source": source} for source in retrieved_sources],
        "citations": [{"source": source} for source in citation_sources],
    }


def test_retrieval_hit_respects_top_k() -> None:
    retrieved = [{"source": "a.md"}, {"source": "b.md"}]
    assert retrieval_hit(retrieved, "b.md", k=1) is False
    assert retrieval_hit(retrieved, "b.md", k=2) is True
    assert retrieval_hit([], "a.md") is False


def test_citation_doc_hit() -> None:
    citations = [{"source": "leave.md"}, {"source": "it_security.md"}]
    assert citation_doc_hit(citations, "it_security.md") is True
    assert citation_doc_hit(citations, "travel.md") is False


def test_summarize_computes_all_metrics() -> None:
    records = [
        # 可回答问题：检索命中、答案带引用
        _record("leave.md", False, False, ["leave.md", "x.md"], ["leave.md"]),
        # 可回答问题：检索命中、答案无引用
        _record("travel.md", False, False, ["x.md", "travel.md"], []),
        # 可回答问题：检索未命中、被误拒
        _record("it_security.md", False, True, ["x.md"], []),
        # 应拒答问题：正确拒答
        _record("", True, True, [], []),
        # 应拒答问题：错误回答
        _record("", True, False, ["x.md"], ["x.md"]),
    ]

    summary = summarize(records, k=5)

    assert summary["retrieval_hit@5"] == round(2 / 3, 4)
    assert summary["citation_doc_accuracy"] == round(1 / 2, 4)
    assert summary["answer_has_citation_rate"] == round(1 / 2, 4)
    assert summary["refusal_accuracy"] == round(1 / 2, 4)
    assert summary["counts"]["answerable"] == 3
    assert summary["counts"]["answered"] == 2
    assert summary["counts"]["refusal_questions"] == 2


def test_summarize_handles_empty_denominators() -> None:
    summary = summarize([])
    assert summary["retrieval_hit@5"] is None
    assert summary["citation_doc_accuracy"] is None
    assert summary["refusal_accuracy"] is None
    assert summary["answer_has_citation_rate"] is None
    assert summary["counts"]["questions"] == 0
