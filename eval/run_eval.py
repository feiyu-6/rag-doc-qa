"""评估脚本：在样例文档上运行完整 RAG 流水线并输出指标。

用法示例：
    # 离线 dry-run（不访问网络、不下载模型）
    python eval/run_eval.py --docs-dir data/sample_docs \
        --questions eval/questions.jsonl --out eval/report.json \
        --embedding-provider fake --llm-provider extractive

    # 真实模式（需要 OPENAI_API_KEY，本地 embedding）
    python eval/run_eval.py --docs-dir data/sample_docs \
        --questions eval/questions.jsonl --out eval/report.json \
        --embedding-provider local --llm-provider openai_compatible

注意：dry-run 指标不能当作 openai_compatible 的结果写进 README。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_doc_qa.config import Settings  # noqa: E402
from rag_doc_qa.embeddings import create_embedding_provider  # noqa: E402
from rag_doc_qa.generator import create_generator  # noqa: E402
from rag_doc_qa.pipeline import RAGPipeline  # noqa: E402
from rag_doc_qa.vector_store import InMemoryVectorStore  # noqa: E402

DEFAULT_K = 5


def load_questions(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "问题文件第 {0} 行不是合法 JSON: {1}".format(line_number, exc)
                ) from exc
            record.setdefault("expected_doc", "")
            record.setdefault("expected_section", "")
            record.setdefault("should_refuse", False)
            if not record.get("question"):
                raise ValueError("问题文件第 {0} 行缺少 question".format(line_number))
            records.append(record)
    return records


def retrieval_hit(retrieved: List[Dict[str, Any]], expected_doc: str, k: int = DEFAULT_K) -> bool:
    """expected_doc 是否出现在 Top-K 检索来源中。"""
    if not expected_doc:
        return False
    sources = [str(item.get("source", "")) for item in retrieved[:k]]
    return expected_doc in sources


def citation_doc_hit(citations: List[Dict[str, Any]], expected_doc: str) -> bool:
    """引用是否包含 expected_doc。"""
    if not expected_doc:
        return False
    return expected_doc in [str(item.get("source", "")) for item in citations]


def summarize(records: List[Dict[str, Any]], k: int = DEFAULT_K) -> Dict[str, Any]:
    """计算四类核心指标；records 为每条问题的执行结果。"""
    answerable = [
        record
        for record in records
        if record.get("expected_doc") and not record.get("should_refuse")
    ]
    answered = [record for record in answerable if not record.get("refused")]
    refusals = [record for record in records if record.get("should_refuse")]

    retrieval_hits = sum(
        1 for record in answerable if retrieval_hit(record.get("retrieved", []), record["expected_doc"], k)
    )
    citation_hits = sum(
        1
        for record in answered
        if citation_doc_hit(record.get("citations", []), record.get("expected_doc", ""))
    )
    refusal_correct = sum(1 for record in refusals if record.get("refused") is True)
    answer_with_citation = sum(1 for record in answered if record.get("citations"))

    def ratio(numerator: int, denominator: int) -> Optional[float]:
        if denominator == 0:
            return None
        return round(numerator / denominator, 4)

    return {
        "retrieval_hit@5": ratio(retrieval_hits, len(answerable)),
        "citation_doc_accuracy": ratio(citation_hits, len(answered)),
        "refusal_accuracy": ratio(refusal_correct, len(refusals)),
        "answer_has_citation_rate": ratio(answer_with_citation, len(answered)),
        "counts": {
            "questions": len(records),
            "answerable": len(answerable),
            "answered": len(answered),
            "refusal_questions": len(refusals),
            "retrieval_hits": retrieval_hits,
            "citation_hits": citation_hits,
            "refusal_correct": refusal_correct,
            "answers_with_citation": answer_with_citation,
        },
    }


def build_eval_pipeline(settings: Settings) -> RAGPipeline:
    """评估使用与 API 相同的 RAGPipeline，但向量库换成内存实现以便重复运行。"""
    embedding_provider = create_embedding_provider(settings)
    generator = create_generator(settings)
    fallback = None
    if settings.fallback_to_extractive and generator.name != "extractive":
        from rag_doc_qa.generator import ExtractiveGenerator

        fallback = ExtractiveGenerator(max_citations=settings.max_citations)
    return RAGPipeline(
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=InMemoryVectorStore(),
        generator=generator,
        fallback_generator=fallback,
    )


def run_eval(
    docs_dir: Path,
    questions_path: Path,
    out_path: Path,
    settings: Settings,
    top_k: int,
) -> Dict[str, Any]:
    questions = load_questions(questions_path)
    pipeline = build_eval_pipeline(settings)
    ingest_results = pipeline.ingest_directory(docs_dir)
    if not ingest_results:
        raise ValueError("在 {0} 中没有找到可入库的文档".format(docs_dir))

    per_question: List[Dict[str, Any]] = []
    degraded_any = False
    for record in questions:
        response = pipeline.query(record["question"], top_k=top_k)
        degraded_any = degraded_any or response.degraded
        per_question.append(
            {
                "question": record["question"],
                "expected_doc": record.get("expected_doc", ""),
                "expected_section": record.get("expected_section", ""),
                "should_refuse": bool(record.get("should_refuse", False)),
                "answer": response.answer,
                "refused": response.refused,
                "generator": response.generator,
                "degraded": response.degraded,
                "citations": [citation.model_dump() for citation in response.citations],
                "retrieved": [item.model_dump() for item in response.retrieved],
            }
        )

    mode = "live" if settings.llm_provider == "openai_compatible" else "dry-run"
    summary = summarize(per_question, k=top_k)
    report: Dict[str, Any] = {
        "mode": mode,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_onnx_file": settings.embedding_onnx_file,
        "llm_provider": settings.llm_provider,
        "model": settings.openai_model if settings.llm_provider == "openai_compatible" else "-",
        "degraded_any": degraded_any,
        "top_k": top_k,
        "refusal_min_vector_score": settings.refusal_min_vector_score,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "docs": [result.source for result in ingest_results],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "per_question": per_question,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rag-doc-qa 离线/在线评估")
    parser.add_argument("--docs-dir", default="data/sample_docs")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--out", default="eval/report.json")
    parser.add_argument(
        "--embedding-provider", default=None, choices=["local", "openai_compatible", "fake"]
    )
    parser.add_argument(
        "--llm-provider", default=None, choices=["openai_compatible", "extractive", "fake"]
    )
    parser.add_argument("--model", default=None, help="覆盖 OPENAI_MODEL")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--refusal-threshold", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings = Settings.from_env()
    overrides: Dict[str, Any] = {}
    if args.embedding_provider:
        overrides["embedding_provider"] = args.embedding_provider
    if args.llm_provider:
        overrides["llm_provider"] = args.llm_provider
    if args.model:
        overrides["openai_model"] = args.model
    if args.refusal_threshold is not None:
        overrides["refusal_min_vector_score"] = args.refusal_threshold
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if overrides:
        settings = settings.with_overrides(**overrides)
    top_k = args.top_k or settings.top_k

    if settings.llm_provider == "openai_compatible" and not settings.has_llm_credentials:
        print(
            "[错误] 未检测到 OPENAI_API_KEY，无法运行 openai_compatible 评估。"
            "如需离线检查流程，请使用 --llm-provider extractive 并标记为 dry-run。",
            file=sys.stderr,
        )
        return 2

    try:
        report = run_eval(
            docs_dir=Path(args.docs_dir),
            questions_path=Path(args.questions),
            out_path=Path(args.out),
            settings=settings,
            top_k=top_k,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print("[错误] 评估失败：{0}".format(exc), file=sys.stderr)
        return 2

    summary = report["summary"]
    print("mode={mode} embedding={emb} llm={llm} model={model} degraded={degraded}".format(
        mode=report["mode"],
        emb=report["embedding_provider"],
        llm=report["llm_provider"],
        model=report["model"],
        degraded=report["degraded_any"],
    ))
    print(
        "retrieval_hit@5={0} citation_doc_accuracy={1} refusal_accuracy={2} "
        "answer_has_citation_rate={3}".format(
            summary["retrieval_hit@5"],
            summary["citation_doc_accuracy"],
            summary["refusal_accuracy"],
            summary["answer_has_citation_rate"],
        )
    )
    print("counts={0}".format(json.dumps(summary["counts"], ensure_ascii=False)))
    print("报告已写入 {0}".format(args.out))
    if report["mode"] == "dry-run":
        print("提示：dry-run 指标仅用于验证流程，不能代表 openai_compatible 的实际效果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
