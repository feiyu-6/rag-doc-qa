"""回答生成：LLM 生成 + 引用校验；extractive 降级实现。"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Sequence

from .config import Settings
from .llm import LLMClient, LLMError, create_llm_client
from .schemas import Citation, RetrievedChunk

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d{1,3})\]")

SYSTEM_PROMPT = """你是企业文档问答助手。请严格遵守以下规则：
1. 只能根据【上下文】中提供的文档片段回答，不得使用上下文之外的知识。
2. 每个结论后面必须用方括号编号标注依据，例如 [1]、[2]，编号必须来自上下文。
3. 如果上下文不足以回答该问题，请直接回答：文档中未找到足够依据，无法回答该问题。
4. 不要编造文档名、章节名或任何数字；回答使用简体中文，简洁准确。"""


class GenerationError(RuntimeError):
    """回答生成失败（LLM 错误、引用非法等）。"""


class CitationValidationError(GenerationError):
    """LLM 输出中的引用编号不在检索片段范围内。"""


@dataclass
class GeneratedAnswer:
    answer: str
    citations: List[Citation] = field(default_factory=list)


class AnswerGenerator(ABC):
    name: str = "base"

    @abstractmethod
    def generate(
        self, question: str, retrieved: Sequence[RetrievedChunk]
    ) -> GeneratedAnswer:
        """基于检索片段生成回答。"""


def build_context(retrieved: Sequence[RetrievedChunk]) -> str:
    """把检索片段编号后拼成上下文，只传递这些片段给 LLM。"""
    blocks: List[str] = []
    for index, item in enumerate(retrieved, start=1):
        blocks.append(
            "[{index}] 来源: {source} | 章节: {section}\n{text}".format(
                index=index,
                source=item.source,
                section=item.section,
                text=item.text.strip(),
            )
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, retrieved: Sequence[RetrievedChunk]) -> str:
    return "【上下文】\n{context}\n\n【问题】\n{question}".format(
        context=build_context(retrieved), question=question.strip()
    )


def extract_citation_numbers(answer: str) -> List[int]:
    """提取回答中出现的 [n] 引用编号（去重、保持顺序）。"""
    numbers: List[int] = []
    for match in CITATION_PATTERN.finditer(answer or ""):
        value = int(match.group(1))
        if value not in numbers:
            numbers.append(value)
    return numbers


def validate_citations(answer: str, retrieved: Sequence[RetrievedChunk]) -> None:
    """校验引用编号是否都落在检索片段的编号范围内。"""
    if not (answer or "").strip():
        raise GenerationError("LLM 返回了空回答")
    total = len(retrieved)
    invalid = [num for num in extract_citation_numbers(answer) if num < 1 or num > total]
    if invalid:
        raise CitationValidationError(
            "LLM 引用了不存在的片段编号: {0}（有效范围 1-{1}）".format(invalid, total)
        )


def build_citations(
    retrieved: Sequence[RetrievedChunk], max_citations: int = 5
) -> List[Citation]:
    """完全由程序根据检索片段 metadata 构造引用，避免信任 LLM 编造的来源。"""
    citations: List[Citation] = []
    seen = set()
    for item in retrieved:
        if item.chunk_id in seen:
            continue
        seen.add(item.chunk_id)
        citations.append(
            Citation(
                source=item.source,
                section=item.section,
                chunk_id=item.chunk_id,
                text=item.text,
            )
        )
        if len(citations) >= max_citations:
            break
    return citations


class LLMAnswerGenerator(AnswerGenerator):
    """调用 LLM 生成回答，并在返回前校验引用编号。"""

    def __init__(self, llm: LLMClient, max_citations: int = 5) -> None:
        self.llm = llm
        self.max_citations = max_citations

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.llm.name

    def generate(
        self, question: str, retrieved: Sequence[RetrievedChunk]
    ) -> GeneratedAnswer:
        if not retrieved:
            raise GenerationError("没有可用的检索片段")
        try:
            answer = self.llm.complete(
                SYSTEM_PROMPT, build_user_prompt(question, retrieved)
            )
        except LLMError as exc:
            raise GenerationError("LLM 生成失败: {0}".format(exc)) from exc
        validate_citations(answer, retrieved)
        return GeneratedAnswer(
            answer=answer.strip(),
            citations=build_citations(retrieved, self.max_citations),
        )


class ExtractiveGenerator(AnswerGenerator):
    """不调用 LLM 的抽取式回答：直接拼接 Top 片段并附引用。

    既可用于无 API Key 的离线运行，也作为 LLM 失败时的降级方案。
    """

    name = "extractive"

    def __init__(self, max_citations: int = 5, snippet_chars: int = 300) -> None:
        self.max_citations = max_citations
        self.snippet_chars = snippet_chars

    def generate(
        self, question: str, retrieved: Sequence[RetrievedChunk]
    ) -> GeneratedAnswer:
        if not retrieved:
            raise GenerationError("没有可用的检索片段")
        snippets = retrieved[: self.max_citations]
        lines: List[str] = [
            "根据文档内容，与问题“{0}”最相关的依据如下：".format(question.strip())
        ]
        for index, item in enumerate(snippets, start=1):
            text = item.text.strip().replace("\n", " ")
            if len(text) > self.snippet_chars:
                text = text[: self.snippet_chars] + "…"
            lines.append(
                "[{index}]（{source} · {section}）{text}".format(
                    index=index, source=item.source, section=item.section, text=text
                )
            )
        return GeneratedAnswer(
            answer="\n\n".join(lines),
            citations=build_citations(snippets, self.max_citations),
        )


def create_generator(settings: Settings, llm_client=None) -> AnswerGenerator:
    """按 LLM_PROVIDER 构造主生成器。"""
    provider = (settings.llm_provider or "").strip().lower()
    if provider == "extractive":
        return ExtractiveGenerator(max_citations=settings.max_citations)
    client = llm_client if llm_client is not None else create_llm_client(settings)
    if client is None:
        return ExtractiveGenerator(max_citations=settings.max_citations)
    return LLMAnswerGenerator(llm=client, max_citations=settings.max_citations)
