"""文档切块：按 Markdown 标题识别章节，再按段落 + 字符窗口切分。

所有函数均为纯函数（不读写文件、不依赖全局状态），便于单元测试。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .schemas import Chunk

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
DEFAULT_SECTION = "正文"


@dataclass(frozen=True)
class ParsedSection:
    """一个章节：标题 + 正文。"""

    title: str
    text: str


def normalize_text(text: str) -> str:
    """统一换行符并压缩多余空白行。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_sections(text: str, default_title: str = DEFAULT_SECTION) -> List[ParsedSection]:
    """按 Markdown 标题把文档拆成章节。

    - 第一个标题之前的内容归入 ``default_title``；
    - 没有标题的纯文本文档会得到单一章节；
    - 空章节（只有标题没有正文）会被丢弃。
    """
    lines = normalize_text(text).split("\n")
    sections: List[ParsedSection] = []
    current_title = default_title
    buffer: List[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(ParsedSection(title=current_title, text=body))

    for line in lines:
        match = HEADING_PATTERN.match(line.strip())
        if match:
            flush()
            current_title = match.group(2).strip() or default_title
            buffer = []
        else:
            buffer.append(line)
    flush()
    return sections


def _normalize_body(text: str) -> str:
    paragraphs = [p.strip() for p in PARAGRAPH_SPLIT.split(normalize_text(text))]
    return "\n\n".join(p for p in paragraphs if p)


def _iter_windows(body: str, chunk_size: int, overlap: int) -> Iterable[str]:
    """在段落边界优先的约束下生成定长窗口。

    窗口长度不超过 ``chunk_size``；相邻窗口共享 ``overlap`` 个字符，
    即 ``chunk[i][-overlap:] == chunk[i+1][:overlap]``。
    """
    if not body:
        return
    start = 0
    total = len(body)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            snap_floor = start + max(chunk_size // 2, 1)
            boundary = body.rfind("\n\n", snap_floor, end)
            if boundary > start:
                end = boundary
        window = body[start:end].strip()
        if window:
            yield window
        if end >= total:
            break
        start = max(end - overlap, start + 1)


def validate_chunk_params(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    if overlap < 0:
        raise ValueError("overlap 不能为负数")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")


def chunk_section(
    section: ParsedSection,
    doc_id: str,
    source: str,
    chunk_size: int = 800,
    overlap: int = 100,
    start_index: int = 0,
) -> List[Chunk]:
    """把单个章节切成若干 Chunk。"""
    validate_chunk_params(chunk_size, overlap)
    body = _normalize_body(section.text)
    chunks: List[Chunk] = []
    for offset, window in enumerate(_iter_windows(body, chunk_size, overlap)):
        position = start_index + offset
        chunks.append(
            Chunk(
                doc_id=doc_id,
                source=source,
                section=section.title,
                chunk_id="{doc}#{pos:04d}".format(doc=doc_id, pos=position),
                text=window,
                position=position,
            )
        )
    return chunks


def chunk_document(
    text: str,
    doc_id: str,
    source: str,
    chunk_size: int = 800,
    overlap: int = 100,
    sections: Optional[Sequence[ParsedSection]] = None,
) -> List[Chunk]:
    """把整篇文档切成多个 Chunk，chunk_id 在文档内连续编号。"""
    validate_chunk_params(chunk_size, overlap)
    parsed = list(sections) if sections is not None else split_sections(text)
    chunks: List[Chunk] = []
    for section in parsed:
        section_chunks = chunk_section(
            section=section,
            doc_id=doc_id,
            source=source,
            chunk_size=chunk_size,
            overlap=overlap,
            start_index=len(chunks),
        )
        chunks.extend(section_chunks)
    return chunks
