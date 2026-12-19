"""切块逻辑测试：章节识别、metadata、overlap、参数校验。"""

from __future__ import annotations

import pytest

from rag_doc_qa.chunking import (
    DEFAULT_SECTION,
    ParsedSection,
    chunk_document,
    chunk_section,
    split_sections,
)

DOC = """# 年假

员工入职满一年享有 5 天年假。

## 病假

病假需要医院证明。

# 密码管理

密码不少于 12 位。
"""


def test_split_sections_detects_markdown_headings() -> None:
    sections = split_sections(DOC)
    assert [section.title for section in sections] == ["年假", "病假", "密码管理"]
    assert "5 天年假" in sections[0].text
    assert "医院证明" in sections[1].text


def test_split_sections_puts_preamble_into_default_section() -> None:
    sections = split_sections("开头说明。\n\n# 第一章\n\n正文内容。")
    assert sections[0].title == DEFAULT_SECTION
    assert sections[0].text == "开头说明。"
    assert sections[1].title == "第一章"


def test_plain_text_yields_single_section() -> None:
    sections = split_sections("这是一段没有标题的纯文本。")
    assert len(sections) == 1
    assert sections[0].title == DEFAULT_SECTION


def test_chunk_metadata_and_chunk_id() -> None:
    chunks = chunk_document(
        DOC, doc_id="abc123", source="policy.md", chunk_size=60, overlap=10
    )
    assert chunks, "应至少生成一个切块"
    positions = [chunk.position for chunk in chunks]
    assert positions == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.doc_id == "abc123"
        assert chunk.source == "policy.md"
        assert chunk.section in {"年假", "病假", "密码管理"}
        assert chunk.chunk_id == "abc123#{0:04d}".format(chunk.position)
        assert chunk.text.strip()


def test_consecutive_chunks_overlap_by_configured_characters() -> None:
    body = "甲" * 500
    chunks = chunk_section(
        ParsedSection(title="正文", text=body),
        doc_id="d1",
        source="long.md",
        chunk_size=100,
        overlap=20,
    )
    assert len(chunks) >= 4
    for chunk in chunks:
        assert len(chunk.text) <= 100
    for previous, following in zip(chunks, chunks[1:]):
        assert previous.text[-20:] == following.text[:20]


def test_chunk_size_is_respected_for_multi_paragraph_text() -> None:
    text = "\n\n".join("第{0}段内容，用于测试切块长度。".format(i) * 3 for i in range(20))
    chunks = chunk_document(text, doc_id="d2", source="p.md", chunk_size=120, overlap=20)
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    assert len(chunks) > 1


@pytest.mark.parametrize(
    "chunk_size,overlap",
    [(0, 0), (100, 100), (100, 120), (100, -1)],
)
def test_invalid_chunk_parameters_raise(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document("正文", doc_id="d", source="s.md", chunk_size=chunk_size, overlap=overlap)
