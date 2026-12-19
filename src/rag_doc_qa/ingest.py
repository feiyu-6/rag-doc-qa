"""文档解析与入库：支持 .md/.txt/.pdf/.docx。"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

from .chunking import chunk_document, split_sections
from .schemas import Chunk

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".docx"}


class UnsupportedFileTypeError(ValueError):
    """文件类型不在支持范围内。"""


class DocumentParseError(RuntimeError):
    """文档解析失败（损坏、加密、缺少依赖等）。"""


@dataclass
class ParsedDocument:
    doc_id: str
    source: str
    text: str
    file_type: str
    path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)


def compute_doc_id(source: str, text: str) -> str:
    """基于文件名与内容生成稳定的 doc_id，便于重复导入时幂等覆盖。"""
    digest = hashlib.sha1()
    digest.update(source.encode("utf-8", errors="ignore"))
    digest.update(b"\x00")
    digest.update(text.encode("utf-8", errors="ignore"))
    return digest.hexdigest()[:12]


def _safe_filename(filename: str) -> str:
    name = Path(filename or "").name.strip()
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", name)
    if not name or name in {".", ".."}:
        raise UnsupportedFileTypeError("文件名不合法")
    return name


def save_upload(filename: str, data: bytes, uploads_dir: Union[str, Path]) -> Path:
    """把上传文件落盘到 data/uploads，返回保存后的路径。

    文件名会做安全清洗，并加随机前缀避免同名覆盖。
    """
    safe_name = _safe_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            "不支持的文件类型 {suffix}，仅支持 {supported}".format(
                suffix=suffix or "(无扩展名)", supported=", ".join(sorted(SUPPORTED_EXTENSIONS))
            )
        )
    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "{prefix}_{name}".format(
        prefix=uuid.uuid4().hex[:8], name=safe_name
    )
    target.write_bytes(data)
    return target


def _read_plain_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出清晰提示
        raise DocumentParseError("解析 PDF 需要安装 pypdf") from exc
    try:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:  # pypdf 的异常类型较多，统一包装
        raise DocumentParseError("PDF 解析失败: {0}".format(exc)) from exc
    text = "\n\n".join(page for page in pages if page)
    if not text.strip():
        raise DocumentParseError(
            "PDF 未提取到文本，可能是扫描件（当前版本不含 OCR）"
        )
    return text


def _docx_paragraph_to_text(paragraph) -> str:
    """把 DOCX 段落转换为 Markdown 风格文本，保留标题层级。"""
    text = (paragraph.text or "").strip()
    if not text:
        return ""
    style_name = ""
    try:
        style_name = (paragraph.style.name or "").lower()
    except Exception:  # 某些自定义样式无 name
        style_name = ""
    if style_name.startswith("heading"):
        level_match = re.search(r"(\d+)", style_name)
        level = int(level_match.group(1)) if level_match else 1
        level = min(max(level, 1), 6)
        return "{marks} {text}".format(marks="#" * level, text=text)
    if style_name.startswith("title"):
        return "# {0}".format(text)
    if "list" in style_name:
        return "- {0}".format(text)
    return text


def _read_docx(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise DocumentParseError("解析 DOCX 需要安装 python-docx") from exc
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise DocumentParseError("DOCX 解析失败: {0}".format(exc)) from exc
    blocks: List[str] = [_docx_paragraph_to_text(p) for p in document.paragraphs]
    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [(cell.text or "").strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            blocks.append("\n".join(rows))
    return "\n\n".join(block for block in blocks if block)


def parse_document(path: Union[str, Path], source: Optional[str] = None) -> ParsedDocument:
    """解析本地文档为纯文本（Markdown 标题会被保留）。"""
    document_path = Path(path)
    if not document_path.exists():
        raise DocumentParseError("文件不存在: {0}".format(document_path))
    suffix = document_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            "不支持的文件类型 {0}".format(suffix or "(无扩展名)")
        )
    display_name = source or document_path.name
    if suffix in {".md", ".markdown", ".txt"}:
        text = _read_plain_text(document_path)
        file_type = "markdown" if suffix in {".md", ".markdown"} else "text"
    elif suffix == ".pdf":
        text = _read_pdf(document_path)
        file_type = "pdf"
    else:
        text = _read_docx(document_path)
        file_type = "docx"
    text = text.strip()
    if not text:
        raise DocumentParseError("文档内容为空: {0}".format(display_name))
    return ParsedDocument(
        doc_id=compute_doc_id(display_name, text),
        source=display_name,
        text=text,
        file_type=file_type,
        path=document_path,
    )


def parsed_to_chunks(
    parsed: ParsedDocument, chunk_size: int = 800, overlap: int = 100
) -> List[Chunk]:
    """把解析结果切块。"""
    sections = split_sections(parsed.text)
    return chunk_document(
        text=parsed.text,
        doc_id=parsed.doc_id,
        source=parsed.source,
        chunk_size=chunk_size,
        overlap=overlap,
        sections=sections,
    )


def parse_and_chunk(
    path: Union[str, Path],
    chunk_size: int = 800,
    overlap: int = 100,
    source: Optional[str] = None,
) -> Sequence[Chunk]:
    return parsed_to_chunks(
        parse_document(path, source=source), chunk_size=chunk_size, overlap=overlap
    )
