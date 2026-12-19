"""轻量文本工具：中英文混合分词，供 BM25 与 fake embedding 复用。"""

from __future__ import annotations

import re
from typing import List

_LATIN_TOKEN = re.compile(r"[a-zA-Z0-9_]+")
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """把文本切成小写 token。

    - 英文/数字：按连续字母数字切分；
    - 中文：单字 + 相邻双字（无需第三方分词器，离线可用）。
    """
    if not text:
        return []
    lowered = text.lower()
    tokens: List[str] = _LATIN_TOKEN.findall(lowered)
    cjk = _CJK_CHAR.findall(lowered)
    tokens.extend(cjk)
    tokens.extend(cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1))
    return tokens
