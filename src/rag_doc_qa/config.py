"""应用配置。

所有可调参数都通过环境变量（或本地 .env 文件）注入，代码中不包含任何密钥。
本模块只依赖标准库，便于在测试与 CI 中离线使用。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REFUSAL_ANSWER = "文档中未找到足够依据，无法回答该问题。"

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


def _to_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def _to_int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _to_float(value: object, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def load_env_file(path: Path) -> Dict[str, str]:
    """读取 KEY=VALUE 形式的 .env 文件，不覆盖进程已有的环境变量。

    仅做最小实现（支持注释、空行、可选的引号包裹），避免额外运行时依赖。
    """
    values: Dict[str, str] = {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    """运行期配置（不可变）。"""

    # LLM
    llm_provider: str = "openai_compatible"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 512
    llm_temperature: float = 0.0
    fallback_to_extractive: bool = True

    # Embedding
    embedding_provider: str = "local"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    embedding_cache_dir: Path = Path.home() / ".cache" / "rag-doc-qa" / "embedding"
    embedding_onnx_file: str = "onnx/model.onnx"
    embedding_max_length: int = 256
    embedding_local_dir: str = ""
    embedding_pooling: str = "mean"
    embedding_query_prefix: str = ""
    fake_embedding_dim: int = 128
    openai_embedding_model: str = "text-embedding-3-small"

    # 检索
    refusal_min_vector_score: float = 0.25
    refusal_answer: str = DEFAULT_REFUSAL_ANSWER
    top_k: int = 5
    vector_top_n: int = 10
    bm25_top_n: int = 10
    rrf_k: int = 60
    max_citations: int = 5

    # 切块
    chunk_size: int = 800
    chunk_overlap: int = 100

    # 存储
    data_dir: Path = PROJECT_ROOT / "data"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chroma_collection: str = "rag_doc_qa"

    # 其他
    api_base_url: str = "http://localhost:8000"
    log_level: str = "INFO"

    @property
    def has_llm_credentials(self) -> bool:
        """是否配置了可用的 API Key（占位符视为未配置）。"""
        key = (self.openai_api_key or "").strip()
        if not key:
            return False
        return key.lower() not in {"your_api_key_here", "sk-xxx", "changeme"}

    def with_overrides(self, **kwargs: object) -> "Settings":
        """返回替换部分字段后的新配置，便于测试与评估脚本覆写参数。"""
        return replace(self, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        env_file: Optional[Path] = None,
    ) -> "Settings":
        """从环境变量构造配置；默认额外读取项目根目录下的 .env。"""
        if env is None:
            env_map: Dict[str, str] = dict(os.environ)
            dotenv = load_env_file(env_file or (PROJECT_ROOT / ".env"))
        else:
            env_map = dict(env)
            dotenv = load_env_file(env_file) if env_file is not None else {}

        def get(key: str, default: str) -> str:
            if key in env_map:
                return str(env_map[key])
            if key in dotenv:
                return str(dotenv[key])
            return default

        data_dir = Path(get("DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
        uploads_dir = Path(get("UPLOADS_DIR", str(data_dir / "uploads"))).expanduser()
        chroma_dir = Path(get("CHROMA_DIR", str(data_dir / "chroma"))).expanduser()

        return cls(
            llm_provider=get("LLM_PROVIDER", "openai_compatible").strip().lower(),
            openai_api_key=get("OPENAI_API_KEY", "").strip(),
            openai_base_url=get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            openai_model=get("OPENAI_MODEL", "gpt-4o-mini").strip(),
            llm_timeout_seconds=_to_float(get("LLM_TIMEOUT_SECONDS", "30"), 30.0),
            llm_max_retries=_to_int(get("LLM_MAX_RETRIES", "2"), 2),
            llm_max_tokens=_to_int(get("LLM_MAX_TOKENS", "512"), 512),
            llm_temperature=_to_float(get("LLM_TEMPERATURE", "0"), 0.0),
            fallback_to_extractive=_to_bool(get("FALLBACK_TO_EXTRACTIVE", "true"), True),
            embedding_provider=get("EMBEDDING_PROVIDER", "local").strip().lower(),
            embedding_model=get("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
            embedding_batch_size=_to_int(get("EMBEDDING_BATCH_SIZE", "32"), 32),
            embedding_cache_dir=Path(
                get(
                    "EMBEDDING_CACHE_DIR",
                    str(Path.home() / ".cache" / "rag-doc-qa" / "embedding"),
                )
            ).expanduser(),
            embedding_onnx_file=get(
                "EMBEDDING_ONNX_FILE", "onnx/model.onnx"
            ).strip(),
            embedding_max_length=_to_int(get("EMBEDDING_MAX_LENGTH", "256"), 256),
            embedding_local_dir=get("EMBEDDING_LOCAL_DIR", "").strip(),
            embedding_pooling=get("EMBEDDING_POOLING", "mean").strip().lower(),
            embedding_query_prefix=get("EMBEDDING_QUERY_PREFIX", ""),
            fake_embedding_dim=_to_int(get("FAKE_EMBEDDING_DIM", "128"), 128),
            openai_embedding_model=get(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ).strip(),
            refusal_min_vector_score=_to_float(
                get("REFUSAL_MIN_VECTOR_SCORE", "0.25"), 0.25
            ),
            refusal_answer=get("REFUSAL_ANSWER", DEFAULT_REFUSAL_ANSWER),
            top_k=_to_int(get("TOP_K", "5"), 5),
            vector_top_n=_to_int(get("VECTOR_TOP_N", "10"), 10),
            bm25_top_n=_to_int(get("BM25_TOP_N", "10"), 10),
            rrf_k=_to_int(get("RRF_K", "60"), 60),
            max_citations=_to_int(get("MAX_CITATIONS", "5"), 5),
            chunk_size=_to_int(get("CHUNK_SIZE", "800"), 800),
            chunk_overlap=_to_int(get("CHUNK_OVERLAP", "100"), 100),
            data_dir=data_dir,
            uploads_dir=uploads_dir,
            chroma_dir=chroma_dir,
            chroma_collection=get("CHROMA_COLLECTION", "rag_doc_qa").strip(),
            api_base_url=get("API_BASE_URL", "http://localhost:8000").strip(),
            log_level=get("LOG_LEVEL", "INFO").strip().upper(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级缓存的配置单例。"""
    return Settings.from_env()


def clear_settings_cache() -> None:
    """清除配置缓存（测试或运行期修改环境变量后调用）。"""
    get_settings.cache_clear()
