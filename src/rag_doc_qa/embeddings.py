"""Embedding provider 抽象与三种实现。

- local：sentence-transformers 本地模型，默认方案，零 embedding API 费用；
- openai_compatible：调用兼容 /v1/embeddings 的服务；
- fake：确定性哈希向量，仅用于测试与 CI（完全离线）。
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence

from .config import Settings
from .text_utils import tokenize


class EmbeddingError(RuntimeError):
    """embedding 计算失败。"""


class EmbeddingProvider(ABC):
    """所有 embedding 实现的统一接口。"""

    name: str = "base"

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度。"""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """批量编码文档片段。"""

    def embed_query(self, text: str) -> List[float]:
        """编码查询文本，默认复用 embed_documents。"""
        vectors = self.embed_documents([text])
        if not vectors:
            raise EmbeddingError("embedding 返回为空")
        return vectors[0]


class FakeEmbeddingProvider(EmbeddingProvider):
    """确定性哈希词袋向量，用于离线测试与 CI。

    同样的文本永远得到同样的向量；中文按单字 + 双字哈希，英文按单词哈希，
    因此字面重叠度越高的文本余弦相似度越高，足以驱动检索测试。
    """

    name = "fake"

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> List[float]:
        vector = [0.0] * self._dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed_one(text or "") for text in texts]


class LocalEmbeddingProvider(EmbeddingProvider):
    """本地 ONNX embedding（默认 all-MiniLM-L6-v2，384 维）。

    使用 onnxruntime + tokenizers 直接加载 HuggingFace 上的 ONNX 模型，
    避免引入 torch / sentence-transformers 数百 MB 的依赖。
    模型首次使用时从 HF 镜像下载并缓存到 EMBEDDING_CACHE_DIR。
    """

    name = "local"

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        cache_dir: Optional[str] = None,
        onnx_file: str = "onnx/model.onnx",
        max_length: int = 256,
        local_dir: Optional[str] = None,
        pooling: str = "mean",
        query_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.repo_id = (
            model_name
            if "/" in model_name
            else "sentence-transformers/{0}".format(model_name)
        )
        self.batch_size = max(batch_size, 1)
        self.cache_dir = cache_dir
        self.onnx_file = onnx_file
        self.max_length = max_length
        self.local_dir = local_dir or None
        self.pooling = (pooling or "mean").strip().lower()
        if self.pooling not in {"mean", "cls"}:
            raise ValueError("EMBEDDING_POOLING 仅支持 mean 或 cls")
        self.query_prefix = query_prefix or ""
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        self._dimension: Optional[int] = None

    def _download(self, filename: str) -> str:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - 依赖缺失路径
            raise EmbeddingError(
                "本地 embedding 需要安装 onnxruntime、tokenizers、huggingface-hub"
            ) from exc
        try:
            return hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                cache_dir=self.cache_dir,
            )
        except Exception as exc:
            raise EmbeddingError(
                "下载本地 embedding 模型失败（{0}/{1}）：{2}。"
                "国内网络可设置 HF_ENDPOINT=https://hf-mirror.com 后重试".format(
                    self.repo_id, filename, exc
                )
            ) from exc

    def _load(self) -> None:
        if self._session is not None:
            return
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError(
                "本地 embedding 需要安装 onnxruntime 与 tokenizers"
            ) from exc
        if self.local_dir:
            base = Path(self.local_dir)
            model_path = str(base / self.onnx_file)
            tokenizer_path = str(base / "tokenizer.json")
            for required in (model_path, tokenizer_path):
                if not Path(required).exists():
                    raise EmbeddingError(
                        "EMBEDDING_LOCAL_DIR 中缺少模型文件: {0}".format(required)
                    )
        else:
            model_path = self._download(self.onnx_file)
            tokenizer_path = self._download("tokenizer.json")
        try:
            tokenizer = Tokenizer.from_file(tokenizer_path)
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
            session = onnxruntime.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # pragma: no cover - 模型文件损坏等
            raise EmbeddingError("加载本地 embedding 模型失败: {0}".format(exc)) from exc
        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {item.name for item in session.get_inputs()}
        output_shape = session.get_outputs()[0].shape
        if output_shape and isinstance(output_shape[-1], int):
            self._dimension = int(output_shape[-1])

    @property
    def dimension(self) -> int:
        self._load()
        if self._dimension:
            return self._dimension
        # 兜底：用一条短文本探测输出维度
        probe = self._encode(["dimension probe"])
        self._dimension = len(probe[0]) if probe else 0
        return self._dimension or 0

    def _encode(self, texts: Sequence[str]) -> List[List[float]]:
        import numpy as np

        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([item.ids for item in encodings], dtype=np.int64)
        attention_mask = np.array(
            [item.attention_mask for item in encodings], dtype=np.int64
        )
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        # 缺省的输入名以模型实际签名为准（不同导出脚本命名可能略有差异）
        for name in self._input_names:
            if name not in feeds:
                feeds[name] = np.zeros_like(input_ids)
        token_embeddings = np.asarray(self._session.run(None, feeds)[0])
        if self.pooling == "cls":
            pooled = token_embeddings[:, 0, :]
        else:
            mask = attention_mask[..., None].astype(np.float32)
            summed = (token_embeddings * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), 1e-9, None)
            pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        normalized = pooled / norms
        return [[float(value) for value in row] for row in normalized]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        self._load()
        results: List[List[float]] = []
        items = list(texts)
        try:
            for start in range(0, len(items), self.batch_size):
                batch = [text or " " for text in items[start : start + self.batch_size]]
                results.extend(self._encode(batch))
        except Exception as exc:  # pragma: no cover
            raise EmbeddingError("本地 ONNX embedding 计算失败: {0}".format(exc)) from exc
        return results

    def embed_query(self, text: str) -> List[float]:
        query = "{0}{1}".format(self.query_prefix, text or "")
        vectors = self.embed_documents([query])
        if not vectors:
            raise EmbeddingError("embedding 返回为空")
        return vectors[0]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """兼容 /v1/embeddings 的远程 embedding（可选，会产生 API 费用）。"""

    name = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        batch_size: int = 32,
        timeout: float = 30.0,
        client=None,
    ) -> None:
        if not api_key:
            raise EmbeddingError(
                "EMBEDDING_PROVIDER=openai_compatible 时必须配置 OPENAI_API_KEY"
            )
        self.model = model
        self.batch_size = max(batch_size, 1)
        self.timeout = timeout
        self._client = client
        self._dimension: Optional[int] = None
        self._api_key = api_key
        self._base_url = base_url

    @property
    def _api(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise EmbeddingError("远程 embedding 需要安装 openai SDK") from exc
            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._client

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        try:
            response = self._api.embeddings.create(
                model=self.model, input=batch, timeout=self.timeout
            )
        except Exception as exc:
            raise EmbeddingError("远程 embedding 调用失败: {0}".format(exc)) from exc
        data = sorted(response.data, key=lambda item: item.index)
        return [[float(value) for value in item.embedding] for item in data]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        results: List[List[float]] = []
        items = list(texts)
        for start in range(0, len(items), self.batch_size):
            batch = [text or " " for text in items[start : start + self.batch_size]]
            results.extend(self._embed_batch(batch))
        if results and self._dimension is None:
            self._dimension = len(results[0])
        return results

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            probe = self.embed_documents(["dimension probe"])
            self._dimension = len(probe[0]) if probe else 0
        return self._dimension or 0


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """按 EMBEDDING_PROVIDER 构造 embedding provider。"""
    provider = (settings.embedding_provider or "local").strip().lower()
    if provider == "fake":
        return FakeEmbeddingProvider(dim=settings.fake_embedding_dim)
    if provider == "local":
        return LocalEmbeddingProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            cache_dir=str(settings.embedding_cache_dir),
            onnx_file=settings.embedding_onnx_file,
            max_length=settings.embedding_max_length,
            local_dir=settings.embedding_local_dir or None,
            pooling=settings.embedding_pooling,
            query_prefix=settings.embedding_query_prefix,
        )
    if provider in {"openai_compatible", "openai", "openai-compatible"}:
        return OpenAICompatibleEmbeddingProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_embedding_model,
            batch_size=settings.embedding_batch_size,
            timeout=settings.llm_timeout_seconds,
        )
    raise EmbeddingError(
        "未知 EMBEDDING_PROVIDER={0}，可选 local|openai_compatible|fake".format(
            settings.embedding_provider
        )
    )
