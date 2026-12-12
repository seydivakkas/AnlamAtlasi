"""Local Bilge inference. No download or synthetic fallback."""
import gc
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from .performance import record

PROMPTS = {"plain", "query", "document", "sts", "classification", "clustering"}


class EmbeddingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    path: Path
    device: str = "auto"
    batch_size: int = 4
    max_tokens: int = 512
    allow_custom_code: bool = False
    cache: Path | None = None

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Invalid device")
        if not 1 <= self.batch_size <= 64 or not 1 <= self.max_tokens <= 8192:
            raise ValueError("Invalid batch size or token limit")


def fingerprint(path: Path) -> str:
    root = path.resolve(strict=True)
    if not root.is_dir() or not (root / "config.json").is_file() or not (root / "modules.json").is_file():
        raise EmbeddingError("MODEL_LAYOUT_INVALID")
    weights = list(root.glob("*.safetensors"))
    if not weights or any(p.stat().st_size == 0 for p in weights):
        raise EmbeddingError("MODEL_WEIGHTS_MISSING")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if cfg.get("hidden_size") != 2048:
        raise EmbeddingError("MODEL_DIMENSION_INVALID")
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise EmbeddingError("MODEL_SYMLINK_UNSUPPORTED")
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            h.update(digest.digest())
    return h.hexdigest()


def validate_vectors(vectors, count):
    import numpy as np
    array = np.asarray(vectors, dtype=np.float32)
    if array.shape != (count, 2048) or not np.isfinite(array).all():
        raise EmbeddingError("VECTOR_INVALID")
    if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4):
        raise EmbeddingError("VECTOR_NORM_INVALID")
    return array


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.device = None
        self.dtype = None
        self.identity = None
        self.telemetry = {}
        self.lock = RLock()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            if not self.settings.allow_custom_code:
                raise EmbeddingError("REVIEW_LOCAL_MODEL_CODE_AND_EXPLICITLY_ENABLE")
            load_start = time.perf_counter()
            self.identity = fingerprint(self.settings.path)
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            import torch
            from sentence_transformers import SentenceTransformer
            self.device = ("cuda" if torch.cuda.is_available() else "cpu") if self.settings.device == "auto" else self.settings.device
            if self.device == "cuda" and not torch.cuda.is_available():
                raise EmbeddingError("CUDA_UNAVAILABLE")
            dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
            self.dtype = str(dtype)
            model = SentenceTransformer(str(self.settings.path.resolve()), device=self.device,
                                        local_files_only=True, trust_remote_code=True,
                                        model_kwargs={"dtype": dtype, "use_safetensors": True})
            if model.get_sentence_embedding_dimension() != 2048:
                raise EmbeddingError("MODEL_DIMENSION_INVALID")
            model.max_seq_length = self.settings.max_tokens
            model.eval()
            self.model = model
            record("model_load",time.perf_counter()-load_start,device=self.device,status="ok")

    def encode(self, texts, prompt="sts"):
        import numpy as np
        import torch
        if isinstance(texts, str) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Expected nonempty sequence of nonblank strings")
        if prompt not in PROMPTS:
            raise ValueError("Invalid prompt")
        with self.lock:
            self.load()
            prefix = "" if prompt == "plain" else self.model.prompts.get(prompt)
            if prefix is None:
                raise EmbeddingError("PROMPT_MISSING")
            for text in texts:
                tokens = self.model.tokenizer(prefix + text, add_special_tokens=True, truncation=False)["input_ids"]
                if len(tokens) > self.settings.max_tokens:
                    raise EmbeddingError("TOKEN_LIMIT_EXCEEDED")
            import importlib.metadata as metadata
            key = hashlib.sha256(json.dumps([self.identity, self.device, self.dtype,
                self.settings.max_tokens, self.settings.batch_size, prompt, list(texts),
                *[metadata.version(p) for p in ("torch", "transformers", "sentence-transformers")]],
                ensure_ascii=False).encode("utf-8")).hexdigest()
            path = self.settings.cache / (key + ".npy") if self.settings.cache else None
            start = time.perf_counter()
            if path and path.exists():
                try:
                    result = validate_vectors(np.load(path, allow_pickle=False), len(texts))
                    self.telemetry = {"cache_hit": True, "elapsed_s": time.perf_counter()-start,
                                      "count": len(texts), "device": self.device}
                    record("embedding_cache",self.telemetry["elapsed_s"],len(texts),device=self.device,cache_hit=True,status="ok")
                    return result
                except (ValueError, OSError, EmbeddingError):
                    pass
            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = self.model.encode(list(texts), prompt=prefix, batch_size=self.settings.batch_size,
                                           normalize_embeddings=False, convert_to_numpy=True, show_progress_bar=False)
            # CUDA BF16 rounding can exceed the persisted float32 unit-norm tolerance.
            result = np.asarray(result, dtype=np.float32)
            if result.shape != (len(texts), 2048) or not np.isfinite(result).all():
                raise EmbeddingError("VECTOR_INVALID")
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise EmbeddingError("VECTOR_NORM_INVALID")
            result = result / norms
            result = validate_vectors(result, len(texts))
            if self.device == "cuda":
                torch.cuda.synchronize()
            self.telemetry = {"cache_hit": False, "elapsed_s": time.perf_counter()-start,
                              "count": len(texts), "device": self.device,
                              "peak_vram_bytes": torch.cuda.max_memory_allocated() if self.device == "cuda" else None}
            record("embedding",self.telemetry["elapsed_s"],len(texts),device=self.device,cache_hit=False,peak_vram_bytes=self.telemetry["peak_vram_bytes"],status="ok")
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as stream:
                    tmp = Path(stream.name)
                    try:
                        np.save(stream, result, allow_pickle=False)
                    except Exception:
                        stream.close()
                        tmp.unlink(missing_ok=True)
                        raise
                try:
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            return result

    def close(self):
        with self.lock:
            was_cuda = self.device == "cuda"
            self.model = None
            self.device = self.dtype = self.identity = None
            if was_cuda:
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()


_CACHE_LOCK = RLock()
_CACHED_ENGINE: Engine | None = None


def get_cached_engine(settings: Settings) -> Engine:
    """Return a process-local Engine reused across queries for identical settings."""
    global _CACHED_ENGINE
    with _CACHE_LOCK:
        if _CACHED_ENGINE is not None and _CACHED_ENGINE.settings == settings:
            return _CACHED_ENGINE
        if _CACHED_ENGINE is not None:
            _CACHED_ENGINE.close()
        _CACHED_ENGINE = Engine(settings)
        return _CACHED_ENGINE


def clear_cached_engine() -> None:
    """Close and release any process-local cached Engine."""
    global _CACHED_ENGINE
    with _CACHE_LOCK:
        if _CACHED_ENGINE is not None:
            _CACHED_ENGINE.close()
            _CACHED_ENGINE = None
