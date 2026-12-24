"""Pluggable model inference backends (mock for CI/Docker, lazy MLX for Apple Silicon)."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Protocol, runtime_checkable

from app.repair import extract_schema_tables

DEFAULT_MODEL_ID = "mlx-community/Qwen3.5-2B-OptiQ-4bit"
DEFAULT_ADAPTER_PATH = "adapters-v5-2b"


@runtime_checkable
class ModelBackend(Protocol):
    """Protocol implemented by text-to-SQL generation backends."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def adapter_path(self) -> str | None: ...

    @property
    def ready(self) -> bool: ...

    def generate(self, prompt: str) -> tuple[str, float]: ...


class MockBackend:
    """Deterministic zero-GPU backend for CI, Docker smoke tests, and API contracts."""

    def __init__(
        self,
        model_id: str = "mock-text2sql",
        adapter_path: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._adapter_path = adapter_path

    @property
    def backend_name(self) -> str:
        return "mock"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def adapter_path(self) -> str | None:
        return self._adapter_path

    @property
    def ready(self) -> bool:
        return True

    def generate(self, prompt: str) -> tuple[str, float]:
        t0 = time.perf_counter()

        if "\nQ: " in prompt:
            schema_ddl, rest = prompt.split("\nQ: ", 1)
        elif prompt.startswith("Q: "):
            schema_ddl, rest = "", prompt[3:]
        else:
            schema_ddl, rest = prompt, ""

        tables = extract_schema_tables(schema_ddl)
        has_users = any(t.lower() == "users" for t in tables)

        # Check repair markers first so attempt 1 recovers even though question stays in prompt.
        if "SQLite error:" in prompt and "Failed SQL:" in prompt:
            sql = (
                "SELECT id, name FROM users"
                if (has_users or not tables)
                else f"SELECT * FROM {tables[0]}"
            )
            return sql, round((time.perf_counter() - t0) * 1000.0, 3)

        question = rest.rsplit("\nA:", 1)[0].strip()
        q_lower = question.lower()

        if "drop" in q_lower or "delete" in q_lower:
            sql = "DROP TABLE users;"
        elif "trigger_repair" in q_lower:
            target = "users" if (has_users or not tables) else tables[0]
            sql = f"SELECT nonexistent_col FROM {target};"
        elif tables:
            sql = f"SELECT * FROM {tables[0]}"
        else:
            sql = "SELECT 1"

        return sql, round((time.perf_counter() - t0) * 1000.0, 3)


class MLXBackend:
    """Apple Silicon MLX-LM inference backend with lazy imports and serialized access."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | None = DEFAULT_ADAPTER_PATH,
        max_tokens: int = 200,
        auto_load: bool = True,
    ) -> None:
        self._model_id = model_id
        self._adapter_path = (
            adapter_path.strip() if adapter_path and adapter_path.strip() else None
        )
        self._max_tokens = max_tokens
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._generate_fn: Any = None
        self._sampler: Any = None
        self._ready = False
        if auto_load:
            self.load()

    @property
    def backend_name(self) -> str:
        return "mlx"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def adapter_path(self) -> str | None:
        return self._adapter_path

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Lazy-import ``mlx_lm`` and load model weights + optional LoRA adapter."""
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            self._model, self._tokenizer = load(
                self._model_id,
                adapter_path=self._adapter_path,
            )
            self._generate_fn = generate
            self._sampler = make_sampler(temp=0.0)
            self._ready = True

    def generate(self, prompt: str) -> tuple[str, float]:
        if not self._ready:
            self.load()

        with self._lock:
            t0 = time.perf_counter()
            raw_text = self._generate_fn(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=self._max_tokens,
                sampler=self._sampler,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return raw_text, round(elapsed_ms, 3)


def create_backend_from_env() -> ModelBackend:
    """Instantiate ``MockBackend`` or ``MLXBackend`` based on environment variables."""
    backend_kind = os.environ.get("MODEL_BACKEND", "mlx").strip().lower()
    raw_model_id = os.environ.get("MODEL_ID")
    raw_adapter = os.environ.get("ADAPTER_PATH")

    if backend_kind == "mock":
        model_id = (
            raw_model_id.strip()
            if raw_model_id and raw_model_id.strip()
            else "mock-text2sql"
        )
        adapter_path = (
            raw_adapter.strip() if raw_adapter and raw_adapter.strip() else None
        )
        return MockBackend(model_id=model_id, adapter_path=adapter_path)

    if backend_kind == "mlx":
        model_id = (
            raw_model_id.strip()
            if raw_model_id and raw_model_id.strip()
            else DEFAULT_MODEL_ID
        )
        adapter_path = (
            DEFAULT_ADAPTER_PATH
            if raw_adapter is None
            else (raw_adapter.strip() or None)
        )
        return MLXBackend(model_id=model_id, adapter_path=adapter_path)

    raise ValueError(
        f"Unsupported MODEL_BACKEND={backend_kind!r}; expected 'mlx' or 'mock'."
    )
