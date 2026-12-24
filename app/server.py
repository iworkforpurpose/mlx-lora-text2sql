"""FastAPI serving layer for guarded text-to-SQL with bounded self-repair."""

from __future__ import annotations

import json
import logging
import math
import threading
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any

import anyio
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.model_backend import ModelBackend, create_backend_from_env
from app.repair import PipelineResult, run_text2sql_pipeline

logger = logging.getLogger("app.server")


class QueryRequest(BaseModel):
    """Request payload for guarded SQL generation and optional bounded repair."""

    schema_ddl: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    # Bench-Hard (n=200) showed 1-retry adds +1159ms p95 latency for +0.0pp Exec Match
    # on single-turn 2B LoRA; keep bounded self-repair opt-in (max_retries=1..2).
    max_retries: int = Field(0, ge=0, le=2)
    max_rows: int = Field(100, ge=1, le=1000)
    timeout_s: float = Field(0.5, gt=0.0, le=5.0)
    enforce_schema_tables: bool = True


class AttemptTraceResponse(BaseModel):
    attempt: int
    prompt: str
    raw_output: str
    raw_sql: str
    sanitized_sql: str | None
    guardrail_allowed: bool
    blocked_reason: str | None
    executed: bool
    row_count: int
    generation_ms: float
    execution_ms: float
    error: str | None


class QueryResponse(BaseModel):
    request_id: str
    sql: str | None
    raw_sql: str
    executed: bool
    repaired: bool
    attempts: int
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    latency_ms: float
    generation_ms: float
    execution_ms: float
    blocked_reason: str | None
    error: str | None
    trace: list[AttemptTraceResponse]


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_id: str
    adapter_path: str | None
    ready: bool


class MetricsResponse(BaseModel):
    total_requests: int
    succeeded: int
    failed: int
    blocked_by_guardrail: int
    first_pass_succeeded: int
    repair_attempted: int
    repair_succeeded: int
    first_pass_success_rate: float
    repair_recovery_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct * len(sorted_values)) - 1))
    return round(sorted_values[idx], 3)


class MetricsStore:
    """Thread-safe in-memory service telemetry and rolling latency percentiles."""

    def __init__(self, window_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.succeeded = 0
        self.failed = 0
        self.blocked_by_guardrail = 0
        self.first_pass_succeeded = 0
        self.repair_attempted = 0
        self.repair_succeeded = 0
        self._latencies_ms: deque[float] = deque(maxlen=window_size)

    def record(self, result: PipelineResult) -> None:
        with self._lock:
            self.total_requests += 1
            self._latencies_ms.append(result.total_ms)

            if result.executed:
                self.succeeded += 1
                if result.repaired:
                    self.repair_attempted += 1
                    self.repair_succeeded += 1
                else:
                    self.first_pass_succeeded += 1
            else:
                self.failed += 1
                if result.blocked_reason is not None:
                    self.blocked_by_guardrail += 1
                if result.attempts > 1:
                    self.repair_attempted += 1

    def snapshot(self) -> MetricsResponse:
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            first_pass_rate = (
                round(self.first_pass_succeeded / self.total_requests, 4)
                if self.total_requests > 0
                else 0.0
            )
            repair_rate = (
                round(self.repair_succeeded / self.repair_attempted, 4)
                if self.repair_attempted > 0
                else 0.0
            )
            return MetricsResponse(
                total_requests=self.total_requests,
                succeeded=self.succeeded,
                failed=self.failed,
                blocked_by_guardrail=self.blocked_by_guardrail,
                first_pass_succeeded=self.first_pass_succeeded,
                repair_attempted=self.repair_attempted,
                repair_succeeded=self.repair_succeeded,
                first_pass_success_rate=first_pass_rate,
                repair_recovery_rate=repair_rate,
                p50_latency_ms=_percentile(sorted_lat, 0.50),
                p95_latency_ms=_percentile(sorted_lat, 0.95),
            )


def _get_backend(request: Request) -> ModelBackend:
    backend = getattr(request.app.state, "backend", None)
    if backend is None:
        backend = create_backend_from_env()
        request.app.state.backend = backend
    return backend


def _get_metrics(request: Request) -> MetricsStore:
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is None:
        metrics = MetricsStore()
        request.app.state.metrics = metrics
    return metrics


def create_app(backend: ModelBackend | None = None) -> FastAPI:
    """Create a configured FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if backend is not None:
            application.state.backend = backend
        elif getattr(application.state, "injected_backend", None) is not None:
            application.state.backend = application.state.injected_backend
        else:
            application.state.backend = create_backend_from_env()
        application.state.metrics = MetricsStore()
        yield

    application = FastAPI(
        title="Guarded Text-to-SQL Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.injected_backend = backend
    application.state.backend = backend
    application.state.metrics = MetricsStore()

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        active_backend = _get_backend(request)
        return HealthResponse(
            status="ok" if active_backend.ready else "degraded",
            backend=active_backend.backend_name,
            model_id=active_backend.model_id,
            adapter_path=active_backend.adapter_path,
            ready=active_backend.ready,
        )

    @application.get("/metrics", response_model=MetricsResponse)
    async def metrics(request: Request) -> MetricsResponse:
        return _get_metrics(request).snapshot()

    @application.post("/v1/query", response_model=QueryResponse)
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        request_id = uuid.uuid4().hex
        active_backend = _get_backend(request)
        metrics_store = _get_metrics(request)

        result = await anyio.to_thread.run_sync(
            lambda: run_text2sql_pipeline(
                schema_ddl=payload.schema_ddl,
                question=payload.question,
                generate_fn=active_backend.generate,
                max_retries=payload.max_retries,
                max_rows=payload.max_rows,
                timeout_s=payload.timeout_s,
                enforce_schema_tables=payload.enforce_schema_tables,
            )
        )
        metrics_store.record(result)

        status_label = (
            "ok"
            if result.executed
            else ("blocked" if result.blocked_reason is not None else "error")
        )
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "status": status_label,
                    "attempts": result.attempts,
                    "repaired": result.repaired,
                    "blocked_reason": result.blocked_reason,
                    "error": result.error,
                    "latency_ms": result.total_ms,
                    "generation_ms": result.generation_ms,
                    "execution_ms": result.execution_ms,
                }
            )
        )

        return QueryResponse(
            request_id=request_id,
            sql=result.sql,
            raw_sql=result.raw_sql,
            executed=result.executed,
            repaired=result.repaired,
            attempts=result.attempts,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            latency_ms=result.total_ms,
            generation_ms=result.generation_ms,
            execution_ms=result.execution_ms,
            blocked_reason=result.blocked_reason,
            error=result.error,
            trace=[AttemptTraceResponse(**asdict(item)) for item in result.trace],
        )

    return application


app = create_app()
