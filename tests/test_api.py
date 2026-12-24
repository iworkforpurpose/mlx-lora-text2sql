"""FastAPI serving layer contract tests using MODEL_BACKEND=mock."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.server import create_app

TEST_DDL = """
CREATE TABLE users (id INT PRIMARY KEY, name TEXT);
INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');
""".strip()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODEL_BACKEND", "mock")
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.delenv("ADAPTER_PATH", raising=False)
    test_app = create_app()
    with TestClient(test_app) as c:
        yield c


def test_health_returns_mock_backend_ready(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["backend"] == "mock"
    assert data["ready"] is True
    assert data["model_id"]
    assert data["adapter_path"] is None


def test_query_happy_path_executes_and_injects_limit(client: TestClient) -> None:
    resp = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "List all users"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["request_id"]
    assert data["executed"] is True
    assert data["repaired"] is False
    assert data["attempts"] == 1
    assert data["columns"] == ["id", "name"]
    assert data["rows"] == [[1, "Alice"], [2, "Bob"]]
    assert data["row_count"] == 2
    assert "LIMIT 100" in data["sql"]
    assert data["blocked_reason"] is None
    assert data["error"] is None
    assert data["latency_ms"] >= 0.0
    assert len(data["trace"]) == 1


def test_query_guardrail_blocks_drop_without_retry(client: TestClient) -> None:
    resp = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "drop users table"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["executed"] is False
    assert data["repaired"] is False
    assert data["attempts"] == 1
    assert data["sql"] is None
    assert data["blocked_reason"]
    assert len(data["trace"]) == 1


def test_query_default_uses_zero_retries(client: TestClient) -> None:
    resp = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "Please trigger_repair for users"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["executed"] is False
    assert data["repaired"] is False
    assert data["attempts"] == 1
    assert "no such column" in (data["error"] or "").lower()
    assert len(data["trace"]) == 1


def test_query_trigger_repair_recovers_on_retry(client: TestClient) -> None:
    resp = client.post(
        "/v1/query",
        json={
            "schema_ddl": TEST_DDL,
            "question": "Please trigger_repair for users",
            "max_retries": 1,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["executed"] is True
    assert data["repaired"] is True
    assert data["attempts"] == 2
    assert data["columns"] == ["id", "name"]
    assert data["rows"] == [[1, "Alice"], [2, "Bob"]]
    assert data["blocked_reason"] is None
    assert data["error"] is None
    assert len(data["trace"]) == 2
    assert data["trace"][0]["executed"] is False
    assert "no such column" in (data["trace"][0]["error"] or "").lower()
    assert data["trace"][1]["executed"] is True


def test_metrics_tracks_counts_rates_and_percentiles(client: TestClient) -> None:
    r1 = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "List all users"},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "drop users table"},
    )
    assert r2.status_code == 200

    r3 = client.post(
        "/v1/query",
        json={"schema_ddl": TEST_DDL, "question": "trigger_repair on users", "max_retries": 1},
    )
    assert r3.status_code == 200

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    m = metrics.json()
    assert m["total_requests"] == 3
    assert m["succeeded"] == 2
    assert m["failed"] == 1
    assert m["blocked_by_guardrail"] == 1
    assert m["first_pass_succeeded"] == 1
    assert m["repair_attempted"] == 1
    assert m["repair_succeeded"] == 1
    assert m["first_pass_success_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["repair_recovery_rate"] == pytest.approx(1.0)
    assert m["p50_latency_ms"] >= 0.0
    assert m["p95_latency_ms"] >= m["p50_latency_ms"]


def test_query_rejects_empty_schema_or_question(client: TestClient) -> None:
    r1 = client.post("/v1/query", json={"schema_ddl": "", "question": "List users"})
    assert r1.status_code == 422

    r2 = client.post("/v1/query", json={"schema_ddl": TEST_DDL, "question": ""})
    assert r2.status_code == 422


def test_mlx_backend_empty_adapter_normalizes_to_none_without_loading() -> None:
    import sys

    from app.model_backend import MLXBackend

    backend = MLXBackend(adapter_path="", auto_load=False)
    assert backend.backend_name == "mlx"
    assert backend.adapter_path is None
    assert backend.ready is False
    assert "mlx" not in sys.modules
    assert "mlx_lm" not in sys.modules
