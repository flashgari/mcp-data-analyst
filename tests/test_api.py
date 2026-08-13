from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.app import create_app


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(id: str, name: str, input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def message(content: list, stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


@pytest.fixture
def db(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL, order_date TEXT, status TEXT);
        INSERT INTO orders VALUES
            (1, 'West', 100.0, '2026-01-05', 'completed'),
            (2, 'West', 50.0, '2026-01-06', 'completed');
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("MCP_DATA_ANALYST_DB", str(db_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return db_path


def test_health(db):
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_index_serves_the_dashboard(db):
    with TestClient(create_app()) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "MCP Data Analyst" in response.text


def test_list_tools(db):
    with TestClient(create_app()) as client:
        response = client.get("/api/tools")
    assert response.status_code == 200
    names = {t["name"] for t in response.json()["tools"]}
    assert names == {"list_tables", "describe_table", "run_sql", "aggregate", "time_series"}


def test_ask_with_injected_scripted_client(db):
    scripted = iter(
        [
            message(
                [tool_use_block("t1", "aggregate", {"table": "orders", "group_by": "status", "agg": "count"})],
                stop_reason="tool_use",
            ),
            message([text_block("Most orders complete successfully.")], stop_reason="end_turn"),
        ]
    )
    app = create_app(create_message=lambda **_: next(scripted))
    with TestClient(app) as client:
        response = client.post("/api/ask", json={"question": "How are orders trending?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Most orders complete successfully."
    assert body["mode"] == "test"
    assert body["chart"]["type"] == "bar"
    assert body["tool_calls"] == [{"name": "aggregate", "arguments": {"table": "orders", "group_by": "status", "agg": "count"}, "is_error": False}]


def test_ask_falls_back_to_demo_mode_without_an_api_key(db):
    app = create_app()  # no injected client, and ANTHROPIC_API_KEY is unset by the db fixture
    with TestClient(app) as client:
        response = client.post("/api/ask", json={"question": "What's the order status breakdown?"})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "demo"
    assert "[demo mode]" in body["answer"]
    assert body["chart"] is not None


def test_ask_rejects_a_missing_question_field(db):
    with TestClient(create_app()) as client:
        response = client.post("/api/ask", json={})
    assert response.status_code == 422


def test_ask_returns_502_when_the_agent_cannot_finish(db):
    def always_call_tool(**_):
        return message([tool_use_block("t", "list_tables", {})], stop_reason="tool_use")

    app = create_app(create_message=always_call_tool)
    with TestClient(app) as client:
        response = client.post("/api/ask", json={"question": "loop forever"})
    assert response.status_code == 502
