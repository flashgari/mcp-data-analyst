"""Tests the Claude <-> MCP tool-calling loop. The MCP side is real (an
actual in-process mcp.Client talking to the real server, executing real
SQL against a real SQLite database) -- only the LLM call is faked, via a
scripted function returning objects shaped exactly like the real
anthropic SDK's Message/content-block objects. This tests 100% of this
project's own orchestration logic without spending API credits or
requiring network access.

Each test opens its own ``async with Client(...)`` block rather than
sharing one via a fixture -- an async-generator fixture wrapping a
Client here hits a known anyio/pytest-asyncio interaction where the
fixture's teardown can run in a different task than its setup (the
Client's internal task group asserts on that). Opening it inline keeps
setup and teardown in the same test coroutine and sidesteps the issue
entirely.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from mcp import Client

from agent.claude_agent import AgentError, ClaudeDataAnalystAgent
from mcp_server.server import build_server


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
        CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL, order_date TEXT);
        INSERT INTO orders VALUES
            (1, 'West', 100.0, '2026-01-05'),
            (2, 'West', 50.0, '2026-01-06'),
            (3, 'East', 25.0, '2026-01-07');
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("MCP_DATA_ANALYST_DB", str(db_path))
    return db_path


@pytest.mark.asyncio
async def test_answers_directly_without_any_tool_call(db):
    scripted = iter([message([text_block("Hello! Ask me about sales.")], stop_reason="end_turn")])
    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=lambda **_: next(scripted))
        answer = await agent.ask("hi")

    assert answer.text == "Hello! Ask me about sales."
    assert answer.tool_calls == []
    assert answer.chart is None


@pytest.mark.asyncio
async def test_single_tool_call_then_final_answer_with_chart(db):
    scripted = iter(
        [
            message(
                [
                    tool_use_block(
                        "t1", "aggregate", {"table": "orders", "group_by": "region", "metric": "amount", "agg": "sum"}
                    )
                ],
                stop_reason="tool_use",
            ),
            message([text_block("West leads with $150 in revenue.")], stop_reason="end_turn"),
        ]
    )
    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=lambda **_: next(scripted))
        answer = await agent.ask("Which region has the most revenue?")

    assert answer.text == "West leads with $150 in revenue."
    assert len(answer.tool_calls) == 1
    assert answer.tool_calls[0].name == "aggregate"
    assert answer.tool_calls[0].is_error is False

    assert answer.chart is not None
    assert answer.chart.type == "bar"
    assert dict(zip(answer.chart.labels, answer.chart.values)) == {"West": 150.0, "East": 25.0}


@pytest.mark.asyncio
async def test_time_series_tool_produces_a_line_chart(db):
    scripted = iter(
        [
            message(
                [tool_use_block("t1", "time_series", {"table": "orders", "date_column": "order_date", "granularity": "day"})],
                stop_reason="tool_use",
            ),
            message([text_block("Orders were roughly flat day over day.")], stop_reason="end_turn"),
        ]
    )
    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=lambda **_: next(scripted))
        answer = await agent.ask("How did daily order volume trend?")

    assert answer.chart.type == "line"
    assert answer.chart.labels == ["2026-01-05", "2026-01-06", "2026-01-07"]


@pytest.mark.asyncio
async def test_multiple_tool_calls_in_one_turn_are_all_executed(db):
    scripted = iter(
        [
            message(
                [
                    tool_use_block("t1", "list_tables", {}),
                    tool_use_block("t2", "describe_table", {"table": "orders"}),
                ],
                stop_reason="tool_use",
            ),
            message([text_block("There's one table, orders, with 3 rows.")], stop_reason="end_turn"),
        ]
    )
    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=lambda **_: next(scripted))
        answer = await agent.ask("What's in this dataset?")

    assert [c.name for c in answer.tool_calls] == ["list_tables", "describe_table"]


@pytest.mark.asyncio
async def test_tool_error_is_fed_back_and_the_model_can_recover(db):
    scripted = iter(
        [
            message([tool_use_block("t1", "describe_table", {"table": "ghost_table"})], stop_reason="tool_use"),
            message([text_block("That table doesn't exist; did you mean 'orders'?")], stop_reason="end_turn"),
        ]
    )
    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=lambda **_: next(scripted))
        answer = await agent.ask("Describe the widgets table")

    assert answer.tool_calls[0].is_error is True
    assert "unknown table" in answer.tool_calls[0].result_preview
    assert "doesn't exist" in answer.text


@pytest.mark.asyncio
async def test_raises_after_exceeding_the_turn_limit(db):
    def always_call_tool(**_):
        return message([tool_use_block("t", "list_tables", {})], stop_reason="tool_use")

    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=always_call_tool)
        with pytest.raises(AgentError):
            await agent.ask("loop forever")


@pytest.mark.asyncio
async def test_claude_tool_schema_is_derived_from_the_real_mcp_server(db):
    captured_tools = {}

    def capture_and_answer(**kwargs):
        captured_tools.update({t["name"]: t for t in kwargs["tools"]})
        return message([text_block("ok")], stop_reason="end_turn")

    async with Client(build_server()) as mcp_client:
        agent = ClaudeDataAnalystAgent(mcp_client, create_message=capture_and_answer)
        await agent.ask("anything")

    assert set(captured_tools) == {"list_tables", "describe_table", "run_sql", "aggregate", "time_series"}
    assert captured_tools["aggregate"]["input_schema"]["type"] == "object"
    assert "table" in captured_tools["aggregate"]["input_schema"]["properties"]
