"""Tests the MCP server through the real protocol, not by calling the
wrapped functions directly. test_server_over_stdio_subprocess in
particular crosses an actual process boundary -- a real subprocess
speaking the real stdio JSON-RPC transport -- the same path a real MCP
host like Claude Desktop would take, not an in-process shortcut.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_server.server import build_server

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def small_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL, order_date TEXT);
        INSERT INTO orders VALUES
            (1, 'West', 100.0, '2026-01-05'),
            (2, 'East', 50.0, '2026-01-06');
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("MCP_DATA_ANALYST_DB", str(db_path))
    return db_path


@pytest.mark.asyncio
async def test_lists_all_five_tools(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.list_tools()
        names = sorted(t.name for t in result.tools)
        assert names == ["aggregate", "describe_table", "list_tables", "run_sql", "time_series"]


@pytest.mark.asyncio
async def test_list_tables_tool(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.call_tool("list_tables", {})
        assert result.is_error is False
        assert result.structured_content == {"result": ["orders"]}


@pytest.mark.asyncio
async def test_describe_table_tool(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.call_tool("describe_table", {"table": "orders"})
        assert result.structured_content["row_count"] == 2


@pytest.mark.asyncio
async def test_aggregate_tool(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.call_tool(
            "aggregate", {"table": "orders", "group_by": "region", "metric": "amount", "agg": "sum"}
        )
        groups = {g["group"]: g["value"] for g in result.structured_content["groups"]}
        assert groups == {"West": 100.0, "East": 50.0}


@pytest.mark.asyncio
async def test_run_sql_tool_rejects_writes(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.call_tool("run_sql", {"query": "DELETE FROM orders"})
        assert result.is_error is True
        assert "only SELECT queries are allowed" in result.content[0].text


@pytest.mark.asyncio
async def test_unknown_table_surfaces_as_tool_error(small_db):
    server = build_server()
    async with Client(server) as client:
        result = await client.call_tool("describe_table", {"table": "ghost"})
        assert result.is_error is True
        assert "unknown table" in result.content[0].text


@pytest.mark.asyncio
async def test_server_over_stdio_subprocess(small_db):
    """The real deal: spawns mcp_server.server as an actual OS subprocess
    and talks to it over stdio, exactly as a real MCP host would."""
    env = {**os.environ, "MCP_DATA_ANALYST_DB": str(small_db)}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(REPO_ROOT),
        env=env,
    )
    async with Client(stdio_client(params)) as client:
        tools = await client.list_tools()
        assert {t.name for t in tools.tools} == {
            "list_tables",
            "describe_table",
            "run_sql",
            "aggregate",
            "time_series",
        }
        result = await client.call_tool("list_tables", {})
        assert result.structured_content == {"result": ["orders"]}
