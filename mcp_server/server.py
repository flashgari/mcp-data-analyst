"""The MCP server: registers the analytics functions in ``tools.py`` as
real MCP tools over the generated sales dataset, reachable over stdio --
the same transport a real MCP host (Claude Desktop, this project's own
agent, or any other MCP client) connects through.

    python3 -m mcp_server.server              # runs the stdio server
    MCP_DATA_ANALYST_DB=/path/to.db python3 -m mcp_server.server
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import tools as _tools

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sales.db"


def _connect() -> sqlite3.Connection:
    db_path = os.environ.get("MCP_DATA_ANALYST_DB", str(DEFAULT_DB_PATH))
    return sqlite3.connect(db_path)


def build_server() -> MCPServer:
    server = MCPServer(
        "data-analyst",
        instructions=(
            "Tools for querying a synthetic e-commerce sales dataset "
            "(customers, products, orders). Use list_tables/describe_table "
            "to discover the schema, aggregate/time_series for common "
            "group-by and trend questions, and run_sql (read-only, "
            "automatically row-capped) for anything else."
        ),
    )

    @server.tool()
    def list_tables() -> list[str]:
        """List every table in the dataset."""
        conn = _connect()
        try:
            return _tools.list_tables(conn)
        finally:
            conn.close()

    @server.tool()
    def describe_table(table: str) -> dict[str, Any]:
        """Describe a table's columns and row count."""
        conn = _connect()
        try:
            return _tools.describe_table(conn, table)
        finally:
            conn.close()

    @server.tool()
    def run_sql(query: str) -> dict[str, Any]:
        """Run a read-only SELECT/CTE query. Automatically row-capped; writes and DDL are rejected."""
        conn = _connect()
        try:
            return _tools.run_sql(conn, query)
        finally:
            conn.close()

    @server.tool()
    def aggregate(table: str, group_by: str, metric: str | None = None, agg: str = "count") -> dict[str, Any]:
        """Group-by aggregation on one table, e.g. order count by region, or average unit_price by category.

        agg is one of: sum, avg, count, min, max. metric is required unless agg is "count".
        """
        conn = _connect()
        try:
            return _tools.aggregate(conn, table, group_by, metric, agg)  # type: ignore[arg-type]
        finally:
            conn.close()

    @server.tool()
    def time_series(
        table: str,
        date_column: str,
        value_column: str | None = None,
        granularity: str = "day",
        agg: str = "sum",
    ) -> dict[str, Any]:
        """Bucket a date column into a day/week/month time series, aggregating value_column (or counting rows if omitted)."""
        conn = _connect()
        try:
            return _tools.time_series(conn, table, date_column, value_column, granularity, agg)  # type: ignore[arg-type]
        finally:
            conn.close()

    return server


server = build_server()

if __name__ == "__main__":
    server.run("stdio")
