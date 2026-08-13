"""The actual analytics logic, kept independent of the MCP protocol
plumbing in ``server.py`` so it can be unit-tested directly against a
real SQLite connection with no MCP client/server round-trip involved.

Every function here takes a ``sqlite3.Connection`` explicitly rather
than reaching for a module-level global, so tests can point each one at
a small, purpose-built in-memory database instead of the full generated
dataset.
"""

from __future__ import annotations

import sqlite3
from typing import Literal

from .sql_safety import validate_and_cap

AggFunc = Literal["sum", "avg", "count", "min", "max"]
Granularity = Literal["day", "week", "month"]

_VALID_AGGS: set[str] = {"sum", "avg", "count", "min", "max"}
_VALID_GRANULARITIES: set[str] = {"day", "week", "month"}


class ToolError(ValueError):
    """Raised for any tool-usage error: unknown table/column, bad argument, etc."""


def list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
    return [r[0] for r in rows]


def _table_columns(conn: sqlite3.Connection, table: str) -> list[tuple[str, str]]:
    if table not in list_tables(conn):
        raise ToolError(f"unknown table: {table!r}")
    rows = conn.execute(f"PRAGMA table_info({_quote_identifier(table)})").fetchall()
    return [(r[1], r[2]) for r in rows]  # (name, type)


def _quote_identifier(name: str) -> str:
    # SQLite identifier quoting: double the internal quotes, wrap in double quotes.
    return '"' + name.replace('"', '""') + '"'


def describe_table(conn: sqlite3.Connection, table: str) -> dict:
    columns = _table_columns(conn, table)
    row_count = conn.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()[0]
    return {
        "table": table,
        "row_count": row_count,
        "columns": [{"name": name, "type": type_} for name, type_ in columns],
    }


def run_sql(conn: sqlite3.Connection, query: str) -> dict:
    safe_query = validate_and_cap(query)
    cursor = conn.execute(safe_query)
    columns = [d[0] for d in cursor.description] if cursor.description else []
    rows = [list(row) for row in cursor.fetchall()]
    return {"columns": columns, "rows": rows, "executed_query": safe_query}


def _validate_column(conn: sqlite3.Connection, table: str, column: str, label: str) -> None:
    columns = {name for name, _ in _table_columns(conn, table)}
    if column not in columns:
        raise ToolError(f"unknown {label} column {column!r} on table {table!r}")


def aggregate(
    conn: sqlite3.Connection,
    table: str,
    group_by: str,
    metric: str | None = None,
    agg: AggFunc = "count",
) -> dict:
    """Single-table group-by aggregation: e.g. "orders per status" or
    "average unit_price by category". Cross-table metrics like revenue
    (which needs a join) go through ``run_sql`` instead -- this tool
    exists for the common case where a raw SQL string would be overkill,
    and because its arguments are validated against the real schema
    rather than being interpolated raw, it's a strictly safer surface
    for that common case.
    """
    if agg not in _VALID_AGGS:
        raise ToolError(f"unknown aggregation function: {agg!r} (expected one of {sorted(_VALID_AGGS)})")
    _validate_column(conn, table, group_by, "group_by")

    if agg == "count":
        metric_expr = "COUNT(*)"
    else:
        if metric is None:
            raise ToolError(f"agg={agg!r} requires a metric column")
        _validate_column(conn, table, metric, "metric")
        metric_expr = f"{agg.upper()}({_quote_identifier(metric)})"

    sql = (
        f"SELECT {_quote_identifier(group_by)} AS group_value, {metric_expr} AS value "
        f"FROM {_quote_identifier(table)} "
        f"GROUP BY {_quote_identifier(group_by)} "
        f"ORDER BY value DESC"
    )
    rows = conn.execute(sql).fetchall()
    return {
        "table": table,
        "group_by": group_by,
        "metric": metric,
        "agg": agg,
        "groups": [{"group": row[0], "value": row[1]} for row in rows],
    }


_GRANULARITY_FORMAT = {
    "day": "%Y-%m-%d",
    "week": "%Y-W%W",
    "month": "%Y-%m",
}


def time_series(
    conn: sqlite3.Connection,
    table: str,
    date_column: str,
    value_column: str | None = None,
    granularity: Granularity = "day",
    agg: AggFunc = "sum",
) -> dict:
    """Buckets ``date_column`` by ``granularity`` and aggregates ``value_column``
    (or counts rows if ``value_column`` is omitted) within each bucket.
    """
    if granularity not in _VALID_GRANULARITIES:
        raise ToolError(f"unknown granularity: {granularity!r} (expected one of {sorted(_VALID_GRANULARITIES)})")
    if agg not in _VALID_AGGS:
        raise ToolError(f"unknown aggregation function: {agg!r}")
    _validate_column(conn, table, date_column, "date")

    if value_column is None:
        metric_expr = "COUNT(*)"
    else:
        _validate_column(conn, table, value_column, "value")
        metric_expr = f"{agg.upper()}({_quote_identifier(value_column)})"

    strftime_fmt = _GRANULARITY_FORMAT[granularity]
    sql = (
        f"SELECT strftime('{strftime_fmt}', {_quote_identifier(date_column)}) AS period, {metric_expr} AS value "
        f"FROM {_quote_identifier(table)} "
        f"GROUP BY period "
        f"ORDER BY period ASC"
    )
    rows = conn.execute(sql).fetchall()
    return {
        "table": table,
        "date_column": date_column,
        "value_column": value_column,
        "granularity": granularity,
        "agg": agg,
        "points": [{"period": row[0], "value": row[1]} for row in rows],
    }
