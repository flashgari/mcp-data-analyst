import sqlite3

import pytest

from mcp_server import tools


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            region TEXT NOT NULL,
            amount REAL NOT NULL,
            order_date TEXT NOT NULL
        );
        INSERT INTO orders VALUES
            (1, 'West', 100.0, '2026-01-05'),
            (2, 'West', 50.0,  '2026-01-06'),
            (3, 'East', 75.0,  '2026-01-06'),
            (4, 'East', 25.0,  '2026-02-10'),
            (5, 'South', 10.0, '2026-02-11');
        """
    )
    yield conn
    conn.close()


def test_list_tables(conn):
    assert tools.list_tables(conn) == ["orders"]


def test_describe_table(conn):
    result = tools.describe_table(conn, "orders")
    assert result["row_count"] == 5
    names = [c["name"] for c in result["columns"]]
    assert names == ["id", "region", "amount", "order_date"]


def test_describe_unknown_table_raises(conn):
    with pytest.raises(tools.ToolError):
        tools.describe_table(conn, "ghost")


class TestRunSql:
    def test_returns_columns_and_rows(self, conn):
        result = tools.run_sql(conn, "SELECT region, amount FROM orders WHERE region = 'West'")
        assert result["columns"] == ["region", "amount"]
        assert sorted(row[1] for row in result["rows"]) == [50.0, 100.0]

    def test_rejects_unsafe_queries(self, conn):
        with pytest.raises(Exception):  # UnsafeQueryError, re-raised through validate_and_cap
            tools.run_sql(conn, "DROP TABLE orders")


class TestAggregate:
    def test_count_by_group(self, conn):
        result = tools.aggregate(conn, "orders", group_by="region", agg="count")
        by_group = {g["group"]: g["value"] for g in result["groups"]}
        assert by_group == {"West": 2, "East": 2, "South": 1}

    def test_sum_metric_by_group(self, conn):
        result = tools.aggregate(conn, "orders", group_by="region", metric="amount", agg="sum")
        by_group = {g["group"]: g["value"] for g in result["groups"]}
        assert by_group["West"] == pytest.approx(150.0)
        assert by_group["East"] == pytest.approx(100.0)

    def test_results_sorted_descending_by_value(self, conn):
        result = tools.aggregate(conn, "orders", group_by="region", metric="amount", agg="sum")
        values = [g["value"] for g in result["groups"]]
        assert values == sorted(values, reverse=True)

    def test_unknown_table_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.aggregate(conn, "ghost", group_by="region")

    def test_unknown_group_by_column_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.aggregate(conn, "orders", group_by="ghost_column")

    def test_non_count_agg_without_metric_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.aggregate(conn, "orders", group_by="region", agg="sum")

    def test_unknown_agg_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.aggregate(conn, "orders", group_by="region", agg="median")  # type: ignore[arg-type]

    def test_sql_injection_attempt_in_group_by_is_rejected(self, conn):
        with pytest.raises(tools.ToolError):
            tools.aggregate(conn, "orders", group_by="region; DROP TABLE orders; --")


class TestTimeSeries:
    def test_daily_counts(self, conn):
        result = tools.time_series(conn, "orders", date_column="order_date", granularity="day")
        by_period = {p["period"]: p["value"] for p in result["points"]}
        assert by_period["2026-01-06"] == 2
        assert by_period["2026-01-05"] == 1

    def test_monthly_sum(self, conn):
        result = tools.time_series(
            conn, "orders", date_column="order_date", value_column="amount", granularity="month", agg="sum"
        )
        by_period = {p["period"]: p["value"] for p in result["points"]}
        assert by_period["2026-01"] == pytest.approx(225.0)
        assert by_period["2026-02"] == pytest.approx(35.0)

    def test_points_sorted_ascending_by_period(self, conn):
        result = tools.time_series(conn, "orders", date_column="order_date", granularity="day")
        periods = [p["period"] for p in result["points"]]
        assert periods == sorted(periods)

    def test_unknown_granularity_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.time_series(conn, "orders", date_column="order_date", granularity="year")  # type: ignore[arg-type]

    def test_unknown_date_column_raises(self, conn):
        with pytest.raises(tools.ToolError):
            tools.time_series(conn, "orders", date_column="ghost")
