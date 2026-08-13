import pytest

from mcp_server.sql_safety import DEFAULT_LIMIT, MAX_LIMIT, UnsafeQueryError, validate_and_cap


def test_allows_a_plain_select():
    result = validate_and_cap("SELECT * FROM orders")
    assert result.startswith("SELECT * FROM orders")
    assert f"LIMIT {DEFAULT_LIMIT}" in result


def test_allows_a_cte_select():
    sql = "WITH recent AS (SELECT * FROM orders) SELECT * FROM recent"
    result = validate_and_cap(sql)
    assert "recent" in result


def test_preserves_an_explicit_limit_under_the_cap():
    result = validate_and_cap("SELECT * FROM orders LIMIT 10")
    assert "LIMIT 10" in result
    assert result.count("LIMIT") == 1


def test_caps_an_explicit_limit_over_the_max():
    result = validate_and_cap(f"SELECT * FROM orders LIMIT {MAX_LIMIT + 500}")
    assert f"LIMIT {MAX_LIMIT}" in result
    assert str(MAX_LIMIT + 500) not in result


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE orders SET status = 'completed'",
        "DROP TABLE orders",
        "INSERT INTO orders VALUES (1,1,1,1,'2026-01-01','completed')",
        "ALTER TABLE orders ADD COLUMN x TEXT",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'x.db' AS x",
        "WITH x AS (SELECT 1) INSERT INTO orders SELECT * FROM x",
    ],
)
def test_rejects_write_and_ddl_statements(sql):
    with pytest.raises(UnsafeQueryError):
        validate_and_cap(sql)


def test_rejects_multiple_statements():
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("SELECT * FROM orders; DROP TABLE orders")


def test_rejects_statements_starting_with_something_other_than_select_or_with():
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("EXPLAIN SELECT * FROM orders")


def test_rejects_sql_comments():
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("SELECT * FROM orders -- ; DROP TABLE orders")
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("SELECT * FROM orders /* sneaky */")


def test_rejects_empty_query():
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("   ")


def test_trailing_semicolon_alone_is_fine():
    result = validate_and_cap("SELECT * FROM orders;")
    assert "SELECT * FROM orders" in result


def test_is_case_insensitive_for_forbidden_keywords():
    with pytest.raises(UnsafeQueryError):
        validate_and_cap("select * from orders; Drop Table orders")
