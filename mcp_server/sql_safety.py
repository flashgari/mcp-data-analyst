"""Read-only SQL guard for the ``run_sql`` tool -- the one tool in this
MCP server that takes an arbitrary string from the model, so it's the
one that needs an actual safety boundary rather than trusting the caller.

Rules enforced, in order:

1. No SQL comments (``--`` or ``/* */``) -- simplest way to close off an
   entire class of "hide a semicolon or keyword from a naive scanner"
   tricks, and legitimate analytical queries never need them here.
2. Exactly one statement: a bare ``;`` anywhere is rejected outright
   rather than trying to figure out which statement was "the real one."
3. The statement must begin with ``SELECT`` or ``WITH`` (for CTEs) --
   but that alone isn't sufficient, since SQLite allows a CTE to prefix
   a write statement (``WITH x AS (...) INSERT INTO t SELECT * FROM x``
   is valid SQL), so:
4. Every identifier-shaped token in the *entire* query is checked
   against a blacklist of write/DDL/pragma keywords, not just the first
   word.
5. A ``LIMIT`` is enforced: injected at a default if missing, capped if
   present and too large. Read-only doesn't mean unbounded -- a
   `SELECT *` over every order without a cap is still a footgun for
   whatever's rendering the result.
"""

from __future__ import annotations

import re

MAX_LIMIT = 500
DEFAULT_LIMIT = 100

FORBIDDEN_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "attach",
    "detach",
    "pragma",
    "vacuum",
    "reindex",
    "truncate",
    "grant",
    "revoke",
}

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LIMIT_RE = re.compile(r"\blimit\s+(\d+)\b", re.IGNORECASE)


class UnsafeQueryError(ValueError):
    """Raised when a query fails the read-only safety check."""


def validate_and_cap(sql: str) -> str:
    """Returns a safe-to-execute version of ``sql``, or raises UnsafeQueryError."""
    if "--" in sql or "/*" in sql:
        raise UnsafeQueryError("SQL comments are not allowed")

    stripped = sql.strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        raise UnsafeQueryError("only a single SQL statement is allowed")
    if not stripped:
        raise UnsafeQueryError("empty query")

    first_word = stripped.lower().split(None, 1)[0]
    if first_word not in ("select", "with"):
        raise UnsafeQueryError("only SELECT queries are allowed")

    tokens = {t.lower() for t in _TOKEN_RE.findall(stripped)}
    forbidden = tokens & FORBIDDEN_KEYWORDS
    if forbidden:
        raise UnsafeQueryError(f"forbidden keyword(s) in query: {', '.join(sorted(forbidden))}")

    match = _LIMIT_RE.search(stripped)
    if match:
        requested = int(match.group(1))
        if requested > MAX_LIMIT:
            return _LIMIT_RE.sub(f"LIMIT {MAX_LIMIT}", stripped)
        return stripped
    return f"{stripped}\nLIMIT {DEFAULT_LIMIT}"
