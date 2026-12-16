"""Layer 2 in SQL: the rules and reconciliations of checks.py, run as SQL queries on a SQLite database.

This is a second, independent implementation of the Layer 2 rules (pandas in checks.py, SQL here).
It mirrors how the checks would run in a bank, directly against the stress-test results database,
and the tests check that both implementations flag the same errors.

    from sql_checks import run_sql_checks
    findings = run_sql_checks(portfolio, scenarios, ledger, losses, capital)
"""
import re
import sqlite3
from pathlib import Path

from checks import Finding

SQL_FILE = Path(__file__).resolve().parent / "sql" / "checks.sql"


def load_queries(path=SQL_FILE):
    """Split checks.sql into {name: query} using the '-- name:' markers."""
    text = Path(path).read_text()
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def build_database(portfolio, scenarios, ledger, losses, capital):
    """Load the five tables into an in-memory SQLite database."""
    con = sqlite3.connect(":memory:")
    for name, df in [("portfolio", portfolio), ("scenarios", scenarios), ("ledger", ledger),
                     ("losses", losses), ("capital", capital)]:
        df.to_sql(name, con, index=False)
    return con


def run_sql_checks(portfolio, scenarios, ledger, losses, capital, max_rows=3):
    con = build_database(portfolio, scenarios, ledger, losses, capital)
    findings = []
    try:
        for name, query in load_queries().items():
            cur = con.execute(query)
            rows = cur.fetchall()
            if rows:
                cols = [d[0] for d in cur.description]
                shown = "; ".join(", ".join(f"{c}={_fmt(v)}" for c, v in zip(cols, r)) for r in rows[:max_rows])
                more = f" (+{len(rows) - max_rows} more)" if len(rows) > max_rows else ""
                findings.append(Finding("L2-SQL", name, f"{len(rows)} row(s): {shown}{more}"))
    finally:
        con.close()
    return findings


def _fmt(v):
    return f"{v:,.4g}" if isinstance(v, float) else str(v)
