"""The SQL implementation of Layer 2 must agree with the pandas one, and pass a clean run."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checks import layer2_rules
from data import make_ledger_totals, make_portfolio, make_scenarios
from engine import run_engine
from inject import ALL_ERRORS, produce_with_error
from sql_checks import load_queries, run_sql_checks


def _base():
    port, scen = make_portfolio(), make_scenarios()
    return port, scen, make_ledger_totals(port)


def test_queries_load():
    q = load_queries()
    body = lambda v: "\n".join(l for l in v.splitlines() if not l.strip().startswith("--")).strip()
    assert len(q) == 15 and all(body(v).upper().startswith(("SELECT", "WITH")) for v in q.values())


def test_clean_run_passes_every_sql_check():
    port, scen, ledger = _base()
    losses, capital, _ = run_engine(port, scen)
    assert run_sql_checks(port, scen, ledger, losses, capital) == []


@pytest.mark.parametrize("family,fn", ALL_ERRORS, ids=[f.__name__ for _, f in ALL_ERRORS])
def test_sql_catches_whatever_pandas_rules_catch(family, fn):
    port, scen, ledger = _base()
    rng = np.random.default_rng(1)
    for _ in range(5):
        p, s, losses, capital, text = produce_with_error(family, fn, rng, port, scen)
        pandas_hit = any(f.check != "commentary_numbers"
                         for f in layer2_rules(p, s, ledger, losses, capital, text))
        sql_hit = bool(run_sql_checks(p, s, ledger, losses, capital))
        assert sql_hit or not pandas_hit, f"{fn.__name__}: pandas rules caught it, SQL did not"


def test_sql_ratio_check_catches_stale_denominator():
    from inject import wrong_denominator
    port, scen, ledger = _base()
    p, s, losses, capital, text = produce_with_error("handoff", wrong_denominator,
                                                     np.random.default_rng(3), port, scen)
    assert any(f.check == "cet1_ratio_integrity" for f in run_sql_checks(p, s, ledger, losses, capital))
