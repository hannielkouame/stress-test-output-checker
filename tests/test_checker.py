"""Automated tests: the clean run is accepted, and every planted error type is caught."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checks import run_all_checks
from data import make_ledger_totals, make_portfolio, make_scenarios
from engine import run_engine
from inject import ALL_ERRORS, produce_with_error


def _base():
    port, scen = make_portfolio(), make_scenarios()
    return port, scen, make_ledger_totals(port)


def test_clean_run_has_no_findings():
    port, scen, ledger = _base()
    losses, capital, text = run_engine(port, scen)
    assert run_all_checks(port, scen, ledger, losses, capital, text) == []


def test_severe_is_worse_than_baseline():
    port, scen, _ = _base()
    _, capital, _ = run_engine(port, scen)
    trough = capital.groupby("scenario")["cet1_ratio"].min()
    assert trough["Severe"] < trough["Adverse"] < trough["Baseline"]


@pytest.mark.parametrize("family,fn", ALL_ERRORS, ids=[f.__name__ for _, f in ALL_ERRORS])
def test_planted_error_is_caught(family, fn):
    port, scen, ledger = _base()
    rng = np.random.default_rng(0)
    for _ in range(5):                       # several random placements of the same error
        p, s, losses, capital, text = produce_with_error(family, fn, rng, port, scen)
        assert run_all_checks(p, s, ledger, losses, capital, text), f"{fn.__name__} was missed"
