"""Plant known errors, so we can prove the checker actually catches them.

Three families, mirroring what goes wrong in real reporting pipelines:
  - input  : bad data goes in, the engine runs correctly on it   (outputs look internally consistent)
  - engine : a calculation bug, all downstream tables consistent with the bug
  - handoff: tables or text disagree with each other (copy/paste, stale file, wrong cell)
"""
import re

import numpy as np

from engine import project_capital, run_engine, write_commentary


def _pick(rng, df):
    return df.index[rng.integers(len(df))]


# ---- input errors: corrupt the inputs, then run the (correct) engine
def pd_as_percent(rng, port, scen):
    i = _pick(rng, port); port.loc[i, "pd"] *= 100                     # 0.012 entered as 1.2
def missing_value(rng, port, scen):
    i = _pick(rng, port); port.loc[i, "lgd"] = np.nan
def duplicate_row(rng, port, scen):
    i = _pick(rng, port); port.loc[len(port)] = port.loc[i]             # double counting
def ead_fat_finger(rng, port, scen):
    i = _pick(rng, port); port.loc[i, "ead"] *= 10                     # extra zero, still a valid number
def dropped_input_row(rng, port, scen):
    port.drop(index=_pick(rng, port), inplace=True)
def macro_typo(rng, port, scen):
    i = _pick(rng, scen); scen.loc[i, "unemployment"] *= 10             # 6.8% entered as 68%
def scenario_mixup(rng, port, scen):
    sev, adv = scen["scenario"] == "Severe", scen["scenario"] == "Adverse"
    scen.loc[sev, ["unemployment", "hpi_change"]] = scen.loc[adv, ["unemployment", "hpi_change"]].values


# ---- engine bugs: corrupt the loss table, then recompute capital + commentary from it
def forgot_quarterly(rng, losses):
    seg = rng.choice(losses["segment"].unique())
    losses.loc[losses["segment"] == seg, "el"] *= 4                     # annual PD used as quarterly
def small_calc_error(rng, losses):
    i = _pick(rng, losses); losses.loc[i, "el"] *= 1.03                 # 3% off on one cell
def stale_quarter(rng, losses):
    rows = losses[losses["quarter"] > 1]
    i = _pick(rng, rows); r = losses.loc[i]
    prev = losses[(losses["scenario"] == r["scenario"]) & (losses["portfolio_id"] == r["portfolio_id"])
                  & (losses["quarter"] == r["quarter"] - 1)].index[0]
    losses.loc[i, "el"] = losses.loc[prev, "el"]                        # last quarter's value carried over
def sign_flip(rng, losses):
    i = _pick(rng, losses); losses.loc[i, "el"] *= -1


# ---- handoff errors: one table or the text no longer matches the rest
def total_mismatch(rng, losses, capital, text):
    i = _pick(rng, capital); capital.loc[i, "total_el"] *= 1.05
    return text
def wrong_denominator(rng, losses, capital, text):
    s = rng.choice(capital["scenario"].unique()); m = capital["scenario"] == s
    capital.loc[m, "cet1_ratio"] = capital.loc[m, "cet1"] / capital.loc[m, "rwa"].iloc[0]  # stale RWA
    return text
def dropped_output_row(rng, losses, capital, text):
    losses.drop(index=_pick(rng, losses), inplace=True)
    return text
def commentary_wrong_number(rng, losses, capital, text):
    nums = list(re.finditer(r"\d+\.\d", text))                          # e.g. a CET1 ratio like 9.8
    m = nums[rng.integers(len(nums))]
    new = f"{float(m.group()) + rng.choice([-1, 1]) * 0.5:.1f}"
    return text[:m.start()] + new + text[m.end():]


INPUT_ERRORS = [pd_as_percent, missing_value, duplicate_row, ead_fat_finger, dropped_input_row, macro_typo, scenario_mixup]
ENGINE_ERRORS = [forgot_quarterly, small_calc_error, stale_quarter, sign_flip]
HANDOFF_ERRORS = [total_mismatch, wrong_denominator, dropped_output_row, commentary_wrong_number]
ALL_ERRORS = [("input", f) for f in INPUT_ERRORS] + [("engine", f) for f in ENGINE_ERRORS] + [("handoff", f) for f in HANDOFF_ERRORS]


def produce_with_error(family, fn, rng, portfolio, scenarios):
    """Return (portfolio, scenarios, losses, capital, commentary) with one planted error.

    The checker always receives the ORIGINAL ledger, the independent source of truth.
    For input errors it receives the corrupted inputs, because that is what the engine was fed.
    """
    port, scen = portfolio.copy(), scenarios.copy()
    if family == "input":
        fn(rng, port, scen)
        port = port.reset_index(drop=True)
        losses, capital, text = run_engine(port, scen)
    elif family == "engine":
        losses, _, _ = run_engine(port, scen)
        fn(rng, losses)
        capital = project_capital(losses, port)
        text = write_commentary(capital)
    else:
        losses, capital, text = run_engine(port, scen)
        text = fn(rng, losses, capital, text)
    return port, scen, losses, capital, text
