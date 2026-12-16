"""The automated output checker, in layers.

Layer 1 - Independent recalculation: a second, separately written implementation recomputes
          every number from the raw inputs and compares (catches calculation bugs).
Layer 2 - Rules and reconciliation: ranges, nulls, duplicates, completeness, EAD reconciled
          to ledger totals, scenario-severity ordering, and every number in the written
          commentary checked against the tables (catches bad data and wrong text).
Layer 3 - Anomaly detection: results that are internally consistent but look implausible,
          e.g. a region's loss rate far from its peers, or a big jump in a series.
Layer 4 - LLM reviewer (llm_review.py): explains the flagged items only. It never produces numbers.
"""
import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import CAPITAL

REL_TOL = 1e-6  # Layer 1 tolerance: outputs must match to 6 significant digits


@dataclass
class Finding:
    layer: str
    check: str
    detail: str


# ---------------------------------------------------------------- Layer 1
def layer1_recompute(portfolio, scenarios, losses, capital):
    """Re-derive every output with plain Python loops (deliberately not reusing engine code)."""
    out = []
    port = {r["portfolio_id"]: r for r in portfolio.to_dict("records")}
    macro = {(r["scenario"], r["quarter"]): r for r in scenarios.to_dict("records")}
    u0 = CAPITAL["baseline_unemployment"]

    expected = {}
    for (scen, q), m in macro.items():
        for pid, p in port.items():
            spd = min(p["pd"] * math.exp(p["unemp_beta"] * (m["unemployment"] - u0)), 0.99)
            slgd = min(p["lgd"] * (1 + p["hpi_lgd"] * max(-m["hpi_change"], 0.0)), 1.0)
            el = p["ead"] * spd / 4 * slgd
            rwa = p["ead"] * p["risk_weight"] * (spd / p["pd"]) ** 0.2
            expected[(scen, q, pid)] = (el, rwa)

    got = {(r["scenario"], r["quarter"], r["portfolio_id"]): r for r in losses.to_dict("records")}
    missing = set(expected) - set(got)
    extra = set(got) - set(expected)
    if missing:
        out.append(Finding("L1", "row_completeness", f"{len(missing)} expected rows missing, e.g. {sorted(missing)[0]}"))
    if extra:
        out.append(Finding("L1", "row_completeness", f"{len(extra)} unexpected rows, e.g. {sorted(extra)[0]}"))

    for key in set(expected) & set(got):
        el, rwa = expected[key]
        if not _close(got[key]["el"], el):
            out.append(Finding("L1", "el_recompute", f"{key}: reported EL {got[key]['el']:.4f} vs recomputed {el:.4f}"))
        if not _close(got[key]["rwa"], rwa):
            out.append(Finding("L1", "rwa_recompute", f"{key}: reported RWA {got[key]['rwa']:.2f} vs recomputed {rwa:.2f}"))

    # Capital roll-forward, recomputed from the recomputed row-level numbers
    start_rwa = sum(p["ead"] * p["risk_weight"] for p in port.values())
    ppnr = CAPITAL["ppnr_rate_q"] * sum(p["ead"] for p in port.values())
    cap = {(r["scenario"], r["quarter"]): r for r in capital.to_dict("records")}
    for scen in scenarios["scenario"].unique():
        cet1 = CAPITAL["start_cet1_ratio"] * start_rwa
        for q in sorted(scenarios.loc[scenarios["scenario"] == scen, "quarter"]):
            tot_el = sum(v[0] for k, v in expected.items() if k[0] == scen and k[1] == q)
            tot_rwa = sum(v[1] for k, v in expected.items() if k[0] == scen and k[1] == q)
            cet1 = cet1 + (ppnr - tot_el) * (1 - CAPITAL["tax_rate"])
            r = cap.get((scen, q))
            if r is None:
                out.append(Finding("L1", "capital_completeness", f"{scen} Q{q} missing from capital table"))
                continue
            for name, exp in [("total_el", tot_el), ("cet1", cet1), ("rwa", tot_rwa), ("cet1_ratio", cet1 / tot_rwa)]:
                if not _close(r[name], exp):
                    out.append(Finding("L1", f"capital_{name}", f"{scen} Q{q}: reported {r[name]:.6g} vs recomputed {exp:.6g}"))
    return out


def _close(a, b):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return (a is None or math.isnan(a)) and (b is None or math.isnan(b))  # both missing -> Layer 2's job
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-9)


# ---------------------------------------------------------------- Layer 2
def layer2_rules(portfolio, scenarios, ledger, losses, capital, commentary):
    out = []
    f = lambda check, detail: out.append(Finding("L2", check, detail))

    # Inputs
    if portfolio.isna().any().any():
        f("input_nulls", f"portfolio has missing values in {list(portfolio.columns[portfolio.isna().any()])}")
    dup = portfolio["portfolio_id"][portfolio["portfolio_id"].duplicated()]
    if len(dup):
        f("input_duplicates", f"duplicate portfolio_id {list(dup)}")
    for col, lo, hi in [("pd", 0, 1), ("lgd", 0, 1), ("risk_weight", 0, 2.5)]:
        bad = portfolio[(portfolio[col] < lo) | (portfolio[col] > hi)]
        if len(bad):
            f(f"input_range_{col}", f"{col} outside [{lo},{hi}] for {list(bad['portfolio_id'])}")
    bad = portfolio[portfolio["ead"] <= 0]
    if len(bad):
        f("input_range_ead", f"non-positive EAD for {list(bad['portfolio_id'])}")

    rec = portfolio.groupby("segment", as_index=False)["ead"].sum().merge(ledger, on="segment", how="outer")
    off = rec[~np.isclose(rec["ead"], rec["ledger_ead"], rtol=1e-4)]
    for _, r in off.iterrows():
        f("ead_reconciliation", f"{r['segment']}: portfolio EAD {r['ead']:,.1f} vs ledger {r['ledger_ead']:,.1f}")

    bad = scenarios[(scenarios["unemployment"] < 2) | (scenarios["unemployment"] > 20)]
    for _, r in bad.iterrows():
        f("macro_range", f"{r['scenario']} Q{r['quarter']}: unemployment {r['unemployment']}% implausible")
    bad = scenarios[(scenarios["hpi_change"] < -0.6) | (scenarios["hpi_change"] > 0.3)]
    for _, r in bad.iterrows():
        f("macro_range", f"{r['scenario']} Q{r['quarter']}: house-price change {r['hpi_change']:.2%} implausible")
    peak = scenarios.groupby("scenario")["unemployment"].max()
    if not (peak.get("Baseline", 0) < peak.get("Adverse", 0) < peak.get("Severe", 0)):
        f("scenario_ordering", f"peak unemployment not Baseline < Adverse < Severe: {peak.round(2).to_dict()}")

    # Outputs
    if losses[["el", "stressed_pd", "stressed_lgd"]].isna().any().any():
        f("output_nulls", f"{int(losses['el'].isna().sum())} loss rows with missing EL")
    keys = ["scenario", "quarter", "portfolio_id"]
    if losses.duplicated(keys).any():
        f("output_duplicates", f"{int(losses.duplicated(keys).sum())} duplicated output rows")
    exp_rows = len(scenarios) * ledger.shape[0] * 4  # scenarios x quarters x segments x regions
    if len(losses) != exp_rows:
        f("output_completeness", f"{len(losses)} loss rows vs {exp_rows} expected")
    if (losses["el"] < 0).any():
        f("output_sign", f"{int((losses['el'] < 0).sum())} negative EL values")
    if ((losses["stressed_pd"] < 0) | (losses["stressed_pd"] > 1)).any():
        f("output_range_pd", "stressed PD outside [0,1]")
    sums = losses.groupby(["scenario", "quarter"])["el"].sum()
    cap = capital.set_index(["scenario", "quarter"])["total_el"]
    diff = (sums - cap).abs() / cap.abs()
    for k in diff[diff > 1e-6].index:
        f("sum_reconciliation", f"{k}: row-level EL sums to {sums[k]:,.1f} but capital table shows {cap[k]:,.1f}")
    bad = capital[(capital["cet1_ratio"] < 0) | (capital["cet1_ratio"] > 0.30)]
    for _, r in bad.iterrows():
        f("output_range_cet1", f"{r['scenario']} Q{r['quarter']}: CET1 ratio {r['cet1_ratio']:.2%} implausible")
    cum = capital.groupby("scenario")["total_el"].sum()
    if not (cum.get("Baseline", 0) < cum.get("Adverse", 0) * 0.99 and cum.get("Adverse", 0) < cum.get("Severe", 0) * 0.99):
        f("loss_ordering", f"cumulative losses not Baseline < Adverse < Severe: {cum.round(0).to_dict()}")

    out += check_commentary(capital, commentary)
    return out


def check_commentary(capital, commentary):
    """Every number in the written commentary must match a number recomputed from the capital table."""
    out = []
    start = CAPITAL["start_cet1_ratio"]
    for line in [l for l in commentary.splitlines() if l.strip()]:
        scen = next((s for s in ["Baseline", "Adverse", "Severe"] if s in line), None)
        if scen is None:
            out.append(Finding("L2", "commentary_numbers", f"sentence names no scenario: '{line[:60]}...'"))
            continue
        g = capital[capital["scenario"] == scen]
        trough = g.loc[g["cet1_ratio"].idxmin()]
        allowed = {
            f"{g['total_el'].sum():,.0f}", "9",
            f"{trough['cet1_ratio']*100:.1f}", str(int(trough["quarter"])),
            f"{(trough['cet1_ratio'] - start)*10_000:+,.0f}", f"{start*100:.1f}",
        }
        for tok in re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", line.replace("CET1", "CET")):
            if tok not in allowed:
                out.append(Finding("L2", "commentary_numbers", f"{scen}: '{tok}' in text does not match the tables"))
    return out


# ---------------------------------------------------------------- Layer 3
PEER_BAND = (0.67, 1.5)   # a region's loss rate vs its segment's median across regions
CET1_JUMP_BPS = 150       # max believable quarter-on-quarter CET1 ratio move
UNEMP_JUMP = 2.5          # max believable quarter-on-quarter unemployment move (pts)


def layer3_anomalies(scenarios, losses, capital):
    out = []
    df = losses.dropna(subset=["el"]).copy()
    df["loss_rate"] = df["el"] / df["ead"]
    df["peer_median"] = df.groupby(["scenario", "quarter", "segment"])["loss_rate"].transform("median")
    df["peer_ratio"] = df["loss_rate"] / df["peer_median"]
    bad = df[(df["peer_ratio"] < PEER_BAND[0]) | (df["peer_ratio"] > PEER_BAND[1])]
    for _, r in bad.iterrows():
        out.append(Finding("L3", "peer_outlier",
                           f"{r['scenario']} Q{r['quarter']} {r['portfolio_id']}: loss rate {r['peer_ratio']:.2f}x its segment peers"))

    cap = capital.sort_values(["scenario", "quarter"]).copy()
    prev = cap.groupby("scenario")["cet1_ratio"].shift(1).fillna(CAPITAL["start_cet1_ratio"])
    cap["move_bps"] = (cap["cet1_ratio"] - prev) * 10_000
    for _, r in cap[cap["move_bps"].abs() > CET1_JUMP_BPS].iterrows():
        out.append(Finding("L3", "cet1_jump", f"{r['scenario']} Q{r['quarter']}: CET1 ratio moved {r['move_bps']:+.0f} bps in one quarter"))

    sc = scenarios.sort_values(["scenario", "quarter"]).copy()
    prev = sc.groupby("scenario")["unemployment"].shift(1).fillna(CAPITAL["baseline_unemployment"])
    sc["move"] = sc["unemployment"] - prev
    for _, r in sc[sc["move"].abs() > UNEMP_JUMP].iterrows():
        out.append(Finding("L3", "macro_jump", f"{r['scenario']} Q{r['quarter']}: unemployment moved {r['move']:+.1f} pts in one quarter"))
    return out


def run_all_checks(portfolio, scenarios, ledger, losses, capital, commentary):
    return (layer1_recompute(portfolio, scenarios, losses, capital)
            + layer2_rules(portfolio, scenarios, ledger, losses, capital, commentary)
            + layer3_anomalies(scenarios, losses, capital))
