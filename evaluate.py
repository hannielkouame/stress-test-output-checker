"""Measure the checker: plant each error type many times and record which layers catch it.

Also runs clean (but randomly varied) portfolios to measure false alarms.
Usage:  python evaluate.py
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from checks import run_all_checks
from data import make_ledger_totals, make_portfolio, make_scenarios
from engine import run_engine
from inject import ALL_ERRORS, produce_with_error

TRIALS = 50
OUT = Path(__file__).parent / "results"


def varied_inputs(rng):
    """A different but valid portfolio each trial, so results don't depend on one lucky dataset."""
    port = make_portfolio()
    port["ead"] = (port["ead"] * rng.uniform(0.8, 1.2, len(port))).round(2)
    port["pd"] = (port["pd"] * rng.uniform(0.85, 1.15, len(port))).round(5)
    return port, make_scenarios(), make_ledger_totals(port)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []

    # 1. Clean runs: how often does the checker raise a false alarm?
    false_alarms = defaultdict(int)
    for _ in range(TRIALS):
        port, scen, ledger = varied_inputs(rng)
        losses, capital, text = run_engine(port, scen)
        for layer in {f.layer for f in run_all_checks(port, scen, ledger, losses, capital, text)}:
            false_alarms[layer] += 1

    # 2. Planted errors
    for family, fn in ALL_ERRORS:
        for _ in range(TRIALS):
            port, scen, ledger = varied_inputs(rng)
            p2, s2, losses, capital, text = produce_with_error(family, fn, rng, port, scen)
            layers = {f.layer for f in run_all_checks(p2, s2, ledger, losses, capital, text)}
            rows.append(dict(family=family, error=fn.__name__,
                             L1="L1" in layers, L2="L2" in layers, L3="L3" in layers, caught=bool(layers)))

    df = pd.DataFrame(rows)
    summary = df.groupby(["family", "error"], sort=False)[["caught", "L1", "L2", "L3"]].mean().mul(100).round(0)
    df.to_csv(OUT / "trials.csv", index=False)
    summary.to_csv(OUT / "detection_rates.csv")

    by_layer_only = {
        "Layer 1 alone": df["L1"].mean(),
        "Layers 1+2": (df["L1"] | df["L2"]).mean(),
        "All layers": df["caught"].mean(),
    }
    print(f"\nPlanted-error test: {len(ALL_ERRORS)} error types x {TRIALS} trials = {len(df)} corrupted runs\n")
    print(summary.astype(int).to_string())
    print("\nOverall detection:", {k: f"{v:.0%}" for k, v in by_layer_only.items()})
    print(f"False alarms on {TRIALS} clean runs:", dict(false_alarms) or "none")

    _chart(summary)
    return df, summary, false_alarms


def _chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary[["L1", "L2", "L3"]]
    labels = [f"{e.replace('_', ' ')}  ({f})" for f, e in data.index]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.imshow(data.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(3), ["L1 recompute", "L2 rules &\nreconciliation", "L3 anomaly"])
    ax.set_yticks(range(len(labels)), labels)
    for i in range(data.shape[0]):
        for j in range(3):
            v = int(data.values[i, j])
            ax.text(j, i, f"{v}%", ha="center", va="center", color="white" if v > 55 else "#333", fontsize=9)
    ax.set_title("Share of planted errors caught, by layer", fontsize=12, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "detection_by_layer.png", dpi=160)


if __name__ == "__main__":
    main()
