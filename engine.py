"""The stress-test calculation engine: the 'tool that auto-calculates the numbers'.

For every scenario, quarter and sub-portfolio:
    stressed PD  = base PD x exp(beta x (unemployment - 6.5))       (capped at 99%)
    stressed LGD = base LGD x (1 + sensitivity x house-price decline) (capped at 100%)
    quarterly EL = EAD x (stressed PD / 4) x stressed LGD

Then capital, quarter by quarter:
    CET1_t  = CET1_{t-1} + (PPNR - credit losses) x (1 - tax)
    RWA_t   = sum of EAD x risk weight x (stressed PD / base PD)^0.2   (riskier book -> more RWA)
    CET1 ratio = CET1_t / RWA_t
"""
import numpy as np
import pandas as pd

from data import CAPITAL


def project_losses(portfolio: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    df = scenarios.merge(portfolio, how="cross")
    u0 = CAPITAL["baseline_unemployment"]
    df["stressed_pd"] = np.minimum(df["pd"] * np.exp(df["unemp_beta"] * (df["unemployment"] - u0)), 0.99)
    decline = np.maximum(-df["hpi_change"], 0.0)
    df["stressed_lgd"] = np.minimum(df["lgd"] * (1 + df["hpi_lgd"] * decline), 1.0)
    df["el"] = df["ead"] * df["stressed_pd"] / 4 * df["stressed_lgd"]
    df["rwa"] = df["ead"] * df["risk_weight"] * (df["stressed_pd"] / df["pd"]) ** 0.2
    cols = ["scenario", "quarter", "portfolio_id", "segment", "region",
            "ead", "stressed_pd", "stressed_lgd", "el", "rwa"]
    return df[cols].sort_values(["scenario", "quarter", "portfolio_id"]).reset_index(drop=True)


def project_capital(losses: pd.DataFrame, portfolio: pd.DataFrame) -> pd.DataFrame:
    start_rwa = float((portfolio["ead"] * portfolio["risk_weight"]).sum())
    total_ead = float(portfolio["ead"].sum())
    ppnr = CAPITAL["ppnr_rate_q"] * total_ead
    tax = CAPITAL["tax_rate"]

    agg = losses.groupby(["scenario", "quarter"], as_index=False)[["el", "rwa"]].sum()
    rows = []
    for scen, g in agg.groupby("scenario", sort=False):
        cet1 = CAPITAL["start_cet1_ratio"] * start_rwa
        for _, r in g.sort_values("quarter").iterrows():
            cet1 = cet1 + (ppnr - r["el"]) * (1 - tax)
            rows.append(dict(scenario=scen, quarter=int(r["quarter"]), total_el=r["el"],
                             ppnr=ppnr, cet1=cet1, rwa=r["rwa"], cet1_ratio=cet1 / r["rwa"]))
    return pd.DataFrame(rows)


def write_commentary(capital: pd.DataFrame) -> str:
    """Deterministic draft commentary (the kind of text an LLM would be asked to polish)."""
    start = capital.attrs.get("start_ratio", CAPITAL["start_cet1_ratio"])
    lines = []
    for scen in ["Baseline", "Adverse", "Severe"]:
        g = capital[capital["scenario"] == scen]
        cum = g["total_el"].sum()
        trough = g.loc[g["cet1_ratio"].idxmin()]
        change_bps = (trough["cet1_ratio"] - start) * 10_000
        lines.append(
            f"Under the {scen} scenario, cumulative credit losses reach ${cum:,.0f}M over 9 quarters, "
            f"and the CET1 ratio troughs at {trough['cet1_ratio']*100:.1f}% in Q{int(trough['quarter'])}, "
            f"a change of {change_bps:+,.0f} bps from the {start*100:.1f}% starting point."
        )
    return "\n".join(lines)


def run_engine(portfolio, scenarios):
    losses = project_losses(portfolio, scenarios)
    capital = project_capital(losses, portfolio)
    commentary = write_commentary(capital)
    return losses, capital, commentary
