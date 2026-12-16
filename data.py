"""Synthetic inputs: a small credit portfolio, macro scenarios, and ledger control totals.

All numbers are illustrative (in $ millions), not real bank data.
"""
import numpy as np
import pandas as pd

QUARTERS = list(range(1, 10))  # 9-quarter projection horizon, like most bank stress tests

# Segment-level risk parameters
#   pd          : baseline annual probability of default
#   lgd         : baseline loss given default
#   risk_weight : capital risk weight
#   unemp_beta  : how strongly PD reacts to +1pt unemployment (log scale)
#   hpi_lgd     : how strongly LGD reacts to house-price declines (secured books)
SEGMENTS = {
    "Residential mortgages":  dict(ead=180_000, pd=0.004, lgd=0.15, risk_weight=0.20, unemp_beta=0.28, hpi_lgd=1.20),
    "Credit cards":           dict(ead=25_000,  pd=0.030, lgd=0.85, risk_weight=0.75, unemp_beta=0.30, hpi_lgd=0.00),
    "Auto loans":             dict(ead=20_000,  pd=0.015, lgd=0.45, risk_weight=0.75, unemp_beta=0.22, hpi_lgd=0.00),
    "Commercial real estate": dict(ead=45_000,  pd=0.012, lgd=0.35, risk_weight=1.00, unemp_beta=0.18, hpi_lgd=0.90),
    "Corporate loans":        dict(ead=80_000,  pd=0.010, lgd=0.40, risk_weight=1.00, unemp_beta=0.15, hpi_lgd=0.00),
}

# Regional mix of exposure and relative riskiness
REGIONS = {
    "Ontario":  dict(share=0.40, pd_mult=1.00),
    "Quebec":   dict(share=0.20, pd_mult=0.90),
    "BC":       dict(share=0.20, pd_mult=0.95),
    "Prairies": dict(share=0.20, pd_mult=1.15),
}


def make_portfolio() -> pd.DataFrame:
    """One row per sub-portfolio (segment x region)."""
    rows = []
    for seg, p in SEGMENTS.items():
        for reg, r in REGIONS.items():
            rows.append(dict(
                portfolio_id=f"{seg[:4].upper()}-{reg[:3].upper()}",
                segment=seg,
                region=reg,
                ead=round(p["ead"] * r["share"], 2),
                pd=round(p["pd"] * r["pd_mult"], 5),
                lgd=p["lgd"],
                risk_weight=p["risk_weight"],
                unemp_beta=p["unemp_beta"],
                hpi_lgd=p["hpi_lgd"],
            ))
    return pd.DataFrame(rows)


def make_scenarios() -> pd.DataFrame:
    """Quarterly macro paths: unemployment rate (%) and cumulative house-price change (fraction)."""
    q = np.array(QUARTERS)
    shape = np.sin(np.pi * np.clip(q / 10, 0, 1))  # rises, peaks mid-horizon, starts to recover
    paths = {
        "Baseline": dict(unemp=6.5 + 0.2 * shape, hpi=0.005 * q),
        "Adverse":  dict(unemp=6.5 + 3.0 * shape, hpi=-0.15 * shape),
        "Severe":   dict(unemp=6.5 + 5.5 * shape, hpi=-0.30 * shape),
    }
    rows = []
    for name, p in paths.items():
        for i, quarter in enumerate(QUARTERS):
            rows.append(dict(scenario=name, quarter=quarter,
                             unemployment=round(float(p["unemp"][i]), 3),
                             hpi_change=round(float(p["hpi"][i]), 4)))
    return pd.DataFrame(rows)


def make_ledger_totals(portfolio: pd.DataFrame) -> pd.DataFrame:
    """Control totals from the 'general ledger', the independent source we reconcile EAD to."""
    return portfolio.groupby("segment", as_index=False)["ead"].sum().rename(columns={"ead": "ledger_ead"})


# Capital assumptions
CAPITAL = dict(
    start_cet1_ratio=0.130,   # 13.0% starting CET1 ratio
    ppnr_rate_q=0.0020,       # quarterly pre-provision net revenue, as a share of total EAD
    tax_rate=0.25,
    baseline_unemployment=6.5,
)
