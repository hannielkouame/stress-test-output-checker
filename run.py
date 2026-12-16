"""Demo: run the stress test, plant two realistic errors, and show what the checker reports.

    python run.py            # layers 1-3, plus layer 4 if ANTHROPIC_API_KEY is set
"""
import os
from collections import Counter

from checks import run_all_checks
from data import make_ledger_totals, make_portfolio, make_scenarios
from engine import run_engine


def main():
    portfolio, scenarios = make_portfolio(), make_scenarios()
    ledger = make_ledger_totals(portfolio)

    losses, capital, text = run_engine(portfolio, scenarios)
    clean = run_all_checks(portfolio, scenarios, ledger, losses, capital, text)
    print("=== Clean run ===")
    print(text)
    print(f"Findings: {len(clean)}\n")

    # Plant two errors an analyst could easily miss by eye
    bad_port = portfolio.copy()
    i = bad_port.index[bad_port["portfolio_id"] == "CORP-QUE"][0]
    bad_port.loc[i, "pd"] *= 100                         # PD 0.009 typed as 0.9: still inside [0, 1]
    losses, capital, text = run_engine(bad_port, scenarios)
    # a commentary sentence edited by hand with a stale CET1 figure
    sev = [l for l in text.splitlines() if "Severe" in l][0]
    old = sev.split("troughs at ")[1].split("%")[0]
    text = text.replace(sev, sev.replace(f"troughs at {old}%", f"troughs at {float(old) + 0.6:.1f}%"))

    findings = run_all_checks(bad_port, scenarios, ledger, losses, capital, text)
    print("=== Run with 2 planted errors (PD unit typo on CORP-QUE, stale number in Severe commentary) ===")
    print(text)
    print(f"\nFindings: {len(findings)}  by layer: {dict(Counter(f.layer for f in findings))}")
    for n, f in enumerate(findings[:12]):
        print(f"  [{n}] {f.layer} {f.check}: {f.detail}")
    if len(findings) > 12:
        print(f"  ... {len(findings) - 12} more")

    # Layer 2 again, written in SQL (sql/checks.sql), on an error rules CAN see: an exposure with an extra zero
    from sql_checks import run_sql_checks
    fat = portfolio.copy()
    fat.loc[fat.index[fat["portfolio_id"] == "COMM-ONT"][0], "ead"] *= 10
    f_losses, f_capital, _ = run_engine(fat, scenarios)
    sql = run_sql_checks(fat, scenarios, ledger, f_losses, f_capital)
    print(f"\n=== SQL rules on a third run (COMM-ONT exposure typed with an extra zero) ===")
    print(f"Failing queries: {len(sql)}")
    for f in sql:
        print(f"  {f.check}: {f.detail}")

    if os.environ.get("ANTHROPIC_API_KEY"):
        from llm_review import review
        print("\n=== Layer 4: LLM review of the exceptions ===")
        for item in review(findings, bad_port, scenarios, capital, text):
            print(f"- {item.get('likely_cause')}  [{item.get('type')}]  -> {item.get('next_step')}  ({item['status']})")
    else:
        print("\n(Layer 4 skipped: set ANTHROPIC_API_KEY to have Claude explain the flagged items.)")


if __name__ == "__main__":
    main()
