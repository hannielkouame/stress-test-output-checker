"""Compare the SQL implementation of Layer 2 with the pandas one on the same planted errors.

    python evaluate_sql.py     # writes results/sql_vs_pandas.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from checks import layer2_rules
from engine import run_engine
from evaluate import varied_inputs
from inject import ALL_ERRORS, produce_with_error
from sql_checks import run_sql_checks

TRIALS = 50
OUT = Path(__file__).resolve().parent / "results"


def main():
    rng = np.random.default_rng(7)
    rows = []
    clean_alarms = 0
    for _ in range(TRIALS):
        port, scen, ledger = varied_inputs(rng)
        losses, capital, _ = run_engine(port, scen)
        clean_alarms += bool(run_sql_checks(port, scen, ledger, losses, capital))
    for family, fn in ALL_ERRORS:
        hit_pd = hit_sql = 0
        for _ in range(TRIALS):
            port, scen, ledger = varied_inputs(rng)
            p, s, losses, capital, text = produce_with_error(family, fn, rng, port, scen)
            pandas_l2 = [f for f in layer2_rules(p, s, ledger, losses, capital, text) if f.check != "commentary_numbers"]
            hit_pd += bool(pandas_l2)
            hit_sql += bool(run_sql_checks(p, s, ledger, losses, capital))
        rows.append(dict(family=family, error=fn.__name__,
                         pandas_L2=100 * hit_pd / TRIALS, SQL_L2=100 * hit_sql / TRIALS))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "sql_vs_pandas.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nFalse alarms on {TRIALS} clean runs (SQL): {clean_alarms}")


if __name__ == "__main__":
    main()
