# Stress-Test Output Checker

[![tests](https://github.com/hannielkouame/stress-test-output-checker/actions/workflows/tests.yml/badge.svg)](https://github.com/hannielkouame/stress-test-output-checker/actions/workflows/tests.yml)

An automated, layered checker for credit stress-test outputs (expected losses, CET1 ratios, and the written commentary), with a test that **proves it works** by planting known errors and measuring how many it catches.

**The problem:** a tool auto-calculates losses and capital ratios, and analysts check the outputs by hand. That's slow, and people miss subtle errors.

**The approach:** use deterministic checks for the numbers, and use an LLM only to explain the exceptions.

| Layer | What it does | Catches |
|---|---|---|
| **L1 Independent recalculation** | A second, separately written implementation recomputes every EL, RWA and CET1 figure from the raw inputs | Calculation bugs, stale cells, broken roll-forwards |
| **L2 Rules & reconciliation** | Ranges, nulls, duplicates, completeness, EAD reconciled to ledger totals, scenario-severity ordering, and every number in the commentary matched to the tables | Bad input data, tables that disagree, wrong numbers in text |
| **L3 Anomaly detection** | A region's loss rate vs. its segment peers; big quarter-on-quarter jumps in CET1 or macro variables | Errors that are internally consistent but implausible |
| **L4 LLM reviewer** (Claude API) | Groups the flagged items by root cause, says whether each looks like data, calculation or reporting, and suggests a next step. Returns JSON, and a guard rejects any number not found in the data it was given | Turns a pile of flags into a short review list |

## Results (`python evaluate.py`)

15 error types × 50 trials = **750 corrupted runs**, each on a randomly varied portfolio.

| | Detection |
|---|---|
| Layer 1 alone | 60% |
| Layers 1 + 2 | 98% |
| **All layers** | **100%** |
| False alarms on 50 clean runs | 1 (an L3 peer-outlier flag) |

What the results show:
- **No single layer is enough.** Recalculation can't see bad *inputs*, because it faithfully reproduces the wrong answer. Rules can't see a bug that keeps every table consistent.
- **A PD typed as a percent** (0.009 → 0.9) passed the [0,1] range check 34% of the time. The peer-anomaly check caught all of them.
- **An extra zero on an exposure** was caught only by reconciling to ledger totals.
- **"Forgot to convert annual PD to quarterly"** made every table consistent with the bug. Only independent recalculation caught it.
- **A wrong figure in the commentary** was caught only by checking the text against the tables.

![Detection by layer](results/detection_by_layer.png)

## Layer 2 in SQL (`sql/checks.sql`)

In a bank, stress-test results live in a database, so the rules and reconciliations are also written
as **15 SQL queries** that run on a SQLite copy of the five tables (portfolio, scenarios, ledger,
losses, capital). Each query returns the rows that break a rule, so an empty result means the check passes:
exposure tied to the ledger with a `LEFT JOIN`, missing scenario × quarter × portfolio rows found with a
`CROSS JOIN`, loss and RWA totals reconciled to the capital table, scenario severity checked with `CASE` pivots.

This is a second, independent implementation of Layer 2, and `python evaluate_sql.py` compares the two on the
same planted errors (50 trials each):

| | pandas rules | SQL rules |
|---|---|---|
| Error types caught (out of 15) | 9 | **10** |
| Agreement | caught the same errors in 14 of 15 types | |
| False alarms on 50 clean runs | 0 | 0 |

The extra catch is a **stale CET1 denominator**: the SQL version also recomputes `cet1 / rwa` on every row of
the capital table, a rule the pandas version only covered indirectly through the commentary check.

## Run it

```bash
pip install -r requirements.txt
python run.py         # demo: clean run, then 2 planted errors and what gets flagged
python evaluate.py    # full planted-error test, writes results/
python evaluate_sql.py  # SQL vs pandas rules
pytest tests          # 35 automated tests
export ANTHROPIC_API_KEY=...   # optional: enables the LLM layer in run.py
```

## The model being checked (`engine.py`)

A synthetic portfolio of 5 segments × 4 regions ($350B EAD) is projected over 9 quarters under Baseline, Adverse and Severe scenarios.
- Stressed PD = base PD × exp(β × Δunemployment)
- Stressed LGD rises with house-price declines for secured books
- Quarterly EL = EAD × PD/4 × LGD
- CET1 rolls forward with after-tax PPNR minus losses
- RWA rises as PDs rise

Severe: about $9.0B cumulative losses, and CET1 falls from 13.0% to 9.8% (−323 bps).

## Limitations

- All data is synthetic and the loss model is deliberately simple. The point is the *checking*, not the model.
- L3 thresholds are fixed, so there's a trade-off between false alarms and misses that would need tuning on real history.
- The LLM layer explains exceptions. It does not decide whether a number is right, and a human signs off.
- Built with an AI coding assistant. Every component was reviewed and tested against planted errors.
