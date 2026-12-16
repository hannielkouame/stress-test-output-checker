-- Layer 2 rules and reconciliations, written in SQL.
--
-- Each query returns the rows that BREAK a rule, so an empty result means the check passes.
-- Tables (loaded by sql_checks.py): portfolio, scenarios, ledger, losses, capital.
-- In a bank these would run directly against the stress-test results database.

-- name: input_nulls
SELECT portfolio_id
FROM portfolio
WHERE ead IS NULL OR pd IS NULL OR lgd IS NULL OR risk_weight IS NULL;

-- name: input_duplicates
SELECT portfolio_id, COUNT(*) AS n
FROM portfolio
GROUP BY portfolio_id
HAVING COUNT(*) > 1;

-- name: input_ranges
SELECT portfolio_id, ead, pd, lgd, risk_weight
FROM portfolio
WHERE pd NOT BETWEEN 0 AND 1
   OR lgd NOT BETWEEN 0 AND 1
   OR risk_weight NOT BETWEEN 0 AND 2.5
   OR ead <= 0;

-- name: ead_reconciliation
-- Exposure by segment must tie to the general ledger (catches fat-finger and dropped rows).
WITH p AS (
    SELECT segment, SUM(ead) AS ead FROM portfolio GROUP BY segment
)
SELECT l.segment, p.ead AS portfolio_ead, l.ledger_ead
FROM ledger l
LEFT JOIN p ON p.segment = l.segment
WHERE p.ead IS NULL OR ABS(p.ead - l.ledger_ead) > 1e-4 * l.ledger_ead
UNION ALL
SELECT p.segment, p.ead, NULL
FROM p
WHERE p.segment NOT IN (SELECT segment FROM ledger);

-- name: macro_range
SELECT scenario, quarter, unemployment, hpi_change
FROM scenarios
WHERE unemployment NOT BETWEEN 2 AND 20
   OR hpi_change NOT BETWEEN -0.6 AND 0.3;

-- name: scenario_ordering
-- Peak unemployment must rise from Baseline to Adverse to Severe.
WITH peak AS (
    SELECT MAX(CASE WHEN scenario = 'Baseline' THEN unemployment END) AS base,
           MAX(CASE WHEN scenario = 'Adverse'  THEN unemployment END) AS adv,
           MAX(CASE WHEN scenario = 'Severe'   THEN unemployment END) AS sev
    FROM scenarios
)
SELECT base, adv, sev FROM peak
WHERE NOT (base < adv AND adv < sev);

-- name: output_nulls
SELECT scenario, quarter, portfolio_id
FROM losses
WHERE el IS NULL OR stressed_pd IS NULL OR stressed_lgd IS NULL;

-- name: output_duplicates
SELECT scenario, quarter, portfolio_id, COUNT(*) AS n
FROM losses
GROUP BY scenario, quarter, portfolio_id
HAVING COUNT(*) > 1;

-- name: output_completeness
-- Every scenario x quarter x ledger segment x region must have exactly one loss row.
SELECT (SELECT COUNT(*) FROM losses) AS rows_found,
       (SELECT COUNT(*) FROM scenarios) * (SELECT COUNT(*) FROM ledger) * 4 AS rows_expected
WHERE (SELECT COUNT(*) FROM losses)
   <> (SELECT COUNT(*) FROM scenarios) * (SELECT COUNT(*) FROM ledger) * 4;

-- name: output_missing_rows
SELECT s.scenario, s.quarter, p.portfolio_id
FROM scenarios s
CROSS JOIN portfolio p
LEFT JOIN losses l
       ON l.scenario = s.scenario AND l.quarter = s.quarter AND l.portfolio_id = p.portfolio_id
WHERE l.portfolio_id IS NULL;

-- name: output_ranges
SELECT scenario, quarter, portfolio_id, el, stressed_pd
FROM losses
WHERE el < 0 OR stressed_pd NOT BETWEEN 0 AND 1;

-- name: el_reconciliation
-- Row-level losses must add up to the capital table, scenario by scenario, quarter by quarter.
WITH s AS (
    SELECT scenario, quarter, SUM(el) AS el FROM losses GROUP BY scenario, quarter
)
SELECT c.scenario, c.quarter, s.el AS row_level_el, c.total_el
FROM capital c
LEFT JOIN s ON s.scenario = c.scenario AND s.quarter = c.quarter
WHERE s.el IS NULL OR ABS(s.el - c.total_el) > 1e-6 * ABS(c.total_el);

-- name: rwa_reconciliation
WITH s AS (
    SELECT scenario, quarter, SUM(rwa) AS rwa FROM losses GROUP BY scenario, quarter
)
SELECT c.scenario, c.quarter, s.rwa AS row_level_rwa, c.rwa
FROM capital c
LEFT JOIN s ON s.scenario = c.scenario AND s.quarter = c.quarter
WHERE s.rwa IS NULL OR ABS(s.rwa - c.rwa) > 1e-6 * ABS(c.rwa);

-- name: cet1_ratio_integrity
-- The reported ratio must equal CET1 / RWA on the same row (catches a stale denominator).
SELECT scenario, quarter, cet1_ratio, cet1 / rwa AS recomputed
FROM capital
WHERE ABS(cet1_ratio - cet1 / rwa) > 1e-9
   OR cet1_ratio NOT BETWEEN 0 AND 0.30;

-- name: loss_ordering
WITH cum AS (
    SELECT SUM(CASE WHEN scenario = 'Baseline' THEN total_el END) AS base,
           SUM(CASE WHEN scenario = 'Adverse'  THEN total_el END) AS adv,
           SUM(CASE WHEN scenario = 'Severe'   THEN total_el END) AS sev
    FROM capital
)
SELECT base, adv, sev FROM cum
WHERE NOT (base < adv * 0.99 AND adv < sev * 0.99);
