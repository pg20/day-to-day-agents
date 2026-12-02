# Eval history

Every run of `python evals.py`, oldest first. Same 7 questions, 2 runs each, on
`gpt-oss-csv` (gpt-oss:20b, local). An answer passes only if it has the exact
figures, with ground truth computed directly by pandas. It's a small sample and
local models vary run to run, so compare trends, not single runs.

| Run | Change | Accuracy | Runs with an error → still correct | Self-corrections | Median time | Details |
|---|---|---|---|---|---|---|
| 1 | Baseline guardrails (unsafe code, empty/NaN results, duplicate categories) | **13/14** | 3 → 3 | 4 | 45s | [run 1](runs/run1_baseline_13of14.md) |
| 2 | + Partial-filter check (first version) | **11/14** | 2 → 1 | 2 | 37s | [run 2](runs/run2_filter_check_buggy_11of14.md) |
| 3 | Partial-filter check fixed | **14/14** | 4 → 4 | 5 | 35s | [run 3](runs/run3_filter_check_fixed_14of14.md) |
| 4 | + Number grounding on final answers | **14/14** | 4 → 4 | 8 | 38s | [run 4](runs/run4_number_grounding_14of14.md) |

## What each run taught

- **Run 1:** one silent miss. "Laptops sold in the South" came back 94 instead of
  110, because the model filtered on `'South'` and skipped `' south'` and `'SOUTH '`.
  No error was raised, so there was nothing to self-correct. This led to the partial-filter check.
- **Run 2:** the new check never fired. It skipped any code that cleaned *any*
  column, and the model always cleaned the revenue column. The laptop question still
  said 94, twice. Plus one unrelated miss: Monitor named instead of Laptop for
  revenue per unit. The check passed its unit tests; only the eval caught the bug.
- **Run 3:** after fixing the check to look only at comparisons against the raw
  column, the laptop question passed in both runs, each time through a self-correction.
- **Run 4:** number grounding added no false alarms: no answer came back with an
  unverified-numbers warning. Self-corrections rose from 5 to 8 as the answer check
  sent drafts back for re-computation.

From now on `evals.py` appends a row here automatically. Pass `--label` to describe what changed.
