# Eval results · `gpt-oss-csv`

- **Accuracy:** 13/14 answers had the exact figures (93%)
- **Hit an error mid-run:** 3/14 · of those, still correct: 3
- **Self-corrections:** 4
- **Median time per question:** 45s

| # | Run | Result | Tool calls | Errors | Self-corrections | Time | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 1 | ✅ | 3 | 1 | 1 | 48s |  |
| 1 | 2 | ✅ | 5 | 2 | 2 | 38s |  |
| 2 | 1 | ✅ | 2 | 0 | 0 | 33s |  |
| 2 | 2 | ✅ | 2 | 0 | 0 | 54s |  |
| 3 | 1 | ✅ | 3 | 1 | 1 | 105s |  |
| 3 | 2 | ✅ | 4 | 0 | 0 | 131s |  |
| 4 | 1 | ✅ | 2 | 0 | 0 | 42s |  |
| 4 | 2 | ✅ | 2 | 0 | 0 | 28s |  |
| 5 | 1 | ❌ | 2 | 0 | 0 | 34s | missing number 110.0 |
| 5 | 2 | ✅ | 3 | 0 | 0 | 52s |  |
| 6 | 1 | ✅ | 2 | 0 | 0 | 54s |  |
| 6 | 2 | ✅ | 2 | 0 | 0 | 60s |  |
| 7 | 1 | ✅ | 2 | 0 | 0 | 35s |  |
| 7 | 2 | ✅ | 3 | 0 | 0 | 36s |  |

## Questions

1. What was total revenue by region? Which region is top?
2. Which month of 2025 had the highest revenue, and how much was it?
3. Which product has the highest revenue per unit in the Online channel?
4. How many orders are missing a revenue value?
5. How many Laptop units were sold in the South region?
6. Which sales channel brought in the most revenue in Q4 2025 (October to December), and how much?
7. What is the total revenue across all orders?

## Known miss

Q5 run 1 answered 94 Laptop units for South (correct: 110). The model filtered on exactly `'South'` and missed `' south'` / `'SOUTH '`. The duplicate-category guardrail only checks grouped results, so a filter on a messy category isn't caught yet.
