# Eval results · `gpt-oss-csv`

- **Accuracy:** 11/14 answers had the exact figures (79%)
- **Hit an error mid-run:** 2/14 · of those, still correct: 1
- **Self-corrections:** 2
- **Median time per question:** 37s

| # | Run | Result | Tool calls | Errors | Self-corrections | Time | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 1 | ✅ | 3 | 0 | 0 | 46s |  |
| 1 | 2 | ✅ | 3 | 1 | 1 | 36s |  |
| 2 | 1 | ✅ | 2 | 0 | 0 | 50s |  |
| 2 | 2 | ✅ | 2 | 0 | 0 | 40s |  |
| 3 | 1 | ✅ | 3 | 0 | 0 | 50s |  |
| 3 | 2 | ❌ | 4 | 1 | 1 | 70s | named 'Monitor' as the answer, expected 'Laptop' |
| 4 | 1 | ✅ | 2 | 0 | 0 | 16s |  |
| 4 | 2 | ✅ | 1 | 0 | 0 | 13s |  |
| 5 | 1 | ❌ | 2 | 0 | 0 | 28s | missing number 110.0 |
| 5 | 2 | ❌ | 2 | 0 | 0 | 27s | missing number 110.0 |
| 6 | 1 | ✅ | 3 | 0 | 0 | 63s |  |
| 6 | 2 | ✅ | 2 | 0 | 0 | 38s |  |
| 7 | 1 | ✅ | 2 | 0 | 0 | 21s |  |
| 7 | 2 | ✅ | 2 | 0 | 0 | 22s |  |

## Questions

1. What was total revenue by region? Which region is top?
2. Which month of 2025 had the highest revenue, and how much was it?
3. Which product has the highest revenue per unit in the Online channel?
4. How many orders are missing a revenue value?
5. How many Laptop units were sold in the South region?
6. Which sales channel brought in the most revenue in Q4 2025 (October to December), and how much?
7. What is the total revenue across all orders?
