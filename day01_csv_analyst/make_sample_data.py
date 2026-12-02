"""Generate sample_data/sales.csv: realistic, deliberately messy sales data.

Messiness that tends to trip up a first attempt (and shows off self-correction):
- "Revenue ($)" is text like "$1,234.50", not a number
- "Order Date" is a string, not a datetime
- "Region" has mixed case and stray spaces (" north", "NORTH ")
- a few blank Units and Revenue values
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(30)
n = 600

products = {"Laptop": 1150, "Monitor": 240, "Keyboard": 65, "Headset": 90, "Webcam": 75}
regions = ["North", "South", "East", "West"]
channels = ["Online", "Retail", "Partner"]

dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
product = rng.choice(list(products), n, p=[0.15, 0.2, 0.25, 0.22, 0.18])
units = rng.integers(1, 12, n)
# Q4 bump so there is a trend worth charting
season = np.where(dates.month >= 10, 1.35, 1.0)
price = np.array([products[p] for p in product]) * rng.normal(1.0, 0.06, n) * season
revenue = units * price

region = rng.choice(regions, n)
messy_region = [
    r if i % 7 else (f" {r.lower()}" if i % 2 else f"{r.upper()} ") for i, r in enumerate(region)
]

df = pd.DataFrame(
    {
        "Order ID": [f"ORD-{10000 + i}" for i in range(n)],
        "Order Date": dates.strftime("%Y-%m-%d"),
        "Region": messy_region,
        "Channel": rng.choice(channels, n, p=[0.5, 0.3, 0.2]),
        "Product": product,
        "Units": units.astype(float),
        "Revenue ($)": [f"${v:,.2f}" for v in revenue],
    }
)
df.loc[rng.choice(n, 8, replace=False), "Units"] = np.nan
df.loc[rng.choice(n, 6, replace=False), "Revenue ($)"] = ""
df = df.sort_values("Order Date").reset_index(drop=True)

out = Path(__file__).parent / "sample_data" / "sales.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows to {out}")
