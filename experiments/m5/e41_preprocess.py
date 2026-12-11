from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA = Path("data/m5")
OUT = Path("results/e4_m5/e41_preprocess")

sales_path = DATA / "sales_train_evaluation.csv"
calendar_path = DATA / "calendar.csv"

meta = [
    "id", "item_id", "dept_id",
    "cat_id", "store_id", "state_id"
]

train_days = [f"d_{i}" for i in range(1001, 1501)]
all_days = [f"d_{i}" for i in range(1001, 1942)]

candidates = []

# Select SKU using training data only.
for chunk in pd.read_csv(
    sales_path,
    usecols=meta + train_days,
    chunksize=500
):
    chunk = chunk[chunk.cat_id == "FOODS"].copy()

    if chunk.empty:
        continue

    x = chunk[train_days].to_numpy(dtype=float)

    chunk["mean_demand"] = x.mean(axis=1)
    chunk["std_demand"] = x.std(axis=1)
    chunk["nonzero_rate"] = (x > 0).mean(axis=1)
    chunk["q95"] = np.quantile(x, .95, axis=1)

    eligible = chunk[
        (chunk.mean_demand >= 3) &
        (chunk.mean_demand <= 8) &
        (chunk.nonzero_rate >= .80) &
        (chunk.q95 <= 18)
    ].copy()

    eligible["selection_score"] = (
        (eligible.mean_demand - 5).abs()
        + 2 * (1 - eligible.nonzero_rate)
    )

    candidates.append(
        eligible[meta + [
            "mean_demand", "std_demand",
            "nonzero_rate", "q95",
            "selection_score"
        ]]
    )

pool = pd.concat(candidates, ignore_index=True)

assert len(pool) > 0, "No eligible SKU"

pool = pool.sort_values(
    ["selection_score", "id"]
).reset_index(drop=True)

selected = pool.iloc[0]
sku = selected["id"]

print("\n=== ELIGIBLE SKUs ===")
print(len(pool))

print("\n=== TOP 10 CANDIDATES ===")
print(pool.head(10).to_string(index=False))

print("\n=== SELECTED SKU ===")
print(selected.to_string())

# Load full ch

