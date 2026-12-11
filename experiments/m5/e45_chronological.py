from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/e4_m5")
OUT = ROOT / "e45_chronological"

df = pd.read_csv(
    ROOT / "e41_preprocess/demand_series.csv"
).sort_values("day").reset_index(drop=True)

demand = df.demand.to_numpy(dtype=int)

CAP = 40
MAX_ORDER = 30
C, H, P = 1., .5, 5.
TEACHER = 8

# Design choices fixed before policy comparison.
WINDOW = 60
QUANTILE = .90
MIX = .50

train = demand[df.split == "train"]

def target_quantile(x):

    x = np.sort(np.asarray(x))
    index = int(np.ceil(QUANTILE * len(x))) - 1

    return int(np.clip(x[index], 0, CAP))


static_target = target_quantile(train)

policies = [
    "frozen_teacher",
    "static_quantile",
    "rolling_quantile",
    "fixed_blend"
]

rows = []
daily = []

for split in ["dev", "test"]:

    indices = np.flatnonzero(
        df.split.to_numpy() == split
    )

    for policy in policies:

        inventory = 0

        for t in indices:

            # Only observations before the current day.
            history = demand[max(0, t-WINDOW):t]
            assert len(history) == WINDOW

            rolling_target = target_quantile(history)

            teacher_order = np.clip(
                TEACHER - inventory,
                0, min(MAX_ORDER, CAP-inventory)
            )

            rolling_order = np.clip(
                rolling_target - inventory,
                0, min(MAX_ORDER, CAP-inventory)
            )

            if policy == "frozen_teacher":
                order = teacher_order

            elif policy == "static_quantile":
                order = static_target - inventory

            elif policy == "rolling_quantile":
                order = rolling_order

            elif policy == "fixed_blend":
                order = np.floor(
                    MIX * teacher_order
                    + (1-MIX) * rolling_order
                    + .5
                )

            order = int(np.clip(
                order, 0,
                min(MAX_ORDER, CAP-inventory)
            ))

            available = inventory + order
            d = int(demand[t])

            fulfilled = min(available, d)
            shortage = d - fulfilled
            remaining = available - fulfilled

            ordering_cost = C * order
            holding_cost = H * remaining
            shortage_cost = P * shortage

            total_cost = (
                ordering_cost
                + holding_cost
                + shortage_cost
            )

            assert 0 <= remaining <= CAP
            assert 0 <= order <= MAX_ORDER
            assert fulfilled + shortage == d
            assert available == fulfilled + remaining

            daily.append({
                "split": split,
                "policy": policy,
                "day": int(df.loc[t, "day"]),
                "date": df.loc[t, "date"],
                "inventory_before": inventory,
                "rolling_target": rolling_target,
                "order": order,
                "demand": d,
                "fulfilled": fulfilled,
                "shortage": shortage,
                "inventory_after": remaining,
                "ordering_cost": ordering_cost,
                "holding_cost": holding_cost,
                "shortage_cost": shortage_cost,
                "total_cost": total_cost
            })

            inventory = remaining


daily = pd.DataFrame(daily)

for (split, policy), g in daily.groupby(
    ["split", "policy"]
):

    rows.append({
        "split": split,
        "policy": policy,
        "days": len(g),
        "total_cost": g.total_cost.sum(),
        "mean_daily_cost": g.total_cost.mean(),
        "ordering_cost": g.ordering_cost.sum(),
        "holding_cost": g.holding_cost.sum(),
        "shortage_cost": g.shortage_cost.sum(),
        "fill_rate": (
            g.fulfilled.sum() / g.demand.sum()
        ),
        "stockout_day_rate": (
            g.shortage > 0
        ).mean(),
        "mean_inventory": g.inventory_after.mean(),
        "mean_order": g.order.mean()
    })

summary = pd.DataFrame(rows)

for split in ["dev", "test"]:

    mask = summary.split == split

    teacher_cost = summary.loc[
        mask &
        (summary.policy == "frozen_teacher"),
        "total_cost"
    ].iloc[0]

    summary.loc[mask, "saving_vs_teacher_pct"] = (
        100 * (
            teacher_cost
            - summary.loc[mask, "total_cost"]
        ) / teacher_cost
    )

OUT.mkdir(parents=True, exist_ok=False)

daily.to_csv(
    OUT / "daily_trajectories.csv",
    index=False
)

summary.to_csv(
    OUT / "policy_summary.csv",
    index=False
)

(OUT / "manifest.json").write_text(
    json.dumps({
        "window": WINDOW,
        "quantile": QUANTILE,
        "teacher_target": TEACHER,
        "static_target": static_target,
        "fixed_mix": MIX,
        "initial_inventory": 0,
        "capacity": CAP,
        "max_order": MAX_ORDER,
        "ordering_cost": C,
        "holding_cost": H,
        "shortage_cost": P
    }, indent=2)
)

print("\n=== POLICY SETTINGS ===")
print("Teacher target:", TEACHER)
print("Static quantile target:", static_target)
print("Rolling window:", WINDOW)

print("\n=== CHRONOLOGICAL RESULTS ===")

print(
    summary.round(5).to_string(index=False)
)

print("\n[CHRONOLOGICAL DONE]", OUT)
