from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/e1_5")
df = pd.read_csv(OUT / "support_benefit.csv")

DIST = "teacher_knn_distance"
BENEFIT = "estimated_benefit"
ACTION = "action_distance"

# --------------------------------------------------
# 1. Basic diagnostics
# --------------------------------------------------
print("\n=== C1: Basic diagnostics ===")

print("N:", len(df))

print(
    "Support-benefit Spearman:",
    df[DIST].corr(df[BENEFIT], method="spearman")
)

print(
    "Action-distance Spearman:",
    df[DIST].corr(df[ACTION], method="spearman")
)

print(
    "Action-benefit Spearman:",
    df[ACTION].corr(df[BENEFIT], method="spearman")
)

# --------------------------------------------------
# 2. Partial rank correlation
# --------------------------------------------------
# Residualize ranked support and benefit on ranked
# action distance. This is descriptive, not causal.

def rank_residual(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ beta

r_support = df[DIST].rank().to_numpy()
r_benefit = df[BENEFIT].rank().to_numpy()
r_action = df[ACTION].rank().to_numpy()

support_resid = rank_residual(r_support, r_action)
benefit_resid = rank_residual(r_benefit, r_action)

partial_rho = np.corrcoef(
    support_resid, benefit_resid
)[0, 1]

print("\n=== Partial Rank Correlation ===")
print("Controlling for action distance:", partial_rho)

# --------------------------------------------------
# 3. Within-action-distance strata
# --------------------------------------------------
df["action_distance_group"] = pd.qcut(
    df[ACTION],
    q=5,
    labels=["D1", "D2", "D3", "D4", "D5"],
    duplicates="drop"
)

rows = []

for group, sub in df.groupby(
    "action_distance_group", observed=True
):
    rows.append({
        "group": str(group),
        "n": len(sub),
        "mean_action_distance": sub[ACTION].mean(),
        "spearman_support_benefit":
            sub[DIST].corr(sub[BENEFIT], method="spearman"),
        "mean_benefit": sub[BENEFIT].mean(),
        "negative_rate": (sub[BENEFIT] < 0).mean(),
    })

strata = pd.DataFrame(rows)

print("\n=== Within Action-Distance Groups ===")
print(strata.to_string(index=False))

# --------------------------------------------------
# 4. Distribution and outlier diagnostics
# --------------------------------------------------
print("\n=== Benefit Distribution ===")

print(
    df[BENEFIT].quantile(
        [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    ).to_string()
)

# Compare central 90% and full sample.
low, high = df[BENEFIT].quantile([0.05, 0.95])
trimmed = df[
    df[BENEFIT].between(low, high)
]

print("\n=== Central 90% Sensitivity ===")
print("N:", len(trimmed))
print("Mean benefit:", trimmed[BENEFIT].mean())
print(
    "Spearman support-benefit:",
    trimmed[DIST].corr(
        trimmed[BENEFIT], method="spearman"
    )
)

# --------------------------------------------------
# 5. Save
# --------------------------------------------------
strata.to_csv(
    OUT / "c1_action_distance_strata.csv",
    index=False
)

summary = pd.DataFrame([{
    "n": len(df),
    "support_benefit_rho":
        df[DIST].corr(df[BENEFIT], method="spearman"),
    "support_action_rho":
        df[DIST].corr(df[ACTION], method="spearman"),
    "action_benefit_rho":
        df[ACTION].corr(df[BENEFIT], method="spearman"),
    "partial_rank_rho": partial_rho,
    "trimmed_support_benefit_rho":
        trimmed[DIST].corr(
            trimmed[BENEFIT], method="spearman"
        ),
}])

summary.to_csv(
    OUT / "c1_summary.csv",
    index=False
)

print("\nSaved:")
print(OUT / "c1_summary.csv")
print(OUT / "c1_action_distance_strata.csv")
