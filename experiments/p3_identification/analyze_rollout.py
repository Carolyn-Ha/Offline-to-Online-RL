from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(
    "results/p3_identification/p33_rollout_full_v1"
)

assert (ROOT / "DONE.json").exists()

df = pd.read_csv(ROOT / "rollout_results.csv")
coverage = pd.read_csv(ROOT / "collection_coverage.csv")

assert len(df) == 279

assert not df.duplicated(
    ["stage", "state_id"]
).any()

rng = np.random.default_rng(42)

rows = []
signal_rows = []

for stage, g in df.groupby("stage"):

    g = g.reset_index(drop=True)

    clusters = [
        np.asarray(idx)
        for idx in g.groupby("episode").indices.values()
    ]

    n_clusters = len(clusters)

    for h in (25, 100, 250):

        target = f"rollout_advantage_{h}"

        y = g[target].to_numpy()

        # Episode-cluster bootstrap.
        # Preserve within-episode dependence.

        boot = []

        for _ in range(5000):

            selected = rng.integers(
                0, n_clusters, n_clusters
            )

            idx = np.concatenate([
                clusters[i] for i in selected
            ])

            boot.append(y[idx].mean())

        teacher_short = (
            g["teacher_steps"].to_numpy() < h
        )

        student_short = (
            g["student_steps"].to_numpy() < h
        )

        both_full = ~(
            teacher_short | student_short
        )

        # Leave-one-episode-out sensitivity.

        loo = [
            np.delete(y, idx).mean()
            for idx in clusters
            if len(idx) < len(y)
        ]

        critic = g["critic_advantage"].to_numpy()

        nonzero = y != 0

        sign_accuracy = np.mean(
            (critic[nonzero] > 0)
            == (y[nonzero] > 0)
        ) if nonzero.any() else np.nan

        rows.append({
            "stage": stage,
            "horizon": h,
            "states": len(y),
            "episodes": n_clusters,
            "mean": y.mean(),
            "median": np.median(y),
            "std": y.std(ddof=1),
            "q05": np.quantile(y, .05),
            "q95": np.quantile(y, .95),
            "minimum": y.min(),
            "maximum": y.max(),
            "ci_low": np.quantile(boot, .025),
            "ci_high": np.quantile(boot, .975),
            "positive_fraction": (y > 0).mean(),
            "negative_fraction": (y < 0).mean(),
            "critic_sign_accuracy": sign_accuracy,
            "always_student_accuracy":
                (y[nonzero] < 0).mean()
                if nonzero.any() else np.nan,
            "teacher_short_fraction":
                teacher_short.mean(),
            "student_short_fraction":
                student_short.mean(),
            "both_full_n": both_full.sum(),
            "both_full_mean":
                y[both_full].mean()
                if both_full.any() else np.nan,
            "loo_min_mean": min(loo),
            "loo_max_mean": max(loo),
        })

        for signal in [
            "critic_advantage",
            "knn_familiarity",
            "action_distance",
        ]:

            x = g[signal].to_numpy()

            rho = spearmanr(x, y).correlation

            labels = y[nonzero] > 0

            auc = (
                roc_auc_score(labels, x[nonzero])
                if len(np.unique(labels)) == 2
                else np.nan
            )

            signal_rows.append({
                "stage": stage,
                "horizon": h,
                "signal": signal,
                "spearman": rho,
                "auroc": auc,
                "n": len(y),
            })

summary = pd.DataFrame(rows)
signals = pd.DataFrame(signal_rows)

summary.to_csv(
    ROOT / "utility_summary.csv",
    index=False,
)

signals.to_csv(
    ROOT / "signal_calibration_initial.csv",
    index=False,
)

print("===== RETURN DISTRIBUTION =====")

print(summary[[
    "stage", "horizon", "states",
    "mean", "median", "ci_low", "ci_high",
    "positive_fraction", "minimum", "maximum",
]].round(6).to_string(index=False))

print("\n===== TERMINATION AND SENSITIVITY =====")

print(summary[[
    "stage", "horizon",
    "teacher_short_fraction",
    "student_short_fraction",
    "both_full_n", "both_full_mean",
    "loo_min_mean", "loo_max_mean",
]].round(6).to_string(index=False))

print("\n===== CRITIC SIGN ACCURACY =====")

print(summary[[
    "stage", "horizon",
    "critic_sign_accuracy",
    "always_student_accuracy",
]].round(6).to_string(index=False))

print("\n===== SIGNAL CALIBRATION =====")

print(signals.round(6).to_string(index=False))

print("\n===== STATE COLLECTION COVERAGE =====")

print(
    df.groupby(["stage", "elapsed"])
    .size().unstack(fill_value=0)
)

print("\n===== LARGEST POSITIVE ADVANTAGES =====")

print(
    df.nlargest(10, "rollout_advantage_250")[[
        "stage", "episode", "elapsed",
        "critic_advantage",
        "rollout_advantage_250",
        "teacher_steps", "student_steps",
    ]].round(6).to_string(index=False)
)

print("\nALL ROLLOUT ANALYSES COMPLETE")
