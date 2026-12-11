from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/p2_warmup/online")
OUT = Path("results/p2_warmup/p26_final_summary")

rows = []
curves = []

def auc(x, y, start, end):

    assert x.min() <= start < end <= x.max()

    mask = (x > start) & (x < end)

    xx = np.r_[start, x[mask], end]
    yy = np.interp(xx, x, y)

    return float(
        np.trapz(yy, xx)/(end-start)
    )

def find_column(df, candidates):

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Expected one of {candidates}, "
        f"found {df.columns.tolist()}"
    )

for seed in [5, 6]:

    for arm in ["no_kl", "fixed"]:

        for w in [0, 500]:

            name = (
                f"p26_{arm}_w{w}"
                f"_s{seed}_10k"
            )

            run = ROOT/name

            assert (run/"DONE.json").exists()

            files = list(
                run.glob("*_evaluations.csv")
            )

            assert len(files)==1, name

            d = pd.read_csv(files[0])

            step_col = find_column(
                d, [
                    "step",
                    "online_step",
                    "env_step",
                    "env_steps",
                    "steps",
                    "timestep",
                    "total_steps",
                ]
            )

            score_col = find_column(
                d, [
                    "normalized_score",
                    "d4rl_score",
                    "score",
                    "normalized_return",
                    "eval_normalized_score",
                    "eval_score",
                    "d4rl_normalized_score",
                ]
            )

            d = d.sort_values(step_col)

            x = d[step_col].to_numpy(
                dtype=float
            )

            y = d[score_col].to_numpy(
                dtype=float
            )

            assert np.isfinite(y).all()

            np.testing.assert_array_equal(
                x, np.arange(0,10001,100)
            )

            trace = pd.read_csv(
                run/"warmup_trace.csv"
            )

            assert {
                "env_step",
                "update_step",
            }.issubset(trace.columns)

            assert trace.update_step.max() == (
                10000-w
            ), name

            rows.append({
                "seed":seed,
                "arm":arm,
                "warmup":w,
                "updates":10000-w,

                "baseline":y[0],

                "auc_0_1k":
                    auc(x,y,0,1000),

                "auc_0_10k":
                    auc(x,y,0,10000),

                "auc_first_1k_updates":
                    auc(x,y,w,w+1000),

                "auc_first_9k_updates":
                    auc(x,y,w,w+9000),

                "auc_post_warmup":
                    auc(x,y,w,10000),

                "min_score":y.min(),

                "min_score_step":
                    int(x[np.argmin(y)]),

                "final_score":y[-1],

                "final_1k_mean":
                    y[x>=9000].mean(),
            })

            curves.append(pd.DataFrame({
                "seed":seed,
                "arm":arm,
                "warmup":w,
                "env_step":x.astype(int),
                "update_step":
                    np.maximum(x-w,0),
                "score":y,
            }))

            print(
                f"[PASS] {name}, "
                f"score_column={score_col}, "
                f"evaluations={len(d)}"
            )

results = pd.DataFrame(rows)

assert len(results)==8

assert not results.duplicated([
    "seed","arm","warmup"
]).any()

# Baseline policy must be identical
# across all four arms within each seed.

for seed,x in results.groupby("seed"):

    np.testing.assert_allclose(
        x.baseline,
        x.baseline.iloc[0],
        atol=1e-6,
        rtol=0,
    )

metrics = [
    "auc_0_1k",
    "auc_0_10k",
    "auc_first_1k_updates",
    "auc_first_9k_updates",
    "final_score",
    "final_1k_mean",
]

contrasts = []

for metric in metrics:

    for seed in [5,6]:

        z = results[
            results.seed==seed
        ].set_index(["arm","warmup"])

        n0 = z.loc[("no_kl",0),metric]
        n5 = z.loc[("no_kl",500),metric]
        f0 = z.loc[("fixed",0),metric]
        f5 = z.loc[("fixed",500),metric]

        warmup_no_kl = n5-n0
        warmup_fixed = f5-f0

        kl_w0 = f0-n0
        kl_w500 = f5-n5

        interaction = (
            warmup_fixed-warmup_no_kl
        )

        assert np.isclose(
            interaction,
            kl_w500-kl_w0
        )

        contrasts.append({
            "metric":metric,
            "seed":seed,
            "warmup_effect_no_kl":
                warmup_no_kl,
            "warmup_effect_fixed":
                warmup_fixed,
            "kl_effect_w0":kl_w0,
            "kl_effect_w500":kl_w500,
            "interaction":interaction,
        })

contrasts = pd.DataFrame(contrasts)

mean_contrasts = (
    contrasts.drop(columns="seed")
    .groupby("metric")
    .mean()
)

mean_results = results.groupby([
    "arm","warmup"
])[[
    "auc_0_1k",
    "auc_0_10k",
    "auc_first_9k_updates",
    "min_score",
    "final_score",
    "final_1k_mean",
]].mean()

print("\n===== INDIVIDUAL RUN RESULTS =====")

print(results.round(6).to_string(index=False))

print("\n===== MEAN ACROSS SEEDS =====")

print(mean_results.round(6).to_string())

print("\n===== FULL 10K AUC CONTRASTS =====")

print(
    contrasts[
        contrasts.metric=="auc_0_10k"
    ].round(6).to_string(index=False)
)

print("\n===== MATCHED 9K UPDATE CONTRASTS =====")

print(
    contrasts[
        contrasts.metric=="auc_first_9k_updates"
    ].round(6).to_string(index=False)
)

print("\n===== ALL MEAN CONTRASTS =====")

print(mean_contrasts.round(6).to_string())

print("\n===== INTERACTION CONSISTENCY =====")

for metric in metrics:

    x = contrasts[
        contrasts.metric==metric
    ]

    print(
        metric,
        "interactions=",
        x.interaction.round(6).tolist(),
        "positive=",
        int((x.interaction>0).sum()),
        "/2"
    )

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"run_summary.csv",index=False
)

pd.concat(
    curves,ignore_index=True
).to_csv(
    OUT/"learning_curves.csv",index=False
)

contrasts.to_csv(
    OUT/"paired_contrasts.csv",index=False
)

mean_contrasts.to_csv(
    OUT/"mean_contrasts.csv"
)

mean_results.to_csv(
    OUT/"mean_results.csv"
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "runs":8,
        "seeds":[5,6],
        "arms":["no_kl","fixed"],
        "warmup":[0,500],
        "environment_steps":10000,
        "matched_updates":9000,
        "evaluation_frequency":100,
        "auc":"trapezoidal time average",
        "paired_factorial_analysis":True,
        "baseline_check":True,
        "update_count_check":True,
    },indent=2)
)

print("\nALL P2.6-C CHECKS PASSED")
