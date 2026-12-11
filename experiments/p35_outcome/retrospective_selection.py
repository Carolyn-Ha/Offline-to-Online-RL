from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd

from scipy.stats import t

ROOT = Path("results/p3_identification")
OUT = Path("results/p35_outcome/retrospective_v1")

assert not OUT.exists()

STAGES = [100,500,1000]

# Fixed is first so ties favor the fallback.
METHODS = [
    "fixed",
    "no_kl",
    "support",
    "advantage",
]

SIZES = [2,3,5]
ALPHA = .05

frames = []

for stage in STAGES:

    run = ROOT/f"p33_policy_rollout_full_s{stage}"

    assert (run/"DONE.json").exists(), run

    d = pd.read_csv(
        run/"episode_returns.csv"
    )

    assert len(d)==2000
    assert d.stage.eq(stage).all()
    assert d.batch.nunique()==20
    assert d.method.nunique()==10
    assert np.allclose(d.lambda_base,.1)

    assert set(d.eval_seed)==set(
        range(72000,72010)
    )

    assert not d.duplicated([
        "stage","batch",
        "method","eval_seed",
    ]).any()

    assert np.isfinite(
        d[[
            "raw_return",
            "normalized_score",
        ]]
    ).all().all()

    frames.append(d)

    print(
        f"[PASS] stage={stage}, "
        f"episodes={len(d)}"
    )

data = pd.concat(
    frames,ignore_index=True
)

assert len(data)==6000

data = data[
    data.method.isin(METHODS)
].copy()

assert len(data)==2400

rows = []

for (stage,batch),d in data.groupby([
    "stage","batch"
]):

    raw = d.pivot(
        index="method",
        columns="eval_seed",
        values="raw_return",
    ).reindex(METHODS)

    scores = d.pivot(
        index="method",
        columns="eval_seed",
        values="normalized_score",
    ).reindex(METHODS)

    assert raw.shape==(4,10)
    assert not raw.isna().any().any()
    assert not scores.isna().any().any()

    folds = [
        (
            list(range(72000,72005)),
            list(range(72005,72010)),
        ),
        (
            list(range(72005,72010)),
            list(range(72000,72005)),
        ),
    ]

    for fold,(pool,test) in enumerate(folds):

        assert not set(pool)&set(test)

        test_raw = raw[test].to_numpy()
        test_scores = scores[test].to_numpy()

        for n in SIZES:

            critical = t.ppf(
                1-ALPHA/(len(METHODS)-1),
                df=n-1,
            )

            for split,val in enumerate(
                combinations(pool,n)
            ):

                assert not set(val)&set(test)

                # Validation-only comparisons.
                v = raw[list(val)].to_numpy()

                gains = v-v[[0]]

                means = gains.mean(axis=1)

                se = (
                    gains.std(
                        axis=1,ddof=1
                    )/np.sqrt(n)
                )

                lcb = means-critical*se

                lcb[0] = 0.

                chosen = {
                    "fixed":0,
                    "no_kl":1,
                    "support":2,
                    "advantage":3,

                    "empirical_best":
                        int(np.argmax(means)),

                    "outcome_validated":
                        int(np.argmax(lcb)),
                }

                # Only now evaluate selected
                # candidates on test episodes.

                for rule,k in chosen.items():

                    ret = test_raw[k]

                    score = test_scores[k]

                    fixed_gain = (
                        ret-test_raw[0]
                    ).mean()

                    no_kl_gain = (
                        ret-test_raw[1]
                    ).mean()

                    rows.append({
                        "stage":stage,
                        "batch":batch,
                        "fold":fold,
                        "split":split,
                        "n_validation":n,

                        "validation_seeds":
                            ",".join(map(str,val)),

                        "test_seeds":
                            ",".join(map(str,test)),

                        "rule":rule,

                        "selected_method":
                            METHODS[k],

                        "validation_gain":
                            means[k],

                        "validation_lcb":
                            lcb[k],

                        "test_return":
                            ret.mean(),

                        "test_score":
                            score.mean(),

                        "test_gain_vs_fixed":
                            fixed_gain,

                        "test_gain_vs_no_kl":
                            no_kl_gain,

                        "test_score_gain_vs_fixed":
                            (
                                score
                                -test_scores[0]
                            ).mean(),

                        "test_negative_vs_fixed":
                            bool(
                                fixed_gain<-1e-8
                            ),

                        "nonfallback":
                            bool(k!=0),
                    })

results = pd.DataFrame(rows)

# 60 batches x 2 folds x
# (10+10+1) subsets x 6 rules.

assert len(results)==15120

assert not results.duplicated([
    "stage","batch","fold",
    "split","n_validation","rule",
]).any()

fixed = results[
    results.rule=="fixed"
]

np.testing.assert_allclose(
    fixed.test_gain_vs_fixed,
    0.,atol=1e-10
)

validated = results[
    results.rule=="outcome_validated"
]

assert validated.validation_lcb.min()>=-1e-10

assert (
    validated[
        validated.nonfallback
    ].validation_lcb>0
).all()

# Aggregate overlapping validation splits
# within each checkpoint/batch first.

batch_summary = results.groupby([
    "stage",
    "batch",
    "n_validation",
    "rule",
]).agg(
    mean_test_return=(
        "test_return","mean"
    ),
    mean_test_score=(
        "test_score","mean"
    ),
    mean_gain_vs_fixed=(
        "test_gain_vs_fixed","mean"
    ),
    mean_gain_vs_no_kl=(
        "test_gain_vs_no_kl","mean"
    ),
    mean_score_gain_vs_fixed=(
        "test_score_gain_vs_fixed","mean"
    ),
    negative_test_fraction=(
        "test_negative_vs_fixed","mean"
    ),
    nonfallback_fraction=(
        "nonfallback","mean"
    ),
).reset_index()

assert len(batch_summary)==1080

summary = batch_summary.groupby([
    "stage",
    "n_validation",
    "rule",
]).agg(
    mean_test_return=(
        "mean_test_return","mean"
    ),
    mean_test_score=(
        "mean_test_score","mean"
    ),
    mean_gain_vs_fixed=(
        "mean_gain_vs_fixed","mean"
    ),
    mean_gain_vs_no_kl=(
        "mean_gain_vs_no_kl","mean"
    ),
    mean_score_gain_vs_fixed=(
        "mean_score_gain_vs_fixed","mean"
    ),
    negative_test_fraction=(
        "negative_test_fraction","mean"
    ),
    nonfallback_fraction=(
        "nonfallback_fraction","mean"
    ),
)

frequency = (
    results[
        results.rule.isin([
            "empirical_best",
            "outcome_validated",
        ])
    ].groupby([
        "stage",
        "n_validation",
        "rule",
        "selected_method",
    ]).size()
    .rename("count")
    .reset_index()
)

frequency["fraction"] = (
    frequency["count"]
    /frequency.groupby([
        "stage",
        "n_validation",
        "rule",
    ])["count"].transform("sum")
)

print("\n===== N=5: ALL METHODS =====")

print(
    summary.reset_index()
    .query("n_validation == 5")
    .round(6)
    .to_string(index=False)
)

print("\n===== VALIDATION SAMPLE EFFICIENCY =====")

print(
    summary.reset_index()
    .query(
        "rule in "
        "['empirical_best','outcome_validated']"
    )[[
        "stage",
        "n_validation",
        "rule",
        "mean_gain_vs_fixed",
        "mean_gain_vs_no_kl",
        "mean_score_gain_vs_fixed",
        "negative_test_fraction",
        "nonfallback_fraction",
    ]].round(6).to_string(index=False)
)

print("\n===== CANDIDATE SELECTION FREQUENCY =====")

print(
    frequency.round(6)
    .to_string(index=False)
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_selections.csv",
    index=False,
)

batch_summary.to_csv(
    OUT/"batch_summary.csv",
    index=False,
)

summary.to_csv(
    OUT/"summary.csv"
)

frequency.to_csv(
    OUT/"selection_frequency.csv",
    index=False,
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "source_rollouts":6000,
        "candidate_rollouts":2400,
        "stages":STAGES,
        "batches_per_stage":20,
        "candidate_methods":METHODS,
        "validation_sizes":SIZES,
        "test_size":5,
        "selection_records":len(results),
        "fallback":"fixed",
        "alpha":ALPHA,
        "validation_test_disjoint":True,
        "retrospective":True,
        "independent_confirmation":False,
        "online_algorithm_tested":False,
    },indent=2)
)

print("\nALL P3.5-B1 CHECKS PASSED")
