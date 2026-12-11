from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/p4_inventory")

src = ROOT / "p46_strength_v1"

assert (src/"DONE.json").exists()

d = pd.read_csv(src/"all_results.csv")

assert len(d)==210
assert d.matching_error.max()<1e-8

keys = [
    "true_rho",
    "family",
    "assumed_rho",
    "assumed_error",
    "utility_profile",
]

betas = [0.,.5,1.,2.,4.,8.,16.]

assert not d.duplicated(keys+["beta"]).any()

wide = d.pivot(
    index=keys,
    columns="beta",
    values="saving_vs_fixed_pct",
)

assert wide.shape==(30,7)
assert list(wide.columns)==betas
assert not wide.isna().any().any()

np.testing.assert_allclose(
    wide[0.],0.,atol=1e-8
)

wide = wide.reset_index()

correct = (
    (wide.family=="posterior")
    & (wide.true_rho==wide.assumed_rho)
    & (wide.assumed_error==.25)
)

moderate = (
    (
        (wide.family=="posterior")
        & (wide.assumed_error<=.5)
    )
    | (
        (wide.family=="utility")
        & (wide.utility_profile=="compressed")
    )
)

sets = {
    "correct":wide[correct].copy(),
    "moderate":wide[moderate].copy(),
    "full_stress":wide.copy(),
}

assert len(sets["correct"])==2
assert len(sets["moderate"])==20
assert len(sets["full_stress"])==30

summary_rows = []
sensitivity_rows = []
scenario_rows = []

for name,x in sets.items():

    print(
        f"\n===== UNCERTAINTY SET: {name} ====="
    )

    values = x[betas].to_numpy()

    oracle_index = values.argmax(axis=1)
    oracle = values.max(axis=1)

    # Best-in-grid oracle includes uniform,
    # so its saving cannot be negative.

    assert oracle.min()>=-1e-8

    sensitivity = []

    for beta in betas:

        saving = x[beta].to_numpy()

        regret = oracle-saving

        assert regret.min()>=-1e-8

        row = {
            "uncertainty_set":name,
            "beta":beta,
            "n_scenarios":len(x),
            "mean_saving_pct":saving.mean(),
            "worst_saving_pct":saving.min(),
            "best_saving_pct":saving.max(),
            "mean_regret_pp":regret.mean(),
            "worst_regret_pp":regret.max(),
            "negative_count":int(
                (saving < -1e-8).sum()
            ),
        }

        sensitivity.append(row)

    s = pd.DataFrame(sensitivity)

    sensitivity_rows.extend(sensitivity)

    print(s.round(6).to_string(index=False))

    best_mean = float(
        s.sort_values(
            ["mean_saving_pct","beta"],
            ascending=[False,True],
        ).iloc[0].beta
    )

    maximin = float(
        s.sort_values(
            ["worst_saving_pct","beta"],
            ascending=[False,True],
        ).iloc[0].beta
    )

    minimax_regret = float(
        s.sort_values(
            ["worst_regret_pp","beta"],
            ascending=[True,True],
        ).iloc[0].beta
    )

    safe = s[
        s.worst_saving_pct>=-1e-8
    ]

    assert len(safe)>0

    safe_beta = float(
        safe.sort_values(
            ["mean_saving_pct","beta"],
            ascending=[False,True],
        ).iloc[0].beta
    )

    methods = {
        "uniform":0.,
        "fixed_beta2":2.,
        "strong_beta16":16.,
        "best_common_mean":best_mean,
        "maximin":maximin,
        "minimax_regret":minimax_regret,
        "best_safe_mean":safe_beta,
        "oracle_adaptive":None,
    }

    for method,beta in methods.items():

        if beta is None:
            saving = oracle.copy()
            chosen = np.asarray(betas)[oracle_index]
        else:
            saving = x[beta].to_numpy()
            chosen = np.full(len(x),beta)

        regret = oracle-saving

        summary_rows.append({
            "uncertainty_set":name,
            "method":method,
            "n_scenarios":len(x),
            "common_beta":beta,
            "mean_selected_beta":chosen.mean(),
            "mean_saving_pct":saving.mean(),
            "worst_saving_pct":saving.min(),
            "mean_regret_pp":regret.mean(),
            "worst_regret_pp":regret.max(),
            "negative_count":int(
                (saving < -1e-8).sum()
            ),
        })

        z = x[keys].copy()

        z["uncertainty_set"] = name
        z["method"] = method
        z["selected_beta"] = chosen
        z["saving_pct"] = saving
        z["oracle_saving_pct"] = oracle
        z["regret_pp"] = regret

        scenario_rows.append(z)

summary = pd.DataFrame(summary_rows)

sensitivity = pd.DataFrame(
    sensitivity_rows
)

scenarios = pd.concat(
    scenario_rows,ignore_index=True
)

assert len(summary)==24
assert len(sensitivity)==21

print("\n===== METHOD COMPARISON =====")

print(
    summary.round(6).to_string(index=False)
)

print("\n===== ORACLE ADAPTIVITY GAP =====")

gaps = []

for name in sets:

    sub = summary[
        summary.uncertainty_set==name
    ].set_index("method")

    oracle_mean = sub.loc[
        "oracle_adaptive","mean_saving_pct"
    ]

    common_mean = sub.loc[
        "best_common_mean","mean_saving_pct"
    ]

    safe_mean = sub.loc[
        "best_safe_mean","mean_saving_pct"
    ]

    row = {
        "uncertainty_set":name,
        "oracle_mean_saving_pct":oracle_mean,
        "best_common_mean_saving_pct":common_mean,
        "best_safe_mean_saving_pct":safe_mean,
        "oracle_vs_common_gap_pp":
            oracle_mean-common_mean,
        "oracle_vs_safe_gap_pp":
            oracle_mean-safe_mean,
    }

    gaps.append(row)

gaps = pd.DataFrame(gaps)

assert gaps.oracle_vs_common_gap_pp.min()>-1e-8

print(gaps.round(6).to_string(index=False))

OUT = ROOT/"p47_oracle_v1"

OUT.mkdir(parents=True,exist_ok=False)

summary.to_csv(
    OUT/"method_summary.csv",index=False
)

sensitivity.to_csv(
    OUT/"strength_sensitivity.csv",index=False
)

scenarios.to_csv(
    OUT/"scenario_results.csv",index=False
)

gaps.to_csv(
    OUT/"oracle_gaps.csv",index=False
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "source_configurations":len(d),
        "unique_scenarios":len(wide),
        "uncertainty_sets":{
            k:len(v) for k,v in sets.items()
        },
        "beta_grid":betas,
        "uniform_reproduction":True,
        "oracle_regret_check":True,
        "evaluation":"retrospective oracle benchmark",
        "independent_validation":False,
    },indent=2)
)

print("\nALL P4.7-A CHECKS PASSED")
