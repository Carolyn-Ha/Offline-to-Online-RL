from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/p4_inventory")
OUT = ROOT/"p47_budget_audit_v1"

assert not OUT.exists()

src = Path(
    "experiments/p4_inventory/p47_outcome.py"
)

source = src.read_text()
anchor = "\nselected = []"

assert source.count(anchor)==1

prefix = source.split(anchor,1)[0]

old = "assert not OUT.exists()"

assert prefix.count(old)==1

prefix = prefix.replace(
    old,
    "# Reusing original functions",
    1,
)

ns = {}

exec(
    compile(prefix,str(src),"exec"),
    ns,
)

make_model = ns["make_model"]
assess = ns["assess"]
posterior = ns["posterior"]
utility = ns["utility"]
make_candidates = ns["make_candidates"]

D,H,S = ns["D"],ns["H"],ns["S"]
betas = ns["betas"]
keys = ns["keys"]

def flatten(p):

    assert p.shape==(H,S)

    return np.broadcast_to(
        p[None,:,:],
        (2,H,S),
    ).reshape(-1)

rows = []

for true_rho in [.9,.98]:

    true_model = make_model(
        true_rho,.25
    )

    fixed_cost,true_budget,_ = assess(
        true_model,
        np.full(D,.5),
    )

    true_u = utility(true_rho)

    for arho in [.5,.9,.98]:

        for error in [.1,.25,.5,.75]:

            nominal_model = make_model(
                arho,error
            )

            _,nominal_budget,_ = assess(
                nominal_model,
                np.full(D,.5),
            )

            post,_ = posterior(
                nominal_model
            )

            score = np.sum(
                post*true_u[:,None,:],
                axis=0,
            )

            oracle_probs = make_candidates(
                true_model,
                score,
                true_budget,
            )

            nominal_probs = make_candidates(
                nominal_model,
                score,
                nominal_budget,
            )

            for k,beta in enumerate(betas):

                p_oracle = flatten(
                    oracle_probs[k]
                )

                p_nominal = flatten(
                    nominal_probs[k]
                )

                oc,ou,_ = assess(
                    true_model,p_oracle
                )

                nc,nu,_ = assess(
                    true_model,p_nominal
                )

                _,predicted_usage,_ = assess(
                    nominal_model,p_nominal
                )

                assert abs(
                    ou-true_budget
                )<1e-8

                assert abs(
                    predicted_usage
                    -nominal_budget
                )<1e-8

                if beta==0:

                    np.testing.assert_allclose(
                        p_oracle,.5,
                        atol=1e-8,
                    )

                    np.testing.assert_allclose(
                        p_nominal,.5,
                        atol=1e-8,
                    )

                    assert abs(
                        nc-fixed_cost
                    )<1e-6

                rows.append({
                    "true_rho":true_rho,
                    "family":"posterior",
                    "assumed_rho":arho,
                    "assumed_error":error,
                    "utility_profile":"correct",
                    "beta":float(beta),

                    "fixed_cost":fixed_cost,

                    "true_budget":true_budget,

                    "nominal_budget":
                        nominal_budget,

                    "oracle_cost":oc,

                    "nominal_calibrated_cost":
                        nc,

                    "oracle_usage":ou,

                    "nominal_calibrated_true_usage":
                        nu,

                    "nominal_predicted_usage":
                        predicted_usage,

                    "true_usage_error":
                        nu-true_budget,

                    "relative_usage_error_pct":
                        100*(nu-true_budget)
                        /true_budget,

                    "oracle_saving_pct":
                        100*(fixed_cost-oc)
                        /fixed_cost,

                    "nominal_saving_pct":
                        100*(fixed_cost-nc)
                        /fixed_cost,

                    "max_probability_difference":
                        np.max(np.abs(
                            p_oracle-p_nominal
                        )),
                })

            print(
                f"[PASS] true_rho={true_rho}, "
                f"arho={arho}, error={error}",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results)==168

assert not results.duplicated(
    keys+["beta"]
).any()

# Reproduce the previous oracle-calibrated
# evaluation before interpreting new results.

old = pd.read_csv(
    ROOT/"p46_strength_v1/all_results.csv"
)

old = old[old.family=="posterior"]

assert len(old)==168

check = results.merge(
    old[keys+[
        "beta",
        "discounted_cost",
        "saving_vs_fixed_pct",
    ]],
    on=keys+["beta"],
    validate="one_to_one",
)

assert len(check)==168

np.testing.assert_allclose(
    check.oracle_cost,
    check.discounted_cost,
    atol=1e-6,
    rtol=1e-9,
)

np.testing.assert_allclose(
    check.oracle_saving_pct,
    check.saving_vs_fixed_pct,
    atol=1e-7,
    rtol=1e-9,
)

print(
    "[PASS] All original oracle-calibrated "
    "candidate values reproduced"
)

# Correct nominal model must reproduce
# the original calibrated policies.

correct = results[
    (results.true_rho==
        results.assumed_rho)
    & (results.assumed_error==.25)
]

assert len(correct)==14

assert (
    correct.max_probability_difference.max()
    <1e-8
)

assert (
    correct.true_usage_error.abs().max()
    <1e-8
)

results["absolute_usage_error"] = (
    results.true_usage_error.abs()
)

results["absolute_relative_usage_error_pct"] = (
    results.relative_usage_error_pct.abs()
)

results["saving_difference_pp"] = (
    results.nominal_saving_pct
    -results.oracle_saving_pct
)

results["budget_exceeded"] = (
    results.true_usage_error>1e-8
)

results["harmful_nominal"] = (
    results.nominal_saving_pct<-1e-8
)

summary = results.groupby(
    "beta"
).agg(
    oracle_mean_saving_pct=(
        "oracle_saving_pct","mean"
    ),
    nominal_mean_saving_pct=(
        "nominal_saving_pct","mean"
    ),
    mean_relative_usage_error_pct=(
        "relative_usage_error_pct","mean"
    ),
    mean_absolute_relative_usage_error_pct=(
        "absolute_relative_usage_error_pct",
        "mean"
    ),
    max_absolute_relative_usage_error_pct=(
        "absolute_relative_usage_error_pct",
        "max"
    ),
    budget_exceeded_count=(
        "budget_exceeded","sum"
    ),
    harmful_nominal_count=(
        "harmful_nominal","sum"
    ),
)

sensitivity = results.groupby([
    "assumed_rho",
    "assumed_error",
    "beta",
]).agg(
    mean_relative_usage_error_pct=(
        "relative_usage_error_pct","mean"
    ),
    max_absolute_relative_usage_error_pct=(
        "absolute_relative_usage_error_pct",
        "max"
    ),
    mean_saving_difference_pp=(
        "saving_difference_pp","mean"
    ),
).reset_index()

print("\n===== BUDGET CALIBRATION SUMMARY =====")

print(
    summary.round(6).to_string()
)

print("\n===== STRONG GUIDANCE: BETA=16 =====")

print(
    results[
        results.beta==16
    ][[
        "true_rho",
        "assumed_rho",
        "assumed_error",
        "true_budget",
        "nominal_budget",
        "relative_usage_error_pct",
        "oracle_saving_pct",
        "nominal_saving_pct",
        "saving_difference_pp",
    ]].round(6).to_string(index=False)
)

print("\n===== WORST BUDGET MISMATCHES =====")

print(
    results.nlargest(
        10,
        "absolute_relative_usage_error_pct",
    )[[
        "true_rho",
        "assumed_rho",
        "assumed_error",
        "beta",
        "relative_usage_error_pct",
        "saving_difference_pp",
    ]].round(6).to_string(index=False)
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",
    index=False,
)

summary.to_csv(
    OUT/"summary.csv"
)

sensitivity.to_csv(
    OUT/"sensitivity.csv",
    index=False,
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "scenarios":24,
        "candidate_evaluations":len(results),
        "oracle_reproduction":True,
        "correct_model_reproduction":True,
        "nominal_budget_matching":True,
        "true_budget_matching_guaranteed":False,
        "utility_held_correct":True,
        "independent_validation":False,
        "empirical_calibration_implemented":False,
    },indent=2)
)

print(
    "\nALL P4.7-F1 CHECKS PASSED"
)
