from pathlib import Path
import json
import numpy as np
import pandas as pd

src = Path(
    "experiments/p4_inventory/p46_utility.py"
)

source = src.read_text()

anchor = "\nprofiles = {"

assert source.count(anchor)==1

prefix = source.split(anchor,1)[0]

ns = {}

exec(compile(prefix,str(src),"exec"),ns)

make_model = ns["make_model"]
assess = ns["assess"]
posterior = ns["posterior"]
utility = ns["true_utility"]

expit = ns["expit"]
brentq = ns["brentq"]

D,H,S = ns["D"],ns["H"],ns["S"]

# Audit raw versus standardized utility invariance.

raw_source = prefix[
    prefix.index("def true_utility("):
]

old = "return score.reshape(2,S)"

assert raw_source.count(old)==1

raw_source = raw_source.replace(
    old,
    "return benefit.reshape(2,S)",
    1,
)

raw_ns = ns.copy()

exec(raw_source,raw_ns)

raw_utility = raw_ns["true_utility"]

profiles = {
    "correct":(.75,1.5),
    "compressed":(.90,1.10),
    "regime_blind":(1.,1.),
    "reversed":(1.5,.75),
}

audit = []

for name,scales in profiles.items():

    for rho in [.9,.98]:

        audit.append({
            "profile":name,
            "rho":rho,
            "max_raw_difference":float(
                np.max(np.abs(
                    raw_utility(rho,scales)
                    -raw_utility(.5,scales)
                ))
            ),
            "max_standardized_difference":float(
                np.max(np.abs(
                    utility(rho,scales)
                    -utility(.5,scales)
                ))
            ),
        })

audit = pd.DataFrame(audit)

print("\n===== PERSISTENCE INVARIANCE AUDIT =====")

print(audit.to_string(index=False))

rows = []

for true_rho in [.9,.98]:

    model = make_model(true_rho,.25)

    fixed_cost,budget,_ = assess(
        model,np.full(D,.5)
    )

    true_post,mass = posterior(model)

    true_utility = utility(true_rho)

    observed_mass = mass.sum(axis=0)

    cases = []

    # Reproduce all P4.6-A posterior models.

    for arho in [.5,.9,.98]:

        for error in [.1,.25,.5,.75]:

            post,_ = posterior(
                make_model(arho,error)
            )

            score = np.sum(
                post*true_utility[:,None,:],
                axis=0,
            )

            cases.append((
                "posterior",
                arho,error,"correct",
                score,
            ))

    # P4.6-B: correct posterior,
    # altered utility profile.

    for profile,scales in profiles.items():

        if profile=="correct":
            continue

        score = np.sum(
            true_post
            *utility(true_rho,scales)[:,None,:],
            axis=0,
        )

        cases.append((
            "utility",
            true_rho,.25,profile,
            score,
        ))

    assert len(cases)==15

    for family,arho,error,profile,score in cases:

        for beta in [0.,.5,1.,2.,4.,8.,16.]:

            def make_policy(b):

                observed = expit(b+beta*score)

                return np.broadcast_to(
                    observed[None,:,:],
                    (2,H,S),
                ).reshape(-1)

            bound = (
                100.+beta*np.max(np.abs(score))
            )

            b = brentq(
                lambda x: assess(
                    model,make_policy(x)
                )[1]-budget,
                -bound,bound,
            )

            p = make_policy(b)

            cost,usage,occ = assess(model,p)

            assert abs(usage-budget)<1e-8

            if beta==0:

                np.testing.assert_allclose(
                    p,.5,atol=1e-8
                )

                assert np.isclose(
                    cost,fixed_cost,
                    atol=1e-6,
                )

            saving = (
                100*(fixed_cost-cost)/fixed_cost
            )

            # Dispersion under common reference
            # versus realized policy occupancy.

            observed = p[:H*S].reshape(H,S)

            ref_mean = float(
                np.sum(observed_mass*observed)
            )

            ref_sd = float(np.sqrt(
                np.sum(
                    observed_mass
                    *(observed-ref_mean)**2
                )
            ))

            real_mean = float(occ@p)

            real_sd = float(np.sqrt(
                occ@(p-real_mean)**2
            ))

            rows.append({
                "true_rho":true_rho,
                "family":family,
                "assumed_rho":arho,
                "assumed_error":error,
                "utility_profile":profile,
                "beta":beta,
                "fixed_cost":fixed_cost,
                "discounted_cost":cost,
                "saving_vs_fixed_pct":saving,
                "teacher_usage":usage,
                "target_usage":budget,
                "matching_error":abs(usage-budget),
                "reference_probability_sd":ref_sd,
                "realized_probability_sd":real_sd,
            })

        print(
            f"[PASS] rho={true_rho}, "
            f"family={family}, arho={arho}, "
            f"error={error}, profile={profile}",
            flush=True,
        )

results = pd.DataFrame(rows)

assert len(results)==210

# Reproduce P4.6-A and P4.6-B at beta=2.

a = pd.read_csv(
    "results/p4_inventory/"
    "p46_misspecification_v1/all_results.csv"
)

b = pd.read_csv(
    "results/p4_inventory/"
    "p46_utility_v1/all_results.csv"
)

check_a = results[
    (results.family=="posterior")
    & (results.beta==2)
].merge(
    a[[
        "true_rho","assumed_rho",
        "assumed_error","discounted_cost",
    ]],
    on=[
        "true_rho","assumed_rho",
        "assumed_error",
    ],
    suffixes=("","_ref"),
    validate="one_to_one",
)

assert len(check_a)==24

np.testing.assert_allclose(
    check_a.discounted_cost,
    check_a.discounted_cost_ref,
    atol=1e-5,rtol=1e-8,
)

check_b = results[
    (results.family=="utility")
    & (results.beta==2)
].merge(
    b[[
        "true_rho","assumed_rho",
        "utility_profile","discounted_cost",
    ]],
    on=[
        "true_rho","assumed_rho",
        "utility_profile",
    ],
    suffixes=("","_ref"),
    validate="one_to_one",
)

assert len(check_b)==6

np.testing.assert_allclose(
    check_b.discounted_cost,
    check_b.discounted_cost_ref,
    atol=1e-5,rtol=1e-8,
)

print("[PASS] P4.6-A/B reproduction")

# Correct-model slope sensitivity.

correct = results[
    (results.family=="posterior")
    & (results.true_rho==results.assumed_rho)
    & (results.assumed_error==.25)
]

print("\n===== CORRECT MODEL SLOPE SWEEP =====")

print(correct.pivot(
    index="true_rho",
    columns="beta",
    values="saving_vs_fixed_pct",
).round(6).to_string())

print("\n===== POSTERIOR SENSITIVITY =====")

print(
    results[
        results.family=="posterior"
    ].groupby([
        "assumed_error","beta"
    ]).saving_vs_fixed_pct.mean()
    .unstack().round(6).to_string()
)

print("\n===== UTILITY SENSITIVITY =====")

print(
    results[
        results.family=="utility"
    ].groupby([
        "utility_profile","beta"
    ]).saving_vs_fixed_pct.mean()
    .unstack().round(6).to_string()
)

keys = [
    "true_rho","family",
    "assumed_rho","assumed_error",
    "utility_profile",
]

best = results.loc[
    results.groupby(keys)
    .saving_vs_fixed_pct.idxmax()
]

# Exploratory best-in-grid comparison,
# not independently validated tuning.

correct_best = correct.groupby(
    "true_rho"
).saving_vs_fixed_pct.max()

best = best.copy()

best["correct_best_saving_pct"] = (
    best.true_rho.map(correct_best)
)

best["excess_over_correct_best_pp"] = (
    best.saving_vs_fixed_pct
    -best.correct_best_saving_pct
)

print("\n===== BEST SLOPE IN GRID =====")

print(best[[
    *keys,
    "beta",
    "saving_vs_fixed_pct",
    "excess_over_correct_best_pp",
]].round(6).to_string(index=False))

OUT = Path(
    "results/p4_inventory/p46_strength_v1"
)

OUT.mkdir(parents=True,exist_ok=False)

audit.to_csv(
    OUT/"invariance_audit.csv",index=False
)

results.to_csv(
    OUT/"all_results.csv",index=False
)

best.to_csv(
    OUT/"best_grid_strength.csv",index=False
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "beta_grid":[0,.5,1,2,4,8,16],
        "uniform_reproduction":True,
        "p46a_reproduction":True,
        "p46b_reproduction":True,
        "budget_matching":True,
        "max_matching_error":float(
            results.matching_error.max()
        ),
        "tuning":"exploratory evaluation grid",
    },indent=2)
)

print("\nALL P4.6-C CHECKS PASSED")
