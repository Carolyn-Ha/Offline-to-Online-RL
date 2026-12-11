from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.stats import t

ROOT = Path("results/p4_inventory")
OUT = ROOT/"p47_repeated_validation_v1"

assert not OUT.exists()

src = Path(
    "experiments/p4_inventory/p47_outcome.py"
)

source = src.read_text()

anchor = "\nselected = []"

assert source.count(anchor)==1

prefix = source.split(anchor,1)[0]

# The original experiment already exists.
# Reuse functions without its output guard.

old = "assert not OUT.exists()"

assert prefix.count(old)==1

prefix = prefix.replace(
    old,"# Original output guard removed",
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
K,T = ns["K"],ns["T"]

gamma = ns["gamma"]
demand = ns["demand"]

C,HC,P = ns["C"],ns["HC"],ns["P"]
CAP = ns["CAP"]

teacher_order = ns["teacher_order"]
student_order = ns["student_order"]

betas = ns["betas"]
keys = ns["keys"]
profiles = ns["profiles"]

N = 512
REPS = 10

sample_sizes = [8,32,128,512]


def simulate(probs,rho,seed,paired):

    rng = np.random.default_rng(seed)

    shape = (1 if paired else K,N)

    z = rng.integers(
        0,2,size=shape
    )

    history = np.zeros(
        shape,dtype=int
    )

    for j in range(int(np.log2(H))):

        if j>0:
            z ^= (
                rng.random(shape)>rho
            ).astype(int)

        y = z ^ (
            rng.random(shape)<.25
        ).astype(int)

        history = (
            (history<<1)|y
        )%H

    inventory = np.zeros(
        (K,N),dtype=int
    )

    costs = np.zeros((K,N))

    arm = np.arange(K)[:,None]

    discount = 1.

    for step in range(T):

        p = probs[
            arm,history,inventory
        ]

        take_teacher = (
            rng.random(shape)<p
        )

        aT = teacher_order[inventory]
        aS = student_order[inventory]

        order = np.where(
            take_teacher,aT,aS
        )

        available = inventory+order

        assert available.max()<=CAP

        sampled = demand[
            rng.integers(
                0,len(demand),
                size=shape,
            )
        ]

        scale = np.where(
            z==0,.75,1.5
        )

        actual_demand = np.floor(
            sampled*scale+.5
        ).astype(int)

        remaining = np.maximum(
            available-actual_demand,0
        )

        shortage = np.maximum(
            actual_demand-available,0
        )

        costs += discount*(
            C*order
            + HC*remaining
            + P*shortage
        )

        inventory = remaining

        z ^= (
            rng.random(shape)>rho
        ).astype(int)

        y = z ^ (
            rng.random(shape)<.25
        ).astype(int)

        history = (
            (history<<1)|y
        )%H

        discount *= gamma

    assert np.isfinite(costs).all()

    return costs


# Build candidates before validation.

cases = []

for true_rho in [.9,.98]:

    model = make_model(
        true_rho,.25
    )

    _,budget,_ = assess(
        model,np.full(D,.5)
    )

    true_post,_ = posterior(model)

    true_u = utility(true_rho)

    for arho in [.5,.9,.98]:

        for error in [.1,.25,.5,.75]:

            post,_ = posterior(
                make_model(arho,error)
            )

            score = np.sum(
                post*true_u[:,None,:],
                axis=0,
            )

            cases.append((
                {
                    "true_rho":true_rho,
                    "family":"posterior",
                    "assumed_rho":arho,
                    "assumed_error":error,
                    "utility_profile":"correct",
                },
                make_candidates(
                    model,score,budget
                ),
            ))

    for profile,scales in profiles.items():

        score = np.sum(
            true_post
            *utility(
                true_rho,scales
            )[:,None,:],
            axis=0,
        )

        cases.append((
            {
                "true_rho":true_rho,
                "family":"utility",
                "assumed_rho":true_rho,
                "assumed_error":.25,
                "utility_profile":profile,
            },
            make_candidates(
                model,score,budget
            ),
        ))

assert len(cases)==30


# Validate the new paired simulator against
# the saved P4.7-C1 trajectories.

original = np.load(
    ROOT/"p47_outcome_v1/"
    "validation_costs.npz"
)["costs"]

first_case,first_probs = cases[0]

check = simulate(
    first_probs,
    first_case["true_rho"],
    seed=471090,
    paired=True,
)

np.testing.assert_allclose(
    check,original[0],
    atol=1e-8,rtol=1e-10,
)

print(
    "[PASS] Original paired simulator reproduced"
)

OUT.mkdir(parents=True,exist_ok=False)

all_rows = []

for i,(case,probs) in enumerate(cases):

    rows = []

    for rep in range(REPS):

        for mode,paired in [
            ("paired_crn",True),
            ("independent",False),
        ]:

            seed = np.random.SeedSequence([
                472000,
                i,
                rep,
                int(paired),
            ])

            costs = simulate(
                probs,
                case["true_rho"],
                seed,
                paired,
            )

            gains = costs[[0]]-costs

            for n in sample_sizes:

                g = gains[:,:n]

                means = g.mean(axis=1)

                se = (
                    g.std(axis=1,ddof=1)
                    /np.sqrt(n)
                )

                critical = t.ppf(
                    1-.05/(K-1),
                    df=n-1,
                )

                lcb = means-critical*se

                lcb[0] = 0.

                selections = {
                    "empirical_best":
                        int(np.argmax(means)),

                    "outcome_validated":
                        int(np.argmax(lcb)),
                }

                for method,k in selections.items():

                    rows.append({
                        **case,
                        "replicate":rep,
                        "sampling":mode,
                        "n_validation":n,
                        "method":method,
                        "selected_beta":betas[k],
                        "validation_gain":means[k],
                        "validation_lcb":lcb[k],
                        "selected_se":se[k],
                    })

    part = pd.DataFrame(rows)

    assert len(part)==(
        REPS*2*len(sample_sizes)*2
    )

    part.to_csv(
        OUT/f"scenario_{i:02d}.csv",
        index=False,
    )

    all_rows.extend(rows)

    print(
        f"[PASS] Scenario {i+1}/30, "
        f"rows={len(part)}",
        flush=True,
    )

selection = pd.DataFrame(all_rows)

assert len(selection)==4800

selection.to_csv(
    OUT/"selection.csv",
    index=False,
)

print(
    "[PASS] All selections completed "
    "before exact outcome evaluation"
)

# Exact evaluation-only table.

exact = pd.read_csv(
    ROOT/"p46_strength_v1/all_results.csv"
)

assert len(exact)==210

oracle = exact.groupby(
    keys,as_index=False
).saving_vs_fixed_pct.max()

oracle = oracle.rename(columns={
    "saving_vs_fixed_pct":
        "oracle_saving_pct"
})

evaluation = selection.merge(
    exact[keys+[
        "beta",
        "saving_vs_fixed_pct",
    ]],
    left_on=keys+["selected_beta"],
    right_on=keys+["beta"],
    validate="many_to_one",
)

evaluation = evaluation.merge(
    oracle,on=keys,
    validate="many_to_one",
)

assert len(evaluation)==4800

evaluation["regret_pp"] = (
    evaluation.oracle_saving_pct
    -evaluation.saving_vs_fixed_pct
)

assert evaluation.regret_pp.min()>-1e-8

evaluation["harmful"] = (
    evaluation.saving_vs_fixed_pct
    <-1e-8
)

evaluation["adaptive"] = (
    evaluation.selected_beta>0
)

evaluation["oracle_optimal"] = (
    evaluation.regret_pp<1e-8
)

group = [
    "sampling",
    "n_validation",
    "method",
]

summary = evaluation.groupby(group).agg(
    mean_saving_pct=(
        "saving_vs_fixed_pct","mean"
    ),
    worst_saving_pct=(
        "saving_vs_fixed_pct","min"
    ),
    harmful_count=(
        "harmful","sum"
    ),
    harmful_rate=(
        "harmful","mean"
    ),
    adaptive_rate=(
        "adaptive","mean"
    ),
    oracle_optimal_rate=(
        "oracle_optimal","mean"
    ),
    mean_regret_pp=(
        "regret_pp","mean"
    ),
    worst_regret_pp=(
        "regret_pp","max"
    ),
    mean_selected_beta=(
        "selected_beta","mean"
    ),
)

summary["oracle_recovery_pct"] = (
    100*summary.mean_saving_pct
    /oracle.oracle_saving_pct.mean()
)

replicate = evaluation.groupby(
    group+["replicate"]
).agg(
    mean_saving_pct=(
        "saving_vs_fixed_pct","mean"
    ),
    harmful_count=(
        "harmful","sum"
    ),
    mean_regret_pp=(
        "regret_pp","mean"
    ),
).reset_index()

stability = replicate.groupby(
    group
).agg(
    saving_sd=(
        "mean_saving_pct","std"
    ),
    minimum_replicate_saving=(
        "mean_saving_pct","min"
    ),
    max_harmful_count=(
        "harmful_count","max"
    ),
)

print("\n===== REPEATED VALIDATION =====")

print(summary.round(6).to_string())

print("\n===== REPLICATE STABILITY =====")

print(stability.round(6).to_string())

evaluation.to_csv(
    OUT/"evaluation.csv",
    index=False,
)

summary.to_csv(
    OUT/"summary.csv"
)

replicate.to_csv(
    OUT/"replicate_summary.csv",
    index=False,
)

stability.to_csv(
    OUT/"stability.csv"
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "scenarios":30,
        "replicates":REPS,
        "sample_sizes":sample_sizes,
        "sampling_modes":[
            "paired_crn",
            "independent",
        ],
        "evaluation_rows":len(evaluation),
        "original_simulator_reproduction":True,
        "oracle_budget_calibration":True,
        "independent_sku_validation":False,
    },indent=2)
)

print(
    "\nALL P4.7-C2 CHECKS PASSED"
)
