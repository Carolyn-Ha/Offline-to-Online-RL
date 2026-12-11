from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.stats import t

ROOT = Path("results/p4_inventory")
OUT = ROOT/"p47_outcome_v1"

assert not OUT.exists()

src = Path(
    "experiments/p4_inventory/p46_utility.py"
)

source = src.read_text()
anchor = "\nprofiles = {"

assert source.count(anchor)==1

ns = {}

exec(
    compile(
        source.split(anchor,1)[0],
        str(src),"exec"
    ),
    ns,
)

make_model = ns["make_model"]
assess = ns["assess"]
posterior = ns["posterior"]
utility = ns["true_utility"]
expit = ns["expit"]
brentq = ns["brentq"]

S,H,D = ns["S"],ns["H"],ns["D"]

gamma = ns["gamma"]
demand = np.asarray(
    ns["demand"],dtype=int
)

base = ns["ctx"]["ns"]

C = float(base["C"])
HC = float(base["H"])
P = float(base["P"])
CAP = int(base["CAP"])

actions = np.asarray(
    base["actions"],dtype=int
)

teacher = ns["teacher"]
student = ns["student"]

np.testing.assert_allclose(
    teacher.max(axis=1),1.
)

np.testing.assert_allclose(
    student.max(axis=1),1.
)

teacher_order = actions[
    teacher.argmax(axis=1)
]

student_order = actions[
    student.argmax(axis=1)
]

betas = np.array([
    0.,.5,1.,2.,4.,8.,16.
])

sample_sizes = [32,128,512]
N = max(sample_sizes)
K = len(betas)

# Truncate discounted trajectories when
# the remaining discount factor is tiny.

T = int(np.ceil(
    np.log(1e-6)/np.log(gamma)
))

profiles = {
    "compressed":(.90,1.10),
    "regime_blind":(1.,1.),
    "reversed":(1.5,.75),
}

keys = [
    "true_rho",
    "family",
    "assumed_rho",
    "assumed_error",
    "utility_profile",
]

ensemble = pd.read_csv(
    ROOT/"p47_ensemble_v1/all_results.csv"
)

agreement = ensemble[
    ensemble.ensemble=="local"
][keys+["mean_pairwise_corr"]]

assert len(agreement)==30

agreement = agreement.set_index(keys)


def make_candidates(model,score,budget):

    probabilities = []

    for beta in betas:

        def make_policy(b):

            p = expit(b+beta*score)

            return np.broadcast_to(
                p[None,:,:],
                (2,H,S),
            ).reshape(-1)

        bound = (
            100.+beta*np.max(
                np.abs(score)
            )
        )

        b = brentq(
            lambda b: assess(
                model,make_policy(b)
            )[1]-budget,
            -bound,bound,
        )

        p = make_policy(b)

        assert abs(
            assess(model,p)[1]-budget
        )<1e-8

        probabilities.append(
            p[:H*S].reshape(H,S)
        )

    probabilities = np.asarray(
        probabilities
    )

    np.testing.assert_allclose(
        probabilities[0],.5,
        atol=1e-8
    )

    return probabilities


def simulate_validation(probs,rho):

    # Shared exogenous random numbers
    # for paired candidate comparisons.

    rng = np.random.default_rng(
        471000+int(round(rho*100))
    )

    z = rng.integers(0,2,size=N)

    history = np.zeros(N,dtype=int)

    # Initialize stationary regime histories.

    for j in range(
        int(np.log2(H))
    ):

        if j>0:
            z ^= (
                rng.random(N)>rho
            ).astype(int)

        y = z ^ (
            rng.random(N)<.25
        ).astype(int)

        history = (
            (history<<1)|y
        )%H

    inventory = np.zeros(
        (K,N),dtype=int
    )

    costs = np.zeros((K,N))
    usage = np.zeros((K,N))

    arm = np.arange(K)[:,None]

    discount = 1.

    for step in range(T):

        p = probs[
            arm,
            history[None,:],
            inventory,
        ]

        take_teacher = (
            rng.random(N)[None,:]<p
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
                0,len(demand),size=N
            )
        ]

        scale = np.where(
            z==0,.75,1.5
        )

        actual_demand = np.floor(
            sampled*scale+.5
        ).astype(int)

        remaining = np.maximum(
            available-actual_demand,
            0,
        )

        shortage = np.maximum(
            actual_demand-available,
            0,
        )

        reward_cost = (
            C*order
            + HC*remaining
            + P*shortage
        )

        costs += discount*reward_cost

        usage += (
            discount
            * take_teacher
            * (aT!=aS)
        )

        inventory = remaining

        z ^= (
            rng.random(N)>rho
        ).astype(int)

        y = z ^ (
            rng.random(N)<.25
        ).astype(int)

        history = (
            (history<<1)|y
        )%H

        discount *= gamma

    return costs,usage*(1-gamma)


selected = []
diagnostics = []
raw_costs = []

print("Validation horizon:",T)
print("Episodes per scenario:",N)

for true_rho in [.9,.98]:

    model = make_model(
        true_rho,.25
    )

    # Keep oracle usage calibration
    # for this controlled experiment.

    _,budget,_ = assess(
        model,np.full(D,.5)
    )

    true_post,_ = posterior(model)

    true_u = utility(true_rho)

    cases = []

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
                "posterior",
                arho,error,"correct",
                score,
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
            "utility",
            true_rho,.25,profile,
            score,
        ))

    assert len(cases)==15

    for family,arho,error,profile,score in cases:

        case = {
            "true_rho":true_rho,
            "family":family,
            "assumed_rho":arho,
            "assumed_error":error,
            "utility_profile":profile,
        }

        case_key = tuple(
            case[k] for k in keys
        )

        agreement_score = float(
            agreement.loc[
                case_key,
                "mean_pairwise_corr"
            ]
        )

        probs = make_candidates(
            model,score,budget
        )

        costs,usage = simulate_validation(
            probs,true_rho
        )

        assert costs.shape==(K,N)

        raw_costs.append(costs)

        gains = costs[[0]]-costs

        for n in sample_sizes:

            g = gains[:,:n]

            means = g.mean(axis=1)

            se = (
                g.std(axis=1,ddof=1)
                /np.sqrt(n)
            )

            # One-sided Bonferroni-adjusted
            # paired t lower bounds.

            critical = t.ppf(
                1-.05/(K-1),
                df=n-1,
            )

            lcb = means-critical*se

            lcb[0] = 0.

            methods = {
                "uniform":0,
                "fixed_beta2":3,
                "strong_beta16":6,

                "ensemble_gate":
                    6 if (
                        np.isfinite(
                            agreement_score
                        )
                        and agreement_score>=.8
                    ) else 0,

                "empirical_best":
                    int(np.argmax(means)),

                "outcome_validated":
                    int(np.argmax(lcb)),
            }

            for k,beta in enumerate(betas):

                diagnostics.append({
                    **case,
                    "n_validation":n,
                    "beta":beta,
                    "estimated_cost_gain":
                        means[k],
                    "paired_se":se[k],
                    "lcb_cost_gain":lcb[k],
                    "validation_usage":
                        usage[k,:n].mean(),
                    "target_usage":budget,
                })

            for method,k in methods.items():

                selected.append({
                    **case,
                    "n_validation":n,
                    "method":method,
                    "selected_beta":
                        betas[k],
                    "validation_gain":
                        means[k],
                    "validation_lcb":
                        lcb[k],
                })

        print(
            f"[PASS] rho={true_rho}, "
            f"arho={arho}, error={error}, "
            f"profile={profile}",
            flush=True,
        )

selection = pd.DataFrame(selected)

assert len(selection)==30*3*6

assert len(diagnostics)==30*3*7

print(
    "[PASS] Candidate selection completed "
    "before loading exact outcome table"
)

# Load exact evaluation outcomes ONLY AFTER
# the selection decisions have been made.

exact = pd.read_csv(
    ROOT/"p46_strength_v1/all_results.csv"
)

assert len(exact)==210

assert not exact.duplicated(
    keys+["beta"]
).any()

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
    oracle,
    on=keys,
    validate="many_to_one",
)

assert len(evaluation)==540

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

summary = evaluation.groupby([
    "n_validation",
    "method",
]).agg(
    mean_saving_pct=(
        "saving_vs_fixed_pct","mean"
    ),
    worst_saving_pct=(
        "saving_vs_fixed_pct","min"
    ),
    negative_count=(
        "harmful","sum"
    ),
    adaptive_count=(
        "adaptive","sum"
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

# Check Monte Carlo gains against
# their exact expectations.

diagnostics = pd.DataFrame(
    diagnostics
)

diag = diagnostics.merge(
    exact[keys+[
        "beta",
        "fixed_cost",
        "discounted_cost",
    ]],
    on=keys+["beta"],
    validate="many_to_one",
)

diag["exact_cost_gain"] = (
    diag.fixed_cost
    -diag.discounted_cost
)

diag["mc_error"] = (
    diag.estimated_cost_gain
    -diag.exact_cost_gain
)

print("\n===== METHOD COMPARISON =====")

print(
    summary.round(6).to_string()
)

print("\n===== OUTCOME-VALIDATED SELECTION =====")

print(
    evaluation[
        (evaluation.method==
            "outcome_validated")
        & (evaluation.n_validation==512)
    ][keys+[
        "selected_beta",
        "validation_lcb",
        "saving_vs_fixed_pct",
    ]].round(6).to_string(index=False)
)

print("\n===== MONTE CARLO DIAGNOSTICS =====")

print(
    diag.groupby(
        "n_validation"
    ).mc_error.agg([
        "mean","std","min","max"
    ]).round(6).to_string()
)

print(
    "\nOracle mean savings:",
    oracle.oracle_saving_pct.mean()
)

OUT.mkdir(
    parents=True,exist_ok=False
)

selection.to_csv(
    OUT/"selection.csv",
    index=False,
)

evaluation.to_csv(
    OUT/"evaluation.csv",
    index=False,
)

summary.to_csv(
    OUT/"summary.csv"
)

diag.to_csv(
    OUT/"validation_diagnostics.csv",
    index=False,
)

np.savez_compressed(
    OUT/"validation_costs.npz",
    costs=np.stack(raw_costs),
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "scenarios":30,
        "validation_sample_sizes":
            sample_sizes,
        "validation_horizon":T,
        "candidate_betas":
            betas.tolist(),
        "selection_before_exact_evaluation":
            True,
        "oracle_budget_calibration":
            True,
        "independent_sku_validation":
            False,
        "confidence_method":
            "paired t LCB, Bonferroni",
        "evaluation_rows":
            len(evaluation),
    },indent=2)
)

print("\nALL P4.7-C1 CHECKS PASSED")
