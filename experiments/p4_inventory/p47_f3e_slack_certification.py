from pathlib import Path
from datetime import datetime
import os
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr

# ==========================================
# Reuse validated simulation infrastructure
# ==========================================

parent = Path(
    "experiments/p4_inventory/p47_joint_validation.py"
)

source = parent.read_text()

anchor = "\nfor i, (rho, arho, error) in enumerate(cases):"

assert source.count(anchor) == 1

base = {}

exec(
    compile(
        source.split(anchor, 1)[0],
        str(parent),
        "exec"
    ),
    base
)

for name in [
    "args", "OUT", "simulate", "calibrate",
    "flatten", "make_model", "assess",
    "posterior", "utility", "make_candidates",
    "D", "H", "S", "betas", "K",
    "confidence_bounds", "validation_statistics",
    "N_CAL", "N_VALS", "N_TEST", "REPS",
    "ALPHA", "TOL", "cases"
]:
    globals()[name] = base[name]

MODE = os.environ["P47_E_MODE"]

assert MODE in [
    "correct", "assumed", "noise05",
    "noise10", "shuffled"
]

assert OUT.resolve() == Path(
    os.environ["P47_E_OUT"]
).resolve()

# Include actual persistence misspecification
# in the smoke-test scenarios.

if args.smoke:
    cases = [
        (.9, .5, .25),
        (.9, .9, .75),
        (.98, .5, .75)
    ]

# Original rule uses 2*(K-1) tests.
# New rule adds one baseline usage LCB.
ALPHA_NEW = ALPHA / (2*(K-1) + 1)

METHODS = [
    "uniform",
    "original_joint",
    "matched_discrete",
    "slack_mixture"
]

rows = []
signal_rows = []
candidate_rows = []

# ==========================================
# Utility signals
# ==========================================

def estimated_utility(rho, arho, i, rep):

    u = np.asarray(utility(rho), dtype=float)

    rng = np.random.default_rng([
        476100, i, rep, int(not args.smoke)
    ])

    z = rng.standard_normal(u.shape)
    scale = u.std(axis=1, keepdims=True)

    if MODE == "correct":
        est = u.copy()

    elif MODE == "assumed":
        est = np.asarray(
            utility(arho), dtype=float
        )

    elif MODE == "noise05":
        est = u + .5*scale*z

    elif MODE == "noise10":
        est = u + scale*z

    else:
        est = u[:, rng.permutation(u.shape[-1])]

    assert est.shape == u.shape
    assert np.isfinite(est).all()

    return u, est

# ==========================================
# Maximum certified mixture fraction
# ==========================================

def certified_fraction(excess_ucb, baseline_lcb):

    excess_ucb = np.asarray(excess_ucb)

    gamma = np.zeros_like(
        excess_ucb, dtype=float
    )

    full = excess_ucb <= 0
    gamma[full] = 1.0

    headroom = TOL * max(
        float(baseline_lcb), 0.0
    )

    partial = ~full

    if headroom > 0:
        gamma[partial] = (
            headroom /
            (excess_ucb[partial] + headroom)
        )

    gamma[0] = 0.0

    return np.clip(gamma, 0, 1)

def choose_mixture(score, gamma):

    objective = gamma * score

    k = int(np.argmax(objective))

    if objective[k] <= 0:
        return 0, 0.0

    return k, float(gamma[k])

# ==========================================
# Validation-only policy selection
# ==========================================

def select_policies(cost, usage):

    original = validation_statistics(
        cost, usage
    )

    k_old = original["choices"]["joint"]

    gain = cost[[0]] - cost

    excess = (
        usage - (1+TOL)*usage[[0]]
    )

    gain_lcb, _ = confidence_bounds(
        gain, ALPHA_NEW
    )

    _, excess_ucb = confidence_bounds(
        excess, ALPHA_NEW
    )

    baseline_lcb, _ = confidence_bounds(
        usage[[0]], ALPHA_NEW
    )

    lower_usage = float(baseline_lcb[0])

    score = gain.mean(axis=1)

    # Matched discrete rule.
    discrete = (
        (gain_lcb > 0)
        & (excess_ucb <= 0)
    ).astype(float)

    discrete[0] = 0.0

    k_discrete, g_discrete = choose_mixture(
        score, discrete
    )

    # Continuous slack-aware mixture.
    gamma = certified_fraction(
        excess_ucb, lower_usage
    )

    gamma[gain_lcb <= 0] = 0.0

    k_mix, g_mix = choose_mixture(
        score, gamma
    )

    bound = (
        gamma*excess_ucb
        - (1-gamma)*TOL*lower_usage
    )

    active = gamma > 0

    assert np.all(
        bound[active] <= 1e-8
    )

    assert np.all(
        gamma[active]*gain_lcb[active] > 0
    )

    # Continuous search includes the matched
    # discrete feasible choices.
    assert (
        g_mix*score[k_mix] + 1e-10
        >= g_discrete*score[k_discrete]
    )

    decisions = {
        "uniform": (0, 0.0),
        "original_joint": (
            k_old, float(k_old != 0)
        ),
        "matched_discrete": (
            k_discrete, g_discrete
        ),
        "slack_mixture": (
            k_mix, g_mix
        )
    }

    return decisions, {
        "gain": score,
        "gain_lcb": gain_lcb,
        "excess_ucb": excess_ucb,
        "baseline_usage_lcb": lower_usage,
        "gamma": gamma,
        "mixture_excess_ucb": bound
    }

# ==========================================
# Main experiment
# ==========================================

for i, (rho, arho, error) in enumerate(cases):

    print(
        f"[SCENARIO] {i+1}/{len(cases)} "
        f"mode={MODE} rho={rho} "
        f"assumed={arho} error={error}",
        flush=True
    )

    nominal_model = make_model(arho, error)

    post, _ = posterior(nominal_model)

    _, nominal_budget, _ = assess(
        nominal_model, np.full(D, .5)
    )

    def rollout(probs, seed, n):
        return simulate(probs, rho, seed, n)

    for rep in range(REPS):

        u, est = estimated_utility(
            rho, arho, i, rep
        )

        true_score = np.sum(
            post*u[:, None, :], axis=0
        )

        score = np.sum(
            post*est[:, None, :], axis=0
        )

        signal_rows.append({
            "mode": MODE,
            "true_rho": rho,
            "assumed_rho": arho,
            "assumed_error": error,
            "replicate": rep,
            "utility_max_abs_difference":
                float(np.max(np.abs(est-u))),
            "score_max_abs_difference":
                float(np.max(
                    np.abs(score-true_score)
                )),
            "utility_rmse":
                float(np.sqrt(np.mean((est-u)**2))),
            "score_rmse":
                float(np.sqrt(np.mean(
                    (score-true_score)**2
                ))),
            "score_spearman":
                spearmanr(
                    score.ravel(),
                    true_score.ravel()
                )[0]
        })

        nominal = np.asarray(
            make_candidates(
                nominal_model,
                score,
                nominal_budget
            )
        )

        assert nominal.shape == (K,H,S)

        np.testing.assert_allclose(
            nominal[0], .5, atol=1e-8
        )

        # Fresh random streams, shared across
        # methods and utility modes.
        cal_seed = [
            476200, i, rep, int(not args.smoke)
        ]

        val_seed = [
            476300, i, rep, int(not args.smoke)
        ]

        test_seed = [
            476400, i, rep, int(not args.smoke)
        ]

        empirical, offsets, target, before, after = (
            calibrate(
                nominal, rollout,
                cal_seed, N_CAL
            )
        )

        assert np.all(after <= before + 1e-12)

        combined = np.concatenate(
            [nominal, empirical], axis=0
        )

        vc, vu = rollout(
            combined, val_seed, max(N_VALS)
        )

        np.testing.assert_allclose(vc[0], vc[K])
        np.testing.assert_allclose(vu[0], vu[K])

        decisions = []

        # All choices are frozen using validation
        # data before exact and test evaluation.

        for n in N_VALS:

            for family, start in [
                ("nominal", 0),
                ("empirical", K)
            ]:

                sl = slice(start, start+K)

                selected, diag = select_policies(
                    vc[sl, :n],
                    vu[sl, :n]
                )

                for method, (k, gamma) in selected.items():

                    decisions.append((
                        n, family, start,
                        method, k, gamma
                    ))

                for k in range(K):

                    candidate_rows.append({
                        "mode": MODE,
                        "true_rho": rho,
                        "assumed_rho": arho,
                        "assumed_error": error,
                        "replicate": rep,
                        "family": family,
                        "n_validation": n,
                        "beta": float(betas[k]),
                        "estimated_gain":
                            diag["gain"][k],
                        "gain_lcb":
                            diag["gain_lcb"][k],
                        "excess_ucb":
                            diag["excess_ucb"][k],
                        "baseline_usage_lcb":
                            diag["baseline_usage_lcb"],
                        "certified_gamma":
                            diag["gamma"][k],
                        "mixture_excess_ucb":
                            diag["mixture_excess_ucb"][k]
                    })

        # ======================================
        # Evaluation-only true model
        # ======================================

        true_model = make_model(rho, .25)

        fixed_cost, true_budget, _ = assess(
            true_model, np.full(D,.5)
        )

        exact = np.asarray([
            assess(true_model, flatten(p))[:2]
            for p in combined
        ])

        assert fixed_cost > 0
        assert true_budget > 0

        np.testing.assert_allclose(
            exact[[0,K],0],
            fixed_cost, rtol=1e-8, atol=1e-6
        )

        np.testing.assert_allclose(
            exact[[0,K],1],
            true_budget, rtol=1e-8, atol=1e-8
        )

        tc, tu = rollout(
            combined, test_seed, N_TEST
        )

        np.testing.assert_allclose(tc[0],tc[K])
        np.testing.assert_allclose(tu[0],tu[K])

        oracle = {}

        # Feasible discrete and continuous
        # oracle benchmarks, evaluation only.

        for family, start in [
            ("nominal",0),
            ("empirical",K)
        ]:

            x = exact[start:start+K]

            exact_gain = 100*(
                fixed_cost-x[:,0]
            )/fixed_cost

            excess = (
                x[:,1]-(1+TOL)*true_budget
            )

            true_gamma = certified_fraction(
                excess, true_budget
            )

            feasible = excess <= 1e-10
            feasible[0] = True

            oracle[family] = (
                float(np.max(
                    exact_gain[feasible]
                )),
                float(np.max(
                    true_gamma*exact_gain
                ))
            )

        # ======================================
        # Evaluate frozen selections
        # ======================================

        for n, family, start, method, k, gamma in decisions:

            j = start+k

            true_cost = (
                (1-gamma)*fixed_cost
                + gamma*exact[j,0]
            )

            true_usage = (
                (1-gamma)*true_budget
                + gamma*exact[j,1]
            )

            # Conditional expectation of the
            # episode-level randomized mixture.
            # No additional coin-flip noise.

            test_cost = (
                (1-gamma)*tc[start]
                + gamma*tc[j]
            )

            test_usage = (
                (1-gamma)*tu[start]
                + gamma*tu[j]
            )

            saving = 100*(
                fixed_cost-true_cost
            )/fixed_cost

            budget_error = 100*(
                true_usage-true_budget
            )/true_budget

            test_saving = 100*(
                tc[start].mean()-test_cost.mean()
            )/tc[start].mean()

            test_error = 100*(
                test_usage.mean()-tu[start].mean()
            )/tu[start].mean()

            discrete_oracle, mixture_oracle = (
                oracle[family]
            )

            rows.append({
                "mode": MODE,
                "true_rho": rho,
                "assumed_rho": arho,
                "assumed_error": error,
                "replicate": rep,
                "family": family,
                "n_validation": n,
                "method": method,
                "selected_beta": float(betas[k]),
                "gamma": gamma,
                "fallback": gamma == 0,
                "partial_mixture": 0 < gamma < 1,
                "true_saving_pct": saving,
                "test_saving_pct": test_saving,
                "true_budget_error_pct": budget_error,
                "test_budget_error_pct": test_error,
                "true_violation":
                    budget_error > 100*TOL+1e-6,
                "test_violation":
                    test_error > 100*TOL+1e-6,
                "true_harm": saving < -1e-8,
                "test_harm": test_saving < -1e-8,
                "discrete_oracle": discrete_oracle,
                "mixture_oracle": mixture_oracle,
                "mixture_oracle_gap":
                    mixture_oracle-saving
            })

        print(
            f"[PASS] mode={MODE} "
            f"scenario={i+1} rep={rep}",
            flush=True
        )

    pd.DataFrame(rows).to_csv(
        OUT/"partial_results.csv",
        index=False
    )

# ==========================================
# Final verification
# ==========================================

df = pd.DataFrame(rows)
signals = pd.DataFrame(signal_rows)
candidates = pd.DataFrame(candidate_rows)

groups = (
    len(cases)*REPS*2*len(N_VALS)
)

assert len(df) == groups*4
assert len(candidates) == groups*K
assert len(signals) == len(cases)*REPS

keys = [
    "true_rho", "assumed_rho",
    "assumed_error", "replicate",
    "family", "n_validation"
]

assert not df.duplicated(
    keys+["method"]
).any()

assert not candidates.duplicated(
    keys+["beta"]
).any()

assert df["gamma"].between(0,1).all()
assert np.isfinite(df["true_saving_pct"]).all()

uniform = df[df["method"]=="uniform"]

np.testing.assert_allclose(
    uniform["true_saving_pct"], 0,
    atol=1e-8
)

np.testing.assert_allclose(
    uniform["true_budget_error_pct"], 0,
    atol=1e-8
)

assert (
    df["mixture_oracle"]
    >= df["discrete_oracle"]-1e-7
).all()

summary = df.groupby([
    "mode","family","n_validation","method"
]).agg(
    evaluations=("gamma","size"),
    true_saving=("true_saving_pct","mean"),
    test_saving=("test_saving_pct","mean"),
    mean_gamma=("gamma","mean"),
    partial_rate=("partial_mixture","mean"),
    fallback_rate=("fallback","mean"),
    violation_rate=("true_violation","mean"),
    harm_rate=("true_harm","mean"),
    test_violation_rate=("test_violation","mean"),
    test_harm_rate=("test_harm","mean"),
    discrete_oracle=("discrete_oracle","mean"),
    mixture_oracle=("mixture_oracle","mean"),
    oracle_gap=("mixture_oracle_gap","mean")
).reset_index()

wide = df.pivot(
    index=keys,
    columns="method",
    values="true_saving_pct"
).reset_index()

wide["mixture_vs_original"] = (
    wide["slack_mixture"]
    - wide["original_joint"]
)

wide["mixture_vs_matched_discrete"] = (
    wide["slack_mixture"]
    - wide["matched_discrete"]
)

paired = wide.groupby([
    "family","n_validation"
])[[
    "mixture_vs_original",
    "mixture_vs_matched_discrete"
]].mean().reset_index()

df.to_csv(
    OUT/"selection_results.csv",
    index=False
)

signals.to_csv(
    OUT/"signal_diagnostics.csv",
    index=False
)

candidates.to_csv(
    OUT/"candidate_diagnostics.csv",
    index=False
)

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

wide.to_csv(
    OUT/"paired_gains.csv",
    index=False
)

paired.to_csv(
    OUT/"paired_summary.csv",
    index=False
)

metadata = {
    "experiment_id": "P4.7-F3-E",
    "title": "Slack-Aware Certification",
    "date": datetime.now().isoformat(),
    "mode": MODE,
    "smoke": args.smoke,
    "scenarios": len(cases),
    "replicates": REPS,
    "validation_sizes": N_VALS,
    "selection_records": len(df),
    "candidate_records": len(candidates),
    "budget_tolerance": TOL,
    "alpha_family": ALPHA,
    "alpha_per_new_check": ALPHA_NEW,
    "mixture_level": "trajectory",
    "fresh_utility_noise_per_replicate": True,
    "selection_before_test": True,
    "oracle_evaluation_only": True,
    "test_mixture_evaluated_in_expectation": True,
    "finite_sample_safety_guaranteed": False,
    "source_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "parent_sha256": hashlib.sha256(
        parent.read_bytes()
    ).hexdigest()
}

(OUT/"DONE.json").write_text(
    json.dumps(metadata,indent=2)
)

print("\n===== SLACK CERTIFICATION SUMMARY =====")
print(summary.round(6).to_string(index=False))

print("\n===== PAIRED GAINS =====")
print(paired.round(6).to_string(index=False))

print("\nALL P4.7-F3-E CHECKS PASSED")
