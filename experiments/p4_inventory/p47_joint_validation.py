from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

# ==========================================
# Reuse the validated F2 simulator and
# calibration functions, without running F2.
# ==========================================

src = Path(
    "experiments/p4_inventory/"
    "p47_empirical_calibration.py"
)

source = src.read_text()

anchor = "# Evaluation-only benchmark from P4.7-F1."

assert source.count(anchor) == 1

prefix = source.split(anchor, 1)[0]

base = {}
exec(compile(prefix, str(src), "exec"), base)

args = base["args"]
ROOT = base["ROOT"]
OUT = base["OUT"]

simulate = base["simulate"]
calibrate = base["calibrate"]
flatten = base["flatten"]

make_model = base["make_model"]
assess = base["assess"]
posterior = base["posterior"]
utility = base["utility"]
make_candidates = base["make_candidates"]

D = base["D"]
H = base["H"]
S = base["S"]

betas = np.asarray(base["betas"])
K = len(betas)

assert K == 7
assert betas[0] == 0

# ==========================================
# Fixed experimental configuration
# ==========================================

N_CAL = 512
N_VALS = [128] if args.smoke else [128, 512, 2048]
N_TEST = 512 if args.smoke else 2048
REPS = 1 if args.smoke else 3

ALPHA = 0.05
TOL = 0.01

# Two one-sided checks for K-1 nonuniform
# candidates, within each candidate family.
ALPHA_PER_CHECK = ALPHA / (2 * (K - 1))

cases = [
    (rho, arho, error)
    for rho in [.9, .98]
    for arho in [.5, .9, .98]
    for error in [.1, .25, .5, .75]
]

if args.smoke:
    cases = [
        (.9, .9, .25),
        (.9, .9, .75),
        (.98, .98, .75),
    ]

assert not OUT.exists()
OUT.mkdir(parents=True, exist_ok=False)

selection_rows = []
candidate_rows = []

def confidence_bounds(x, alpha):

    n = x.shape[1]
    assert n >= 2

    mu = x.mean(axis=1)
    se = x.std(axis=1, ddof=1) / np.sqrt(n)

    critical = t.ppf(1 - alpha, df=n - 1)

    return (
        mu - critical * se,
        mu + critical * se
    )

def choose(score, eligible):

    score = np.asarray(score)
    eligible = np.asarray(eligible).copy()

    eligible[0] = True

    return int(
        np.argmax(
            np.where(eligible, score, -np.inf)
        )
    )

def validation_statistics(cost, usage):

    # Positive means lower cost than uniform.
    gain = cost[[0]] - cost

    # Negative means within the budget tolerance.
    excess = usage - (1 + TOL) * usage[[0]]

    gain_lcb, _ = confidence_bounds(
        gain, ALPHA_PER_CHECK
    )

    _, excess_ucb = confidence_bounds(
        excess, ALPHA_PER_CHECK
    )

    score = gain.mean(axis=1)

    budget_pass = excess_ucb <= 0
    outcome_pass = gain_lcb > 0

    # Uniform is a deterministic fallback.
    budget_pass[0] = True
    outcome_pass[0] = False

    rules = {
        "best": np.ones(K, dtype=bool),
        "budget_only": budget_pass,
        "outcome_only": outcome_pass,
        "joint": budget_pass & outcome_pass,
    }

    choices = {
        name: choose(score, mask)
        for name, mask in rules.items()
    }

    return {
        "score": score,
        "gain_lcb": gain_lcb,
        "excess_ucb": excess_ucb,
        "budget_pass": budget_pass,
        "outcome_pass": outcome_pass,
        "choices": choices,
    }

for i, (rho, arho, error) in enumerate(cases):

    print(
        f"\n[SCENARIO {i+1}/{len(cases)}] "
        f"rho={rho}, assumed={arho}, error={error}",
        flush=True
    )

    nominal_model = make_model(arho, error)

    # Utility remains correctly specified,
    # consistent with the F2 experimental setting.
    true_u = utility(rho)
    post, _ = posterior(nominal_model)

    score = np.sum(
        post * true_u[:, None, :],
        axis=0
    )

    _, nominal_budget, _ = assess(
        nominal_model, np.full(D, .5)
    )

    nominal = np.asarray(
        make_candidates(
            nominal_model,
            score,
            nominal_budget
        )
    )

    assert nominal.shape == (K, H, S)

    np.testing.assert_allclose(
        nominal[0], .5, atol=1e-8
    )

    def rollout(probs, seed, n):
        return simulate(probs, rho, seed, n)

    for rep in range(REPS):

        # Three disjoint random streams.
        cal_seed = [474300, i, rep]
        val_seed = [474400, i, rep]
        test_seed = [474500, i, rep]

        empirical, offsets, target, before, after = (
            calibrate(
                nominal,
                rollout,
                cal_seed,
                N_CAL
            )
        )

        assert np.all(after <= before + 1e-12)

        combined = np.concatenate(
            [nominal, empirical],
            axis=0
        )

        assert combined.shape == (2 * K, H, S)

        # Fresh validation trajectories.
        # Nested sample sizes share a common prefix.
        vc, vu = rollout(
            combined,
            val_seed,
            max(N_VALS)
        )

        np.testing.assert_allclose(vc[0], vc[K])
        np.testing.assert_allclose(vu[0], vu[K])

        decisions = []

        # ======================================
        # Freeze all selections using validation
        # data only, before test/exact evaluation.
        # ======================================

        for n in N_VALS:

            for family, start in [
                ("nominal", 0),
                ("empirical", K)
            ]:

                sl = slice(start, start + K)

                stats = validation_statistics(
                    vc[sl, :n],
                    vu[sl, :n]
                )

                for rule, k in stats["choices"].items():

                    if rule == "joint" and k != 0:

                        assert stats["budget_pass"][k]
                        assert stats["outcome_pass"][k]

                    decisions.append(
                        (n, family, start, rule, k)
                    )

                for k, beta in enumerate(betas):

                    candidate_rows.append({
                        "true_rho": rho,
                        "assumed_rho": arho,
                        "assumed_error": error,
                        "replicate": rep,
                        "n_validation": n,
                        "family": family,
                        "beta": beta,
                        "validation_cost_gain":
                            stats["score"][k],
                        "cost_gain_lcb":
                            stats["gain_lcb"][k],
                        "budget_excess_ucb":
                            stats["excess_ucb"][k],
                        "budget_pass":
                            bool(stats["budget_pass"][k]),
                        "outcome_pass":
                            bool(stats["outcome_pass"][k]),
                        "offset":
                            offsets[k]
                            if family == "empirical"
                            else 0.0,
                    })

            decisions.append(
                (n, "baseline", 0, "uniform", 0)
            )

        # ======================================
        # Independent test evaluation
        # ======================================

        tc, tu = rollout(
            combined,
            test_seed,
            N_TEST
        )

        np.testing.assert_allclose(tc[0], tc[K])
        np.testing.assert_allclose(tu[0], tu[K])

        test_base_cost = tc[0].mean()
        test_base_usage = tu[0].mean()

        assert test_base_cost > 0
        assert test_base_usage > 0

        # ======================================
        # Exact evaluation only.
        # Not used for validation or selection.
        # ======================================

        true_model = make_model(rho, .25)

        fixed_cost, true_budget, _ = assess(
            true_model,
            np.full(D, .5)
        )

        assert fixed_cost > 0
        assert true_budget > 0

        exact = [
            assess(true_model, flatten(p))[:2]
            for p in combined
        ]

        exact = np.asarray(exact)

        exact_cost = exact[:, 0]
        exact_usage = exact[:, 1]

        np.testing.assert_allclose(
            exact_cost[[0, K]],
            fixed_cost,
            rtol=1e-8,
            atol=1e-6
        )

        np.testing.assert_allclose(
            exact_usage[[0, K]],
            true_budget,
            rtol=1e-8,
            atol=1e-8
        )

        for n, family, start, rule, k in decisions:

            j = start + k

            true_saving = 100 * (
                fixed_cost - exact_cost[j]
            ) / fixed_cost

            true_error = 100 * (
                exact_usage[j] - true_budget
            ) / true_budget

            test_saving = 100 * (
                test_base_cost - tc[j].mean()
            ) / test_base_cost

            test_error = 100 * (
                tu[j].mean() - test_base_usage
            ) / test_base_usage

            method = (
                "uniform"
                if family == "baseline"
                else family + "_" + rule
            )

            if k == 0:

                assert abs(true_saving) < 1e-6
                assert abs(true_error) < 1e-6
                assert abs(test_saving) < 1e-10
                assert abs(test_error) < 1e-10

            selection_rows.append({
                "true_rho": rho,
                "assumed_rho": arho,
                "assumed_error": error,
                "replicate": rep,
                "n_calibration": N_CAL,
                "n_validation": n,
                "method": method,
                "selected_beta": betas[k],
                "fallback": k == 0,
                "true_saving_pct": true_saving,
                "true_budget_error_pct": true_error,
                "test_saving_pct": test_saving,
                "test_budget_error_pct": test_error,
                "true_overshoot":
                    true_error > 1e-6,
                "true_budget_violation":
                    true_error > 100 * TOL + 1e-6,
                "test_budget_violation":
                    test_error > 100 * TOL + 1e-6,
                "true_harmful":
                    true_saving < -1e-8,
                "test_harmful":
                    test_saving < -1e-8,
            })

        print(
            f"[PASS] scenario={i+1} rep={rep}",
            flush=True
        )

    pd.DataFrame(selection_rows).to_csv(
        OUT / "partial_selection.csv",
        index=False
    )

    pd.DataFrame(candidate_rows).to_csv(
        OUT / "partial_candidates.csv",
        index=False
    )

# ==========================================
# Final verification and summaries
# ==========================================

result = pd.DataFrame(selection_rows)
candidates = pd.DataFrame(candidate_rows)

expected_groups = (
    len(cases) * REPS * len(N_VALS)
)

assert len(result) == expected_groups * 9
assert len(candidates) == expected_groups * 2 * K

keys = [
    "true_rho",
    "assumed_rho",
    "assumed_error",
    "replicate",
    "n_validation",
]

assert not result.duplicated(
    keys + ["method"]
).any()

assert not candidates.duplicated(
    keys + ["family", "beta"]
).any()

summary = result.groupby([
    "n_validation", "method"
]).agg(
    evaluations=("selected_beta", "size"),
    mean_beta=("selected_beta", "mean"),
    mean_true_saving=("true_saving_pct", "mean"),
    mean_test_saving=("test_saving_pct", "mean"),
    mean_true_budget_error=(
        "true_budget_error_pct", "mean"
    ),
    overshoot_rate=("true_overshoot", "mean"),
    true_violation_rate=(
        "true_budget_violation", "mean"
    ),
    test_violation_rate=(
        "test_budget_violation", "mean"
    ),
    true_harm_rate=("true_harmful", "mean"),
    test_harm_rate=("test_harmful", "mean"),
    fallback_rate=("fallback", "mean"),
).reset_index()

result.to_csv(
    OUT / "selection_results.csv",
    index=False
)

candidates.to_csv(
    OUT / "candidate_validation.csv",
    index=False
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

(OUT / "DONE.json").write_text(
    json.dumps({
        "smoke": args.smoke,
        "scenarios": len(cases),
        "replicates": REPS,
        "n_calibration": N_CAL,
        "validation_sizes": N_VALS,
        "n_test": N_TEST,
        "selection_evaluations": len(result),
        "candidate_validations": len(candidates),
        "budget_tolerance_relative": TOL,
        "alpha_family": ALPHA,
        "alpha_per_check": ALPHA_PER_CHECK,
        "paired_crn": True,
        "disjoint_cal_val_test": True,
        "selection_before_test": True,
        "exact_model_evaluation_only_after_selection": True,
        "utility_held_correct": True,
        "finite_sample_safety_guaranteed": False,
        "independent_sku_validation": False,
    }, indent=2)
)

print("\n========== P4.7-F3 SUMMARY ==========")
print(summary.round(6).to_string(index=False))

print("\nALL P4.7-F3 CHECKS PASSED")
