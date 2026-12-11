from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--name", required=True)
args = parser.parse_args()

ROOT = Path("results/p4_inventory")
OUT = ROOT / args.name
assert not OUT.exists(), f"Output already exists: {OUT}"

# Reuse existing validated inventory functions.
src = Path("experiments/p4_inventory/p47_outcome.py")
source = src.read_text()
anchor = "\nselected = []"

assert source.count(anchor) == 1
prefix = source.split(anchor, 1)[0]

old = "assert not OUT.exists()"
assert prefix.count(old) == 1
prefix = prefix.replace(old, "# Reusing functions", 1)

ns = {}
exec(compile(prefix, str(src), "exec"), ns)

make_model = ns["make_model"]
assess = ns["assess"]
posterior = ns["posterior"]
utility = ns["utility"]
make_candidates = ns["make_candidates"]

D, H, S = ns["D"], ns["H"], ns["S"]
T, gamma = ns["T"], ns["gamma"]
demand = ns["demand"]

C, HC, P = ns["C"], ns["HC"], ns["P"]
CAP = ns["CAP"]

teacher_order = ns["teacher_order"]
student_order = ns["student_order"]
betas = np.asarray(ns["betas"])
K = len(betas)

assert K == 7
assert betas[0] == 0

SAMPLE_SIZES = [32] if args.smoke else [32, 128, 512]
REPS = 1 if args.smoke else 3
N_TEST = 128 if args.smoke else 512

# Same simulator dynamics and usage definition
# as the previous P4.7 experiments.
def simulate(probs, rho, seed, n):

    probs = np.asarray(probs)
    k = len(probs)

    assert probs.shape == (k, H, S)
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()

    rng = np.random.default_rng(seed)
    shape = (1, n)

    z = rng.integers(0, 2, size=shape)
    history = np.zeros(shape, dtype=int)

    for j in range(int(np.log2(H))):

        if j > 0:
            z ^= (rng.random(shape) > rho).astype(int)

        y = z ^ (rng.random(shape) < .25).astype(int)
        history = ((history << 1) | y) % H

    inventory = np.zeros((k, n), dtype=int)
    costs = np.zeros((k, n))
    usage = np.zeros((k, n))
    arm = np.arange(k)[:, None]
    discount = 1.

    for step in range(T):

        p = probs[arm, history, inventory]

        take_teacher = rng.random(shape) < p

        aT = teacher_order[inventory]
        aS = student_order[inventory]

        order = np.where(take_teacher, aT, aS)
        available = inventory + order

        assert available.max() <= CAP

        sampled = demand[
            rng.integers(0, len(demand), size=shape)
        ]

        scale = np.where(z == 0, .75, 1.5)

        actual_demand = np.floor(
            sampled * scale + .5
        ).astype(int)

        remaining = np.maximum(
            available - actual_demand, 0
        )

        shortage = np.maximum(
            actual_demand - available, 0
        )

        costs += discount * (
            C * order
            + HC * remaining
            + P * shortage
        )

        usage += discount * (
            take_teacher & (aT != aS)
        )

        inventory = remaining

        z ^= (rng.random(shape) > rho).astype(int)
        y = z ^ (rng.random(shape) < .25).astype(int)

        history = ((history << 1) | y) % H
        discount *= gamma

    usage *= (1 - gamma)

    assert np.isfinite(costs).all()
    assert np.isfinite(usage).all()

    return costs, usage


def flatten(p):
    return np.broadcast_to(
        p[None, :, :], (2, H, S)
    ).reshape(-1)


def shifted_probs(probs, offsets):

    offsets = np.asarray(offsets).reshape(K)

    p = np.clip(probs, 1e-9, 1 - 1e-9)

    logits = np.log(p) - np.log1p(-p)

    shifted = 1 / (
        1 + np.exp(-(logits + offsets[:, None, None]))
    )

    # Preserve the original policy exactly at delta=0.
    unchanged = offsets == 0
    shifted[unchanged] = probs[unchanged]

    # Keep the uniform baseline unchanged.
    shifted[0] = probs[0]

    return shifted


def calibrate(nominal, rollout, seed, n):

    # Calibration receives only rollout observations.
    # No exact costs, model-based usage, or true budget.

    _, initial_usage = rollout(nominal, seed, n)

    target = initial_usage[0].mean()
    assert target > 0

    best_offset = np.zeros(K)
    best_error = np.abs(
        initial_usage.mean(axis=1) - target
    )

    nominal_error = best_error.copy()

    def consider(offsets):

        nonlocal best_offset, best_error

        offsets = np.asarray(offsets).copy()
        offsets[0] = 0

        candidate = shifted_probs(nominal, offsets)
        _, observed = rollout(candidate, seed, n)

        error = np.abs(
            observed.mean(axis=1) - target
        )

        improve = error < best_error - 1e-12

        best_offset[improve] = offsets[improve]
        best_error[improve] = error[improve]

    # Coarse search. No assumption that realized
    # usage is globally monotone in the offset.
    for delta in [
        -.125, .125, -.25, .25,
        -.5, .5, -1, 1,
        -2, 2, -4, 4, -8, 8,
    ]:
        consider(np.full(K, delta))

    # Local refinement.
    for step in [.25, .0625, .015625]:

        center = best_offset.copy()

        for direction in [-2, -1, 1, 2]:

            consider(
                np.clip(
                    center + direction * step,
                    -12, 12,
                )
            )

    assert np.all(
        best_error <= nominal_error + 1e-12
    )

    calibrated = shifted_probs(
        nominal, best_offset
    )

    np.testing.assert_allclose(
        calibrated[0], .5, atol=1e-8
    )

    return calibrated, best_offset, target, \
        nominal_error, best_error


# Evaluation-only benchmark from P4.7-F1.
reference = pd.read_csv(
    ROOT / "p47_budget_audit_v1/all_results.csv"
)

assert len(reference) == 168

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

OUT.mkdir(parents=True, exist_ok=False)
rows = []

for i, (rho, arho, error) in enumerate(cases):

    print(
        f"\n[SCENARIO {i+1}/{len(cases)}] "
        f"rho={rho}, assumed={arho}, error={error}",
        flush=True,
    )

    nominal_model = make_model(arho, error)

    # Hold utility correct, as in F1.
    true_u = utility(rho)
    post, _ = posterior(nominal_model)

    score = np.sum(
        post * true_u[:, None, :],
        axis=0,
    )

    _, nominal_budget, _ = assess(
        nominal_model, np.full(D, .5)
    )

    nominal = np.asarray(
        make_candidates(
            nominal_model, score, nominal_budget
        )
    )

    assert nominal.shape == (K, H, S)
    np.testing.assert_allclose(
        nominal[0], .5, atol=1e-8
    )

    # Environment access through sampled rollouts.
    def rollout(probs, seed, n):
        return simulate(probs, rho, seed, n)

    for rep in range(REPS):

        for n in SAMPLE_SIZES:

            cal_seed = [
                474100, i, rep, n
            ]

            test_seed = [
                474200, i, rep, n
            ]

            calibrated, offsets, target, \
                before, after = calibrate(
                    nominal, rollout, cal_seed, n
                )

            # Policies are frozen before evaluation.
            combined = np.concatenate(
                [nominal, calibrated], axis=0
            )

            test_cost, test_usage = rollout(
                combined, test_seed, N_TEST
            )

            test_target = test_usage[0].mean()
            assert test_target > 0

            np.testing.assert_allclose(
                test_cost[0], test_cost[K]
            )

            np.testing.assert_allclose(
                test_usage[0], test_usage[K]
            )

            # True model used ONLY for evaluation.
            true_model = make_model(rho, .25)

            fixed_cost, true_budget, _ = assess(
                true_model, np.full(D, .5)
            )

            assert true_budget > 0

            for k, beta in enumerate(betas):

                oc, ou, _ = assess(
                    true_model, flatten(nominal[k])
                )

                ec, eu, _ = assess(
                    true_model, flatten(calibrated[k])
                )

                ref = reference[
                    np.isclose(reference.true_rho, rho)
                    & np.isclose(reference.assumed_rho, arho)
                    & np.isclose(reference.assumed_error, error)
                    & np.isclose(reference.beta, beta)
                ]

                assert len(ref) == 1
                ref = ref.iloc[0]

                # Reproduce F1 before interpreting F2.
                np.testing.assert_allclose(
                    oc, ref.nominal_calibrated_cost,
                    atol=1e-6, rtol=1e-9
                )

                np.testing.assert_allclose(
                    ou,
                    ref.nominal_calibrated_true_usage,
                    atol=1e-8, rtol=1e-9
                )

                rows.append({
                    "true_rho": rho,
                    "assumed_rho": arho,
                    "assumed_error": error,
                    "replicate": rep,
                    "n_calibration": n,
                    "beta": beta,
                    "offset": offsets[k],
                    "target_usage_estimate": target,
                    "true_budget": true_budget,
                    "cal_error_before": before[k],
                    "cal_error_after": after[k],
                    "nominal_exact_error_pct":
                        100 * (ou-true_budget)/true_budget,
                    "empirical_exact_error_pct":
                        100 * (eu-true_budget)/true_budget,
                    "nominal_test_error_pct":
                        100 * (
                            test_usage[k].mean()-test_target
                        )/test_target,
                    "empirical_test_error_pct":
                        100 * (
                            test_usage[K+k].mean()-test_target
                        )/test_target,
                    "oracle_saving_pct":
                        ref.oracle_saving_pct,
                    "nominal_saving_pct":
                        100*(fixed_cost-oc)/fixed_cost,
                    "empirical_saving_pct":
                        100*(fixed_cost-ec)/fixed_cost,
                    "nominal_test_saving_pct":
                        100 * (
                            test_cost[0].mean()
                            - test_cost[k].mean()
                        ) / test_cost[0].mean(),
                    "empirical_test_saving_pct":
                        100 * (
                            test_cost[0].mean()
                            - test_cost[K+k].mean()
                        ) / test_cost[0].mean(),
                })

            print(
                f"[PASS] rep={rep} n={n} "
                f"cal_error_before={before.mean():.6f} "
                f"cal_error_after={after.mean():.6f}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(
        OUT / "partial_results.csv",
        index=False,
    )

result = pd.DataFrame(rows)

expected = (
    len(cases) * REPS * len(SAMPLE_SIZES) * K
)

assert len(result) == expected

for col in [
    "nominal_exact_error_pct",
    "empirical_exact_error_pct",
    "nominal_test_error_pct",
    "empirical_test_error_pct",
]:
    result[f"abs_{col}"] = result[col].abs()

result["nominal_budget_exceeded"] = (
    result.nominal_exact_error_pct > 1e-6
)

result["empirical_budget_exceeded"] = (
    result.empirical_exact_error_pct > 1e-6
)

result["nominal_harmful"] = (
    result.nominal_saving_pct < -1e-8
)

result["empirical_harmful"] = (
    result.empirical_saving_pct < -1e-8
)

summary = result.groupby(
    ["n_calibration", "beta"]
).agg(
    nominal_mae=(
        "abs_nominal_exact_error_pct", "mean"
    ),
    empirical_mae=(
        "abs_empirical_exact_error_pct", "mean"
    ),
    nominal_max_error=(
        "abs_nominal_exact_error_pct", "max"
    ),
    empirical_max_error=(
        "abs_empirical_exact_error_pct", "max"
    ),
    nominal_test_mae=(
        "abs_nominal_test_error_pct", "mean"
    ),
    empirical_test_mae=(
        "abs_empirical_test_error_pct", "mean"
    ),
    oracle_saving=("oracle_saving_pct", "mean"),
    nominal_saving=("nominal_saving_pct", "mean"),
    empirical_saving=("empirical_saving_pct", "mean"),
    nominal_exceeded=("nominal_budget_exceeded", "sum"),
    empirical_exceeded=("empirical_budget_exceeded", "sum"),
    nominal_harmful=("nominal_harmful", "sum"),
    empirical_harmful=("empirical_harmful", "sum"),
)

result.to_csv(OUT / "all_results.csv", index=False)
summary.to_csv(OUT / "summary.csv")

(OUT / "DONE.json").write_text(
    json.dumps({
        "smoke": args.smoke,
        "scenarios": len(cases),
        "replicates": REPS,
        "sample_sizes": SAMPLE_SIZES,
        "test_episodes": N_TEST,
        "candidate_evaluations": len(result),
        "nominal_f1_reproduced": True,
        "independent_test_seeds": True,
        "empirical_calibration": True,
        "exact_evaluation_after_calibration": True,
        "utility_held_correct": True,
        "independent_sku_validation": False,
        "true_budget_matching_guaranteed": False,
    }, indent=2)
)

print("\n===== P4.7-F2 SUMMARY =====")
print(summary.round(6).to_string())

print("\nALL P4.7-F2 CHECKS PASSED")
