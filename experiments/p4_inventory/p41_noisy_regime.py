from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog, brentq
from scipy.special import expit

source = Path(
    "experiments/m5/e47_optimal_guidance.py"
).read_text()

anchor = "\nrows = []"
assert source.count(anchor) == 1

ns = {}
exec(source.split(anchor)[0], ns)

S = ns["S"]
GAMMA = ns["GAMMA"]
demand = ns["demand"]
teacher = ns["teacher"]
student = ns["students"]["level10"]
teacher_action = ns["teacher_action"]
states = ns["states"]
build_model = ns["build_model"]

OUT = Path("results/e4_m5/e49_regime_positive_control")

N = 2*S
eye = np.eye(N)

initial = np.zeros(N)
initial[0] = .5
initial[S] = .5

disagreement = np.tile(
    1-student[states, teacher_action], 2
)

regime = np.repeat([0, 1], S)

counts = np.load(
    "results/e4_m5/e44_exact_utility/offline_counts.npy"
)

joint = np.tile(
    np.log(counts[states, teacher_action] + .5),
    2
)

active = disagreement > 0

joint = (
    joint-joint[active].mean()
) / max(joint[active].std(), 1e-10)

rows = []
allocations = []

for rho in [.5, .9, .98]:

    regime_transition = np.array([
        [rho, 1-rho],
        [1-rho, rho]
    ])

    PT = np.zeros((N, N))
    PS = np.zeros((N, N))

    cT = np.zeros(N)
    cS = np.zeros(N)

    for z, scale in enumerate([.75, 1.5]):

        samples = np.floor(
            demand*scale + .5
        ).astype(int)

        T, R = build_model(samples)

        local_PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        local_PS = np.einsum(
            "sa,san->sn", student, T
        )

        sl = slice(z*S, (z+1)*S)

        cT[sl] = np.sum(teacher*R, axis=1)
        cS[sl] = np.sum(student*R, axis=1)

        for next_z in [0, 1]:

            next_sl = slice(
                next_z*S, (next_z+1)*S
            )

            PT[sl, next_sl] = (
                regime_transition[z, next_z]
                * local_PT
            )

            PS[sl, next_sl] = (
                regime_transition[z, next_z]
                * local_PS
            )

    assert np.allclose(PT.sum(axis=1), 1)
    assert np.allclose(PS.sum(axis=1), 1)

    def assess(p):

        transition = (
            p[:, None]*PT
            + (1-p[:, None])*PS
        )

        cost = p*cT + (1-p)*cS

        v = np.linalg.solve(
            eye-GAMMA*transition, cost
        )

        occ = np.linalg.solve(
            eye-GAMMA*transition.T,
            (1-GAMMA)*initial
        )

        assert np.isclose(occ.sum(), 1)
        assert np.allclose(
            v, cost+GAMMA*transition@v
        )

        return (
            float(initial@v),
            float(occ@(p*disagreement)),
            v,
            occ
        )

    _, _, vs, _ = assess(np.zeros(N))

    benefit = vs - (
        cT + GAMMA*PT@vs
    )

    advantage = (
        benefit-benefit[active].mean()
    ) / max(benefit[active].std(), 1e-10)


    # Reference distribution under the student policy.

    _, _, _, occ_student = assess(np.zeros(N))

    mass = occ_student.reshape(2, S)

    mass_total = mass.sum(axis=0)

    prior = np.divide(
        mass,
        mass_total[None, :],
        out=np.full((2, S), .5),
        where=mass_total[None, :] > 1e-15,
    )

    true_score = advantage.reshape(2, S)

    def observation_score(error):

        emission = np.array([
            [1-error, error],
            [error, 1-error],
        ])

        # Reference posterior over the latent regime
        # conditional on inventory and noisy observation.

        posterior = (
            prior[:, None, :]
            * emission[:, :, None]
        )

        den = posterior.sum(axis=0)

        posterior = np.divide(
            posterior,
            den[None, :, :],
            out=np.broadcast_to(
                emission[:, :, None],
                posterior.shape,
            ).copy(),
            where=den[None, :, :] > 1e-15,
        )

        assert np.allclose(
            posterior.sum(axis=0), 1
        )

        score = np.sum(
            posterior * true_score[:, None, :],
            axis=0,
        )

        return emission, score

    for prob in [.25, .5, .75]:

        fixed_cost, budget, _, _ = assess(
            np.full(N, prob)
        )

        for error in [0., .10, .25, .50]:

            emission, score = observation_score(
                error
            )

            def policy(intercept):

                p_observed = expit(
                    intercept + 2*score
                )

                # Marginalize over the observation
                # conditional on the true regime.

                p_true = emission @ p_observed

                return p_true.reshape(-1)

            def budget_error(intercept):

                return (
                    assess(policy(intercept))[1]
                    - budget
                )

            intercept = brentq(
                budget_error, -100., 100.
            )

            p = policy(intercept)

            cost, usage, _, _ = assess(p)

            assert abs(usage-budget) < 1e-8

            assert np.all(
                (p >= 0) & (p <= 1)
            )

            if error == 0:

                np.testing.assert_allclose(
                    score, true_score,
                    atol=1e-10,
                )

            if error == .5:

                np.testing.assert_allclose(
                    p[:S], p[S:],
                    atol=1e-10,
                )

            rows.append({
                "persistence": rho,
                "fixed_probability": prob,
                "observation_error": error,
                "fixed_cost": fixed_cost,
                "discounted_cost": cost,
                "teacher_usage": usage,
                "target_usage": budget,
                "matching_error": abs(
                    usage-budget
                ),
                "saving_vs_fixed_pct":
                    100*(fixed_cost-cost)
                    / fixed_cost,
            })

            print(
                f"[PASS] rho={rho}, "
                f"prob={prob}, error={error}, "
                f"saving="
                f"{100*(fixed_cost-cost)/fixed_cost:.6f}%",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results) == 36

assert not results.duplicated([
    "persistence",
    "fixed_probability",
    "observation_error",
]).any()

# Cross-check against E4.9.

reference = pd.read_csv(
    "results/e4_m5/"
    "e49_regime_positive_control/summary.csv"
)

keys = [
    "persistence",
    "fixed_probability",
]

oracle = reference[
    reference.method == "exact_advantage"
][keys + ["discounted_cost"]].rename(
    columns={
        "discounted_cost": "oracle_cost"
    }
)

lp = reference[
    reference.method == "lp_optimal"
][keys + ["discounted_cost"]].rename(
    columns={
        "discounted_cost": "lp_optimal_cost"
    }
)

fixed_ref = reference[
    reference.method == "fixed"
][keys + ["discounted_cost"]].rename(
    columns={
        "discounted_cost": "reference_fixed_cost"
    }
)

results = results.merge(
    oracle, on=keys, validate="many_to_one"
).merge(
    lp, on=keys, validate="many_to_one"
).merge(
    fixed_ref, on=keys, validate="many_to_one"
)

assert len(results) == 36

perfect = results[
    results.observation_error == 0
]

np.testing.assert_allclose(
    perfect.discounted_cost,
    perfect.oracle_cost,
    atol=1e-5,
    rtol=1e-8,
)

np.testing.assert_allclose(
    results.fixed_cost,
    results.reference_fixed_cost,
    atol=1e-5,
    rtol=1e-8,
)

assert np.all(
    results.discounted_cost
    >= results.lp_optimal_cost-1e-5
)

results["lp_optimal_saving_pct"] = (
    100*(results.fixed_cost
         - results.lp_optimal_cost)
    / results.fixed_cost
)

results["oracle_saving_pct"] = (
    100*(results.fixed_cost
         - results.oracle_cost)
    / results.fixed_cost
)

results["information_loss_cost"] = (
    results.discounted_cost
    - results.oracle_cost
)

OUT = Path(
    "results/p4_inventory/p41_noisy_regime_v1"
)

OUT.mkdir(
    parents=True, exist_ok=False
)

results.to_csv(
    OUT/"all_results.csv",
    index=False,
)

wide = results.pivot(
    index=keys,
    columns="observation_error",
    values="saving_vs_fixed_pct",
)

wide.to_csv(
    OUT/"noise_sensitivity.csv"
)

print("\n===== SAVINGS VS FIXED (%) =====")
print(wide.round(5).to_string())

print("\n===== MEAN BY OBSERVATION ERROR =====")

summary = results.groupby(
    "observation_error"
)[[
    "saving_vs_fixed_pct",
    "information_loss_cost",
    "matching_error",
]].mean()

print(summary.round(6).to_string())

summary.to_csv(
    OUT/"summary.csv"
)

print("\nMAX MATCHING ERROR:",
      results.matching_error.max())

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows": len(results),
        "observation_errors": [
            0., .10, .25, .50
        ],
        "reference": "E4.9",
        "reference_policy": "student",
        "perfect_information_check": True,
        "fixed_reference_check": True,
        "lp_bound_check": True,
        "budget_matching_check": True,
        "evaluation": "exact",
    }, indent=2)
)

print("\nALL P4.1 CHECKS PASSED")
