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

    for prob in [.25, .5, .75]:

        fixed_cost, budget, _, _ = assess(
            np.full(N, prob)
        )

        def matched_probability(score):

            def error(intercept):
                p = expit(intercept+2*score)
                return assess(p)[1]-budget

            intercept = brentq(
                error, -100., 100.
            )

            p = expit(intercept+2*score)

            assert abs(
                assess(p)[1]-budget
            ) < 1e-8

            return p

        def record(method, p, replicate=0):

            cost, usage, _, occ = assess(p)

            def regime_probability(z):

                mask = regime == z

                return (
                    occ[mask]@p[mask]
                    / max(occ[mask].sum(), 1e-12)
                )

            rows.append({
                "persistence": rho,
                "fixed_probability": prob,
                "method": method,
                "replicate": replicate,
                "discounted_cost": cost,
                "teacher_usage": usage,
                "target_usage": budget,
                "saving_vs_fixed_pct":
                    100*(fixed_cost-cost)/fixed_cost,
                "teacher_prob_low":
                    regime_probability(0),
                "teacher_prob_high":
                    regime_probability(1)
            })

            if replicate == 0:
                for i in range(N):
                    allocations.append({
                        "persistence": rho,
                        "fixed_probability": prob,
                        "method": method,
                        "regime": int(regime[i]),
                        "inventory": i % S,
                        "probability": p[i],
                        "occupancy": occ[i],
                        "exact_benefit": benefit[i]
                    })

        record("no_guidance", np.zeros(N))
        record("frozen_teacher", np.ones(N))
        record("fixed", np.full(N, prob))

        record(
            "inventory_support",
            matched_probability(joint)
        )

        record(
            "exact_advantage",
            matched_probability(advantage)
        )

        regime_score = np.where(
            regime == 0, 1., -1.
        )

        record(
            "regime_aware",
            matched_probability(regime_score)
        )

        record(
            "regime_reversed",
            matched_probability(-regime_score)
        )

        rng = np.random.default_rng(42000)

        for rep in range(30):

            shuffled = advantage.copy()

            shuffled[active] = rng.permutation(
                advantage[active]
            )

            record(
                "advantage_shuffled",
                matched_probability(shuffled),
                rep
            )

        objective = np.concatenate([cT, cS])

        flow = np.concatenate([
            eye-GAMMA*PT.T,
            eye-GAMMA*PS.T
        ], axis=1)

        usage_row = np.concatenate([
            disagreement, np.zeros(N)
        ])

        Aeq = np.vstack([flow, usage_row])

        beq = np.concatenate([
            (1-GAMMA)*initial,
            [budget]
        ])

        for method, sign in [
            ("lp_optimal", 1.),
            ("lp_worst", -1.)
        ]:

            lp = linprog(
                sign*objective,
                A_eq=Aeq,
                b_eq=beq,
                bounds=(0, None),
                method="highs",
                options={
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                    "ipm_optimality_tolerance": 1e-10
                }
            )

            assert lp.success, lp.message

            assert np.max(
                np.abs(Aeq@lp.x-beq)
            ) < 1e-7

            xt = lp.x[:N]
            xs = lp.x[N:]

            p = np.divide(
                xt, xt+xs,
                out=np.full(N, prob),
                where=(xt+xs)>1e-15
            )

            cost, usage, _, _ = assess(p)

            error = abs(usage-budget)

            print(
                f"[LP CHECK] rho={rho}, "
                f"prob={prob}, method={method}, "
                f"target={budget:.12f}, "
                f"actual={usage:.12f}, "
                f"error={error:.3e}, "
                f"flow_residual="
                f"{np.max(np.abs(Aeq@lp.x-beq)):.3e}",
                flush=True
            )

            assert error < 1e-7, (
                rho, prob, method, budget, usage, error
            )

            assert np.isclose(
                cost,
                objective@lp.x/(1-GAMMA)
            )

            if method == "lp_optimal":
                assert cost <= fixed_cost+1e-5
            else:
                assert cost >= fixed_cost-1e-5

            record(method, p)

        print(
            f"[COMPLETED] rho={rho}, budget={prob}",
            flush=True
        )

results = pd.DataFrame(rows)

summary = results.groupby([
    "persistence",
    "fixed_probability",
    "method"
], as_index=False).mean(numeric_only=True)

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT/"all_results.csv", index=False
)

summary.to_csv(
    OUT/"summary.csv", index=False
)

pd.DataFrame(allocations).to_csv(
    OUT/"allocations.csv", index=False
)

(OUT/"manifest.json").write_text(
    json.dumps({
        "teacher_level": 8,
        "student_level": 10,
        "demand_scales": [.75, 1.5],
        "persistence": [.5, .9, .98],
        "fixed_probabilities": [.25, .5, .75],
        "initial_regime_probability": [.5, .5],
        "observable_regime": True,
        "shuffle_replicates": 30,
        "gamma": GAMMA
    }, indent=2)
)

print("\n=== SAVINGS VS FIXED (%) ===")

print(summary.pivot(
    index=["persistence", "fixed_probability"],
    columns="method",
    values="saving_vs_fixed_pct"
).round(5).to_string())

print("\n=== ALLOCATION AT 50% FIXED PROBABILITY ===")

print(summary[
    (summary.fixed_probability == .5)
    & summary.method.isin([
        "fixed",
        "inventory_support",
        "exact_advantage",
        "regime_aware",
        "regime_reversed",
        "lp_optimal",
        "lp_worst"
    ])
][[
    "persistence",
    "method",
    "teacher_prob_low",
    "teacher_prob_high",
    "teacher_usage",
    "saving_vs_fixed_pct"
]].round(5).to_string(index=False))

matched = results[
    ~results.method.isin([
        "no_guidance",
        "frozen_teacher"
    ])
]

print("\n=== MAX MATCHING ERROR ===")

print((
    matched.teacher_usage
    - matched.target_usage
).abs().max())

print("\n[REGIME POSITIVE CONTROL DONE]", OUT)
