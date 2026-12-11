from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.optimize import linprog, brentq
from scipy.special import expit

source_path = Path(
    "experiments/m5/e49_regime_positive_control.py"
)

source = source_path.read_text()

anchor = "\nrows = []"
assert source.count(anchor) == 1

ctx = {}

exec(
    compile(
        source.split(anchor, 1)[0],
        str(source_path),
        "exec",
    ),
    ctx,
)

base = ctx["ns"]

S = ctx["S"]
GAMMA = ctx["GAMMA"]

states = np.asarray(ctx["states"])
actions = np.asarray(base["actions"])
demand = np.asarray(ctx["demand"])

CAP = base["CAP"]
C, H, P = base["C"], base["H"], base["P"]

teacher = ctx["teacher"]
student = ctx["student"]

build_model = ctx["build_model"]

teacher_action = teacher.argmax(axis=1)

disagreement = 1 - student[
    np.arange(S), teacher_action
]

np.testing.assert_array_equal(
    states, np.arange(S)
)

assert CAP == S - 1


def local_model(samples, policy, lead):

    transition = np.zeros((S, S))
    cost = np.zeros(S)

    for i, inv in enumerate(states):

        for ai, action in enumerate(actions):

            weight = policy[i, ai]

            if weight == 0:
                continue

            assert inv + action <= CAP

            available = (
                inv + action if lead == 0
                else inv
            )

            remaining = np.maximum(
                available - samples, 0
            )

            shortage = np.maximum(
                samples - available, 0
            )

            next_inventory = (
                remaining if lead == 0
                else remaining + action
            ).astype(int)

            assert next_inventory.min() >= 0
            assert next_inventory.max() <= CAP

            transition[i] += (
                weight
                * np.bincount(
                    next_inventory,
                    minlength=S,
                )
                / len(samples)
            )

            cost[i] += weight * np.mean(
                C * action
                + H * remaining
                + P * shortage
            )

    np.testing.assert_allclose(
        transition.sum(axis=1),
        1.,
        atol=1e-12,
    )

    # Reproduce the original model for lead=0.

    if lead == 0:

        T, R = build_model(samples)

        expected_P = np.einsum(
            "sa,san->sn", policy, T
        )

        expected_C = np.sum(
            policy * R, axis=1
        )

        np.testing.assert_allclose(
            transition, expected_P,
            atol=1e-10, rtol=0,
        )

        np.testing.assert_allclose(
            cost, expected_C,
            atol=1e-8, rtol=0,
        )

    return transition, cost


rows = []

for lead in [0, 1]:

    local = []

    for scale in [.75, 1.5]:

        samples = np.floor(
            demand * scale + .5
        ).astype(int)

        pt, ct = local_model(
            samples, teacher, lead
        )

        ps, cs = local_model(
            samples, student, lead
        )

        local.append((pt, ps, ct, cs))

    LT, LS, lcT, lcS = local[0]
    HT, HS, hcT, hcS = local[1]

    N = 2*S
    eye = np.eye(N)

    mu = np.zeros(N)
    mu[0] = mu[S] = .5

    dis = np.tile(disagreement, 2)

    for rho in [.5, .9, .98]:

        PT = np.block([
            [rho*LT, (1-rho)*LT],
            [(1-rho)*HT, rho*HT],
        ])

        PS = np.block([
            [rho*LS, (1-rho)*LS],
            [(1-rho)*HS, rho*HS],
        ])

        cT = np.r_[lcT, hcT]
        cS = np.r_[lcS, hcS]

        for A in [PT, PS]:

            np.testing.assert_allclose(
                A.sum(axis=1),
                1.,
                atol=1e-12,
            )

        def assess(p):

            transition = (
                p[:, None]*PT
                + (1-p[:, None])*PS
            )

            cost = p*cT + (1-p)*cS

            value = np.linalg.solve(
                eye-GAMMA*transition,
                cost,
            )

            occ = np.linalg.solve(
                eye-GAMMA*transition.T,
                (1-GAMMA)*mu,
            )

            assert np.isclose(occ.sum(), 1)
            assert occ.min() > -1e-9

            total = float(mu@value)

            assert np.isclose(
                total,
                occ@cost/(1-GAMMA),
                atol=1e-7,
            )

            return (
                total,
                float(occ@(p*dis)),
                value,
                occ,
            )

        no_cost, _, vs, occ_s = assess(
            np.zeros(N)
        )

        teacher_cost, _, _, _ = assess(
            np.ones(N)
        )

        benefit = vs - (
            cT + GAMMA*PT@vs
        )

        active = dis > 0

        score = (
            benefit - benefit[active].mean()
        ) / max(
            benefit[active].std(), 1e-10
        )

        # Inventory-only reference posterior.

        mass = np.maximum(
            occ_s.reshape(2, S), 0.
        )

        score_z = score.reshape(2, S)

        blind_score = np.divide(
            (mass*score_z).sum(axis=0),
            mass.sum(axis=0),
            out=score_z.mean(axis=0),
            where=mass.sum(axis=0)>1e-15,
        )

        blind_score = np.tile(
            blind_score, 2
        )

        for prob in [.25, .5, .75]:

            fixed = np.full(N, prob)

            fixed_cost, budget, _, _ = assess(
                fixed
            )

            def matched(s):

                def error(b):

                    p = expit(b+2*s)

                    return assess(p)[1]-budget

                intercept = brentq(
                    error, -100., 100.
                )

                return expit(intercept+2*s)

            policies = {
                "fixed": fixed,
                "inventory_only":
                    matched(blind_score),
                "exact_advantage":
                    matched(score),
            }

            objective = np.r_[cT, cS]

            flow = np.concatenate([
                eye-GAMMA*PT.T,
                eye-GAMMA*PS.T,
            ], axis=1)

            Aeq = np.vstack([
                flow,
                np.r_[dis, np.zeros(N)],
            ])

            beq = np.r_[
                (1-GAMMA)*mu, budget
            ]

            bounds = {}

            for method, sign in [
                ("lp_optimal", 1.),
                ("lp_worst", -1.),
            ]:

                lp = linprog(
                    sign*objective,
                    A_eq=Aeq,
                    b_eq=beq,
                    bounds=(0, None),
                    method="highs",
                    options={
                        "primal_feasibility_tolerance":1e-10,
                        "dual_feasibility_tolerance":1e-10,
                    },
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
                    where=(xt+xs)>1e-15,
                )

                cost, usage, _, _ = assess(p)

                assert abs(usage-budget)<1e-7

                assert np.isclose(
                    cost,
                    objective@lp.x/(1-GAMMA),
                    atol=1e-5,
                )

                policies[method] = p
                bounds[method] = cost

            for method, p in policies.items():

                cost, usage, _, _ = assess(p)

                assert abs(usage-budget)<1e-7

                assert (
                    bounds["lp_optimal"]-1e-5
                    <= cost
                    <= bounds["lp_worst"]+1e-5
                )

                rows.append({
                    "lead_time":lead,
                    "persistence":rho,
                    "fixed_probability":prob,
                    "method":method,
                    "fixed_cost":fixed_cost,
                    "discounted_cost":cost,
                    "teacher_usage":usage,
                    "target_usage":budget,
                    "matching_error":
                        abs(usage-budget),
                    "no_guidance_cost":no_cost,
                    "frozen_teacher_cost":
                        teacher_cost,
                    "saving_vs_fixed_pct":
                        100*(fixed_cost-cost)
                        /fixed_cost,
                })

            print(
                f"[PASS] lead={lead}, "
                f"rho={rho}, prob={prob}, "
                f"fixed={fixed_cost:.4f}, "
                f"optimal="
                f"{bounds['lp_optimal']:.4f}",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results) == 90

# Original E4.9 cross-check.

reference = pd.read_csv(
    "results/e4_m5/"
    "e49_regime_positive_control/summary.csv"
)

keys = [
    "persistence",
    "fixed_probability",
    "method",
]

check = results[
    results.lead_time == 0
].merge(
    reference[
        keys+["discounted_cost"]
    ],
    on=keys,
    suffixes=("", "_reference"),
    validate="one_to_one",
)

assert len(check) == 36

np.testing.assert_allclose(
    check.discounted_cost,
    check.discounted_cost_reference,
    atol=1e-5,
    rtol=1e-8,
)

print("[PASS] E4.9 reproduction")

# Cross-check inventory-only allocation.

p41 = pd.read_csv(
    "results/p4_inventory/"
    "p41_noisy_regime_v1/all_results.csv"
)

blind = results[
    (results.lead_time == 0)
    & (results.method == "inventory_only")
].merge(
    p41[p41.observation_error == .5][[
        "persistence",
        "fixed_probability",
        "discounted_cost",
    ]],
    on=["persistence", "fixed_probability"],
    suffixes=("", "_reference"),
    validate="one_to_one",
)

assert len(blind) == 9

np.testing.assert_allclose(
    blind.discounted_cost,
    blind.discounted_cost_reference,
    atol=1e-5,
    rtol=1e-8,
)

print("[PASS] P4.1 inventory-only reproduction")

OUT = Path(
    "results/p4_inventory/p44_lead_time_v1"
)

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT/"all_results.csv", index=False
)

wide = results.pivot(
    index=[
        "lead_time",
        "persistence",
        "fixed_probability",
    ],
    columns="method",
    values="saving_vs_fixed_pct",
)

wide.to_csv(OUT/"summary.csv")

print("\n===== LEAD TIME COMPARISON =====")
print(wide.round(6).to_string())

print("\n===== MEAN SAVINGS BY LEAD TIME =====")
print(
    wide.groupby(level="lead_time")
        .mean().round(6).to_string()
)

print("\nMAX MATCHING ERROR:",
      results.matching_error.max())

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "lead_times":[0,1],
        "teacher_level":8,
        "student_level":10,
        "evaluation":"exact",
        "e49_reproduction":True,
        "p41_reproduction":True,
        "budget_matching":True,
        "lp_bounds":True,
    }, indent=2)
)

print("\nALL P4.4-A CHECKS PASSED")
