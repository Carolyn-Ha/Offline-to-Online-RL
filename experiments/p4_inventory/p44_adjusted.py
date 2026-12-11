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


# Optimize the base-stock target using only
# the original training demand distribution.

base_stock = base["base_stock"]

training_rows = []

mu_train = np.zeros(S)
mu_train[0] = 1.

for level in range(int(base["MAX_ORDER"])+1):

    policy = base_stock(level)

    pt, ct = local_model(
        demand, policy, lead=1
    )

    v = np.linalg.solve(
        np.eye(S)-GAMMA*pt,
        ct,
    )

    training_rows.append({
        "level":level,
        "training_cost":float(mu_train@v),
    })

training = pd.DataFrame(training_rows)

best = training.sort_values(
    ["training_cost","level"]
).iloc[0]

teacher_level = int(best.level)
student_level = teacher_level+2

assert student_level <= base["MAX_ORDER"]

teacher = base_stock(teacher_level)
student = base_stock(student_level)

teacher_action = teacher.argmax(axis=1)

disagreement = 1-student[
    np.arange(S),teacher_action
]

assert disagreement.max()>0

# Check whether the selected base-stock policy
# also satisfies the unrestricted Bellman equation.

pt,ct = local_model(
    demand,teacher,lead=1
)

vt = np.linalg.solve(
    np.eye(S)-GAMMA*pt,ct
)

q = np.full(
    (S,len(actions)),np.inf
)

for i,inv in enumerate(states):

    remaining = np.maximum(inv-demand,0)
    shortage = np.maximum(demand-inv,0)

    for ai,action in enumerate(actions):

        if inv+action>CAP:
            continue

        nxt = (remaining+action).astype(int)

        q[i,ai] = np.mean(
            C*action
            + H*remaining
            + P*shortage
            + GAMMA*vt[nxt]
        )

bellman_residual = float(
    np.max(np.abs(vt-q.min(axis=1)))
)

print("\n===== TRAINING BASE-STOCK SEARCH =====")

print(training.round(6).to_string(index=False))

print("Adjusted teacher level:",teacher_level)
print("Adjusted student level:",student_level)

print(
    "Unrestricted Bellman residual:",
    bellman_residual
)

print(
    "Unrestricted optimality verified:",
    bellman_residual<1e-6
)

for lead in [1]:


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

assert len(results) == 45



results["teacher_level"] = teacher_level
results["student_level"] = student_level

reference = pd.read_csv(
    "results/p4_inventory/"
    "p44_lead_time_v1/all_results.csv"
)

reference = reference[
    reference.lead_time==1
]

keys = [
    "lead_time",
    "persistence",
    "fixed_probability",
    "method",
]

check = results.merge(
    reference[keys+[
        "fixed_cost",
        "discounted_cost",
        "teacher_usage",
        "saving_vs_fixed_pct",
    ]],
    on=keys,
    suffixes=("","_original"),
    validate="one_to_one",
)

assert len(check)==45

check["cost_change"] = (
    check.discounted_cost
    - check.discounted_cost_original
)

check["savings_change_pp"] = (
    check.saving_vs_fixed_pct
    - check.saving_vs_fixed_pct_original
)

check["usage_change"] = (
    check.teacher_usage
    - check.teacher_usage_original
)

OUT = Path(
    "results/p4_inventory/p44_adjusted_v1"
)

OUT.mkdir(parents=True,exist_ok=False)

training.to_csv(
    OUT/"training_level_search.csv",
    index=False,
)

results.to_csv(
    OUT/"all_results.csv",
    index=False,
)

check.to_csv(
    OUT/"original_vs_adjusted.csv",
    index=False,
)

wide = results.pivot(
    index=["persistence","fixed_probability"],
    columns="method",
    values="saving_vs_fixed_pct",
)

wide.to_csv(OUT/"summary.csv")

print("\n===== ADJUSTED POLICY SAVINGS (%) =====")
print(wide.round(6).to_string())

print("\n===== ORIGINAL VS ADJUSTED MEAN =====")

summary = check.groupby("method")[[
    "discounted_cost_original",
    "discounted_cost",
    "cost_change",
    "saving_vs_fixed_pct_original",
    "saving_vs_fixed_pct",
    "savings_change_pp",
    "usage_change",
]].mean()

print(summary.round(6).to_string())

summary.to_csv(
    OUT/"comparison_summary.csv"
)

print(
    "\nMAX MATCHING ERROR:",
    results.matching_error.max()
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "lead_time":1,
        "teacher_level":teacher_level,
        "student_level":student_level,
        "selection":"training-only base-stock search",
        "training_bellman_residual":
            bellman_residual,
        "unrestricted_optimality_verified":
            bool(bellman_residual<1e-6),
        "budget_matching":True,
        "lp_bounds":True,
    },indent=2)
)

print("\nALL P4.4-B CHECKS PASSED")
