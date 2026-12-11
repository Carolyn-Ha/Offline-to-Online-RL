from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path("results/e4_m5")
OUT = ROOT / "e47_optimal_guidance"

df = pd.read_csv(
    ROOT / "e41_preprocess/demand_series.csv"
)

demand = df.loc[
    df.split == "train", "demand"
].to_numpy(dtype=int)

previous = pd.read_csv(
    ROOT / "e46_matched_guidance/summary.csv"
)

CAP = 40
MAX_ORDER = 30
GAMMA = .99
C, H, P = 1., .5, 5.

S = CAP + 1
states = np.arange(S)
actions = np.arange(MAX_ORDER + 1)

initial = np.zeros(S)
initial[0] = 1.

eye = np.eye(S)

post = np.minimum(
    states[:, None] + actions[None, :],
    CAP
)


def base_stock(level):

    a = np.clip(level - states, 0, MAX_ORDER)

    pi = np.zeros((S, MAX_ORDER+1))
    pi[states, a] = 1.

    return pi


teacher = base_stock(8)
teacher_action = teacher.argmax(axis=1)

students = {
    "level6": base_stock(6),
    "level10": base_stock(10),
    "mixed6_10":
        .5 * base_stock(6) + .5 * base_stock(10)
}


def build_model(samples):

    d, n = np.unique(samples, return_counts=True)
    prob = n / n.sum()

    tr = np.zeros((S, S))
    costs = np.zeros(S)

    for y in states:

        rem = np.maximum(y-d, 0)
        short = np.maximum(d-y, 0)

        tr[y] = np.bincount(
            rem, weights=prob, minlength=S
        )

        costs[y] = prob @ (H*rem + P*short)

    T = tr[post]
    R = C*actions[None, :] + costs[post]

    return T, R


def evaluate(pi, T, R):

    transition = np.einsum(
        "sa,san->sn", pi, T
    )

    immediate = np.sum(pi*R, axis=1)

    value = np.linalg.solve(
        eye-GAMMA*transition,
        immediate
    )

    occ = np.linalg.solve(
        eye-GAMMA*transition.T,
        (1-GAMMA)*initial
    )

    return value, occ


rows = []
allocation = []

for scale in [.75, 1., 1.25, 1.5, 2.]:

    samples = np.floor(
        scale*demand + .5
    ).astype(int)

    T, R = build_model(samples)

    for name, student in students.items():

        disagreement = (
            1-student[states, teacher_action]
        )

        # Columns are ordered as
        # teacher states, then student states.

        PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        PS = np.einsum(
            "sa,san->sn", student, T
        )

        cT = np.sum(teacher*R, axis=1)
        cS = np.sum(student*R, axis=1)

        objective = np.concatenate([cT, cS])

        fixed = .5*teacher + .5*student

        vf, dfixed = evaluate(fixed, T, R)

        fixed_cost = vf[0]

        budget = dfixed @ (.5*disagreement)

        flow = np.concatenate([
            eye-GAMMA*PT.T,
            eye-GAMMA*PS.T
        ], axis=1)

        usage = np.concatenate([
            disagreement,
            np.zeros(S)
        ])

        Aeq = np.vstack([flow, usage])

        beq = np.concatenate([
            (1-GAMMA)*initial,
            [budget]
        ])

        # Verify agreement with E4.6.

        old = previous[
            (previous.scale == scale)
            & (previous.student == name)
        ]

        old_fixed = old[
            old.method == "fixed"
        ].iloc[0]

        assert np.isclose(
            fixed_cost,
            old_fixed.discounted_cost
        )

        assert np.isclose(
            budget,
            old_fixed.teacher_usage
        )

        old_adv = old[
            old.method == "exact_advantage"
        ].iloc[0]

        adv_cost = old_adv.discounted_cost

        # Minimum and maximum cost under
        # exactly the same usage constraint.

        solved = {}

        for mode, sign in [
            ("optimal", 1),
            ("worst", -1)
        ]:

            lp = linprog(
                sign*objective,
                A_eq=Aeq,
                b_eq=beq,
                bounds=(0, None),
                method="highs"
            )

            if not lp.success:
                raise RuntimeError(lp.message)

            x = lp.x

            assert np.max(
                np.abs(Aeq @ x-beq)
            ) < 1e-7

            assert np.isclose(x.sum(), 1)

            xt = x[:S]
            xs = x[S:]

            occ = xt+xs

            p = np.divide(
                xt, occ,
                out=np.full(S, .5),
                where=occ > 1e-12
            )

            pi = (
                p[:, None]*teacher
                + (1-p[:, None])*student
            )

            value, true_occ = evaluate(
                pi, T, R
            )

            cost = value[0]

            assert np.isclose(
                true_occ @ (p*disagreement),
                budget,
                atol=1e-7
            )

            assert np.isclose(
                cost,
                objective @ x / (1-GAMMA),
                atol=1e-5
            )

            solved[mode] = cost

            for i in states:

                allocation.append({
                    "scale": scale,
                    "student": name,
                    "mode": mode,
                    "inventory": i,
                    "teacher_probability": p[i],
                    "occupancy": true_occ[i],
                    "action_disagreement":
                        disagreement[i]
                })

        best = solved["optimal"]
        worst = solved["worst"]

        assert best <= fixed_cost + 1e-5
        assert worst >= fixed_cost - 1e-5
        assert best <= adv_cost + 1e-5

        optimal_gain = fixed_cost-best
        advantage_gain = fixed_cost-adv_cost

        rows.append({
            "scale": scale,
            "student": name,
            "teacher_usage": budget,
            "fixed_cost": fixed_cost,
            "advantage_cost": adv_cost,
            "optimal_cost": best,
            "worst_cost": worst,
            "advantage_saving_pct":
                100*advantage_gain/fixed_cost,
            "optimal_saving_pct":
                100*optimal_gain/fixed_cost,
            "worst_extra_cost_pct":
                100*(worst-fixed_cost)/fixed_cost,
            "allocation_range_pct":
                100*(worst-best)/fixed_cost,
            "fraction_optimal_gain":
                advantage_gain/optimal_gain
                if optimal_gain > 1e-6
                else np.nan
        })


summary = pd.DataFrame(rows)

OUT.mkdir(parents=True, exist_ok=False)

summary.to_csv(
    OUT / "summary.csv", index=False
)

pd.DataFrame(allocation).to_csv(
    OUT / "optimal_allocations.csv",
    index=False
)

print("\n=== OPTIMAL GUIDANCE RESULTS ===")

print(
    summary.round(6).to_string(index=False)
)

print("\n=== MEAN POTENTIAL SAVINGS ===")

print(summary[[
    "advantage_saving_pct",
    "optimal_saving_pct",
    "worst_extra_cost_pct",
    "allocation_range_pct"
]].mean().round(6).to_string())

print("\n[OPTIMAL GUIDANCE DONE]", OUT)
