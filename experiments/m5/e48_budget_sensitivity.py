from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

# Reuse definitions from our E4.7 script,
# without running its experimental loop.
source = Path(
    "experiments/m5/e47_optimal_guidance.py"
).read_text()

anchor = "\nrows = []"
assert source.count(anchor) == 1

namespace = {}
exec(source.split(anchor)[0], namespace)

S = namespace["S"]
GAMMA = namespace["GAMMA"]
eye = namespace["eye"]
initial = namespace["initial"]
demand = namespace["demand"]
teacher = namespace["teacher"]
teacher_action = namespace["teacher_action"]
students = namespace["students"]
states = namespace["states"]
build_model = namespace["build_model"]
evaluate = namespace["evaluate"]

OUT = Path("results/e4_m5/e48_budget_sensitivity")

budgets = [
    0., .10, .25, .50, .75, .90, 1.
]

rows = []

for scale in [.75, 1., 1.25, 1.5, 2.]:

    shifted = np.floor(
        demand * scale + .5
    ).astype(int)

    T, R = build_model(shifted)

    for name, student in students.items():

        disagreement = (
            1 - student[states, teacher_action]
        )

        PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        PS = np.einsum(
            "sa,san->sn", student, T
        )

        cT = np.sum(teacher * R, axis=1)
        cS = np.sum(student * R, axis=1)

        objective = np.concatenate([cT, cS])

        flow = np.concatenate([
            eye - GAMMA * PT.T,
            eye - GAMMA * PS.T
        ], axis=1)

        usage = np.concatenate([
            disagreement,
            np.zeros(S)
        ])

        Aeq = np.vstack([flow, usage])

        for prob in budgets:

            fixed = (
                prob * teacher
                + (1-prob) * student
            )

            value, occ = evaluate(fixed, T, R)

            fixed_cost = float(value[0])

            budget = float(
                occ @ (prob * disagreement)
            )

            beq = np.concatenate([
                (1-GAMMA)*initial,
                [budget]
            ])

            costs = []

            for sign in [1., -1.]:

                lp = linprog(
                    sign*objective,
                    A_eq=Aeq,
                    b_eq=beq,
                    bounds=(0, None),
                    method="highs"
                )

                assert lp.success, lp.message

                assert np.max(
                    np.abs(Aeq @ lp.x-beq)
                ) < 1e-7

                costs.append(
                    objective @ lp.x / (1-GAMMA)
                )

            best, worst = costs

            assert best <= fixed_cost + 1e-5
            assert worst >= fixed_cost - 1e-5

            rows.append({
                "scale": scale,
                "student": name,
                "fixed_probability": prob,
                "teacher_usage": budget,
                "fixed_cost": fixed_cost,
                "optimal_cost": best,
                "worst_cost": worst,
                "optimal_saving_pct":
                    100*(fixed_cost-best)/fixed_cost,
                "allocation_range_pct":
                    100*(worst-best)/fixed_cost
            })

results = pd.DataFrame(rows)

comparison = []

for (scale, student), g in results.groupby(
    ["scale", "student"]
):

    ref = g.loc[
        g.fixed_probability == .5,
        "fixed_cost"
    ].iloc[0]

    best = g.loc[g.fixed_cost.idxmin()]
    worst = g.fixed_cost.max()

    comparison.append({
        "scale": scale,
        "student": student,
        "best_grid_fixed_probability":
            best.fixed_probability,
        "budget_choice_saving_pct":
            100*(ref-best.fixed_cost)/ref,
        "budget_range_pct":
            100*(worst-best.fixed_cost)/ref,
        "max_allocation_saving_pct":
            g.optimal_saving_pct.max(),
        "max_allocation_range_pct":
            g.allocation_range_pct.max()
    })

comparison = pd.DataFrame(comparison)

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT / "budget_frontier.csv",
    index=False
)

comparison.to_csv(
    OUT / "budget_vs_allocation.csv",
    index=False
)

print("\n=== MAXIMUM ALLOCATION SAVINGS ===")

print(
    results.pivot_table(
        index=["scale", "student"],
        columns="fixed_probability",
        values="optimal_saving_pct"
    ).round(5).to_string()
)

print("\n=== BUDGET VS ALLOCATION ===")

print(
    comparison.round(5).to_string(index=False)
)

print("\n=== MEAN EFFECTS ===")

print(
    comparison.select_dtypes(
        include="number"
    ).drop(
        columns=[
            "scale",
            "best_grid_fixed_probability"
        ]
    ).mean().round(5).to_string()
)

print("\n[BUDGET SENSITIVITY DONE]", OUT)
