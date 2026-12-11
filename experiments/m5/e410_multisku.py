from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog, brentq
from scipy.special import expit

ROOT = Path("results/e4_m5")
OUT = ROOT / "e410_multisku"

# Reuse validated inventory model.
source = Path(
    "experiments/m5/e47_optimal_guidance.py"
).read_text()

anchor = "\nrows = []"
assert source.count(anchor) == 1

ns = {}
exec(source.split(anchor)[0], ns)

S = ns["S"]
states = ns["states"]
actions = ns["actions"]
GAMMA = ns["GAMMA"]
CAP = ns["CAP"]
C, H, P = ns["C"], ns["H"], ns["P"]

build_model = ns["build_model"]
base_stock = ns["base_stock"]
evaluate = ns["evaluate"]

N_SKU = 10
RHO = .90
PROB = .50

candidates = pd.read_csv(
    ROOT / "e41_preprocess/sku_candidates.csv"
)

selected = candidates.sort_values(
    ["selection_score", "id"]
).head(N_SKU)

ids = selected.id.tolist()
assert len(set(ids)) == N_SKU

train_days = [
    f"d_{i}" for i in range(1001,1501)
]

series = {}

for chunk in pd.read_csv(
    "data/m5/sales_train_evaluation.csv",
    usecols=["id"] + train_days,
    chunksize=500
):

    matched = chunk[chunk.id.isin(ids)]

    for _, row in matched.iterrows():
        series[row.id] = row[train_days].to_numpy(
            dtype=int
        )

assert set(series) == set(ids)

rows = []

for sku in ids:

    demand = series[sku]

    # Find the training-optimal base-stock target.
    remaining = np.maximum(
        states[:,None]-demand[None,:], 0
    )

    shortage = np.maximum(
        demand[None,:]-states[:,None], 0
    )

    g = (
        C*states
        + (H-GAMMA*C)*remaining.mean(axis=1)
        + P*shortage.mean(axis=1)
    )

    level = int(np.argmin(g))

    assert level+2 <= ns["MAX_ORDER"]

    teacher = base_stock(level)
    student = base_stock(level+2)

    teacher_action = teacher.argmax(axis=1)

    disagreement = (
        1-student[states, teacher_action]
    )

    # Verify teacher optimality via Bellman equation.
    T0, R0 = build_model(demand)

    vt, _ = evaluate(teacher, T0, R0)

    Q0 = R0 + GAMMA*np.einsum(
        "san,n->sa", T0, vt
    )

    feasible = (
        states[:,None]+actions[None,:] <= CAP
    )

    Q0[~feasible] = np.inf

    assert np.allclose(
        vt, Q0.min(axis=1),
        atol=1e-6, rtol=0
    )

    local = []

    for scale in [.75, 1.50]:

        shifted = np.floor(
            scale*demand+.5
        ).astype(int)

        T, R = build_model(shifted)

        PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        PS = np.einsum(
            "sa,san->sn", student, T
        )

        cT = np.sum(teacher*R, axis=1)
        cS = np.sum(student*R, axis=1)

        local.append((PT,PS,cT,cS))

    # Stationary low, stationary high,
    # and observable switching regime.
    models = []

    for z, label in enumerate([
        "stationary_low", "stationary_high"
    ]):

        PT,PS,cT,cS = local[z]

        mu = np.zeros(S)
        mu[0] = 1.

        models.append((
            label,PT,PS,cT,cS,mu,disagreement
        ))

    LT,LS,lcT,lcS = local[0]
    HT,HS,hcT,hcS = local[1]

    PT = np.block([
        [RHO*LT, (1-RHO)*LT],
        [(1-RHO)*HT, RHO*HT]
    ])

    PS = np.block([
        [RHO*LS, (1-RHO)*LS],
        [(1-RHO)*HS, RHO*HS]
    ])

    mu = np.zeros(2*S)
    mu[0] = mu[S] = .5

    models.append((
        "regime_switching",
        PT,PS,
        np.r_[lcT,hcT],
        np.r_[lcS,hcS],
        mu,
        np.tile(disagreement,2)
    ))

    for label,PT,PS,cT,cS,mu,dis in models:

        N = len(mu)
        eye = np.eye(N)

        def assess(p):

            transition = (
                p[:,None]*PT
                + (1-p[:,None])*PS
            )

            cost = p*cT+(1-p)*cS

            value = np.linalg.solve(
                eye-GAMMA*transition, cost
            )

            occ = np.linalg.solve(
                eye-GAMMA*transition.T,
                (1-GAMMA)*mu
            )

            assert np.isclose(occ.sum(),1)

            return (
                float(mu@value),
                float(occ@(p*dis)),
                value
            )

        fixed_cost,budget,_ = assess(
            np.full(N,PROB)
        )

        no_cost,_,vs = assess(np.zeros(N))

        frozen_cost,_,_ = assess(np.ones(N))

        # Exact advantage with matched usage.
        benefit = vs-(cT+GAMMA*PT@vs)

        active = dis>0

        score = (
            benefit-benefit[active].mean()
        )/max(benefit[active].std(),1e-10)

        def budget_error(intercept):
            p = expit(intercept+2*score)
            return assess(p)[1]-budget

        intercept = brentq(
            budget_error,-100.,100.
        )

        adv_cost,adv_usage,_ = assess(
            expit(intercept+2*score)
        )

        assert abs(adv_usage-budget)<1e-8

        # Exact optimal/worst allocations.
        objective = np.r_[cT,cS]

        flow = np.concatenate([
            eye-GAMMA*PT.T,
            eye-GAMMA*PS.T
        ],axis=1)

        Aeq = np.vstack([
            flow,
            np.r_[dis,np.zeros(N)]
        ])

        beq = np.r_[
            (1-GAMMA)*mu,budget
        ]

        bounds = []

        for sign in [1.,-1.]:

            lp = linprog(
                sign*objective,
                A_eq=Aeq,
                b_eq=beq,
                bounds=(0,None),
                method="highs",
                options={
                    "primal_feasibility_tolerance":1e-10,
                    "dual_feasibility_tolerance":1e-10
                }
            )

            assert lp.success, lp.message

            assert np.max(
                np.abs(Aeq@lp.x-beq)
            )<1e-8

            xt,xs = lp.x[:N],lp.x[N:]

            p = np.divide(
                xt,xt+xs,
                out=np.full(N,PROB),
                where=(xt+xs)>1e-15
            )

            cost,usage,_ = assess(p)

            assert abs(usage-budget)<1e-7

            assert np.isclose(
                cost,
                objective@lp.x/(1-GAMMA),
                atol=1e-5
            )

            bounds.append(cost)

        best,worst = bounds

        assert best <= fixed_cost+1e-5
        assert best <= adv_cost+1e-5
        assert worst >= fixed_cost-1e-5

        rows.append({
            "sku":sku,
            "mean_train_demand":demand.mean(),
            "teacher_level":level,
            "student_level":level+2,
            "environment":label,
            "teacher_usage":budget,
            "fixed_cost":fixed_cost,
            "optimal_cost":best,
            "advantage_cost":adv_cost,
            "worst_cost":worst,
            "no_guidance_cost":no_cost,
            "frozen_teacher_cost":frozen_cost,
            "optimal_saving_pct":
                100*(fixed_cost-best)/fixed_cost,
            "advantage_saving_pct":
                100*(fixed_cost-adv_cost)/fixed_cost,
            "allocation_range_pct":
                100*(worst-best)/fixed_cost
        })

    print(
        f"[SKU DONE] {sku}: "
        f"teacher={level}, student={level+2}",
        flush=True
    )

results = pd.DataFrame(rows)

# Cross-check the original SKU against E4.9.
primary = results[
    (results.sku=="FOODS_3_570_TX_1_evaluation")
    & (results.environment=="regime_switching")
]

assert len(primary)==1

assert np.isclose(
    primary.optimal_saving_pct.iloc[0],
    7.10636,
    atol=5e-5
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

wide = results.pivot(
    index="sku",
    columns="environment",
    values="optimal_saving_pct"
)

wide["switching_minus_best_stationary"] = (
    wide.regime_switching
    - wide[[
        "stationary_low","stationary_high"
    ]].max(axis=1)
)

wide.to_csv(
    OUT/"sku_comparison.csv"
)

print("\n=== OPTIMAL ALLOCATION SAVINGS (%) ===")
print(wide.round(5).to_string())

print("\n=== MEAN BY ENVIRONMENT ===")
print(
    results.groupby("environment")[
        [
            "optimal_saving_pct",
            "advantage_saving_pct",
            "allocation_range_pct"
        ]
    ].mean().round(5).to_string()
)

print("\n=== SWITCHING WINS ===")
print(
    (wide.switching_minus_best_stationary>1e-6).sum(),
    "/",N_SKU
)

print("\n=== MIN/MAX SWITCHING SAVINGS ===")
print(wide.regime_switching.agg(["min","max"]))

(OUT/"manifest.json").write_text(
    json.dumps({
        "n_sku":N_SKU,
        "sku_ids":ids,
        "selection":"training-only top candidates",
        "student_offset":2,
        "demand_scales":[.75,1.50],
        "persistence":RHO,
        "fixed_probability":PROB
    },indent=2)
)

print("\n[MULTI-SKU DONE]",OUT)
