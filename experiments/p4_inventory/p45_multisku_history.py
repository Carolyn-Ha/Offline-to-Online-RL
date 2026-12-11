from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path("results/e4_m5")

OUT = Path(
    "results/p4_inventory/p45_multisku_history_v1"
)

src = Path(
    "experiments/p4_inventory/p42_history.py"
)

source = src.read_text()

anchor = "\nresults = pd.DataFrame(rows)"

assert source.count(anchor) == 1

s = source.split(anchor, 1)[0]


def replace(old, new):

    global s

    assert s.count(old) == 1, old

    s = s.replace(old, new, 1)


# Use each SKU's training demand.

replace(
    'demand = ns["demand"]',
    'demand = np.asarray(sku_demand, dtype=int)'
)

# Reproduce the E4.10 training-only
# teacher selection procedure.

replace(
    'build_model = ns["build_model"]',
    '''build_model = ns["build_model"]

C = ns["C"]
Hcost = ns["H"]
P = ns["P"]

remaining = np.maximum(
    states[:,None]-demand[None,:], 0
)

shortage = np.maximum(
    demand[None,:]-states[:,None], 0
)

g = (
    C*states
    + (Hcost-GAMMA*C)*remaining.mean(axis=1)
    + P*shortage.mean(axis=1)
)

teacher_level = int(np.argmin(g))
student_level = teacher_level+2

assert student_level <= ns["MAX_ORDER"]

teacher = ns["base_stock"](teacher_level)
student = ns["base_stock"](student_level)

teacher_action = teacher.argmax(axis=1)

# Check training teacher optimality.

T0,R0 = build_model(demand)

vt,_ = ns["evaluate"](teacher,T0,R0)

Q0 = R0+GAMMA*np.einsum(
    "san,n->sa",T0,vt
)

feasible = (
    states[:,None]+ns["actions"][None,:]
    <= ns["CAP"]
)

Q0[~feasible] = np.inf

np.testing.assert_allclose(
    vt,Q0.min(axis=1),
    atol=1e-6,rtol=0
)
'''
)

# Original SKU support scores are unnecessary
# for the history experiment.

start = s.index("\ncounts = np.load(")

end = s.index("\nrows = []", start)

s = (
    s[:start]
    + "\nactive = disagreement > 0\n"
    + s[end:]
)

replace(
    "for L in [1, 2, 4, 6]:",
    "for L in [1, 4]:"
)

# Evaluate the perfect-information heuristic
# at the same teacher usage budget.

replace(
    "    for error in [.10, .25, .50]:",
    '''    def oracle_budget_error(intercept):

        p = expit(intercept+2*advantage)

        return assess(p)[1]-budget

    oracle_intercept = brentq(
        oracle_budget_error,-100.,100.
    )

    oracle_cost,oracle_usage,_,_ = assess(
        expit(oracle_intercept+2*advantage)
    )

    assert abs(oracle_usage-budget)<1e-8

    oracle_saving = (
        100*(fixed_cost-oracle_cost)
        /fixed_cost
    )

    for error in [.25, .50]:'''
)

replace(
    '"saving_vs_fixed_pct":saving,',
    '''"saving_vs_fixed_pct":saving,
                "oracle_saving_pct":oracle_saving,'''
)

compiled = compile(
    s, "p45_history_reused", "exec"
)

# Reuse the original E4.10 SKU selection.

candidates = pd.read_csv(
    ROOT/"e41_preprocess/sku_candidates.csv"
)

selected = candidates.sort_values(
    ["selection_score","id"]
).head(10)

ids = selected.id.tolist()

assert len(set(ids)) == 10

# Cross-check the existing E4.10 manifest.

manifest = json.loads(
    (ROOT/"e410_multisku/manifest.json").read_text()
)

assert set(ids) == set(manifest["sku_ids"])

train_days = [
    f"d_{i}" for i in range(1001,1501)
]

series = {}

for chunk in pd.read_csv(
    "data/m5/sales_train_evaluation.csv",
    usecols=["id"]+train_days,
    chunksize=500,
):

    for _,row in chunk[
        chunk.id.isin(ids)
    ].iterrows():

        series[row.id] = row[
            train_days
        ].to_numpy(dtype=int)

assert set(series) == set(ids)

OUT.mkdir(parents=True,exist_ok=False)

all_rows = []

for i,sku in enumerate(ids):

    print(
        f"\n===== SKU {i+1}/10: {sku} =====",
        flush=True
    )

    scope = {
        "sku_demand":series[sku],
        "sku_id":sku,
    }

    exec(compiled,scope)

    d = pd.DataFrame(scope["rows"])

    assert len(d)==12

    assert d.matching_error.max()<1e-8

    d["sku"] = sku
    d["teacher_level"] = scope["teacher_level"]
    d["student_level"] = scope["student_level"]

    keys = [
        "persistence",
        "observation_error",
    ]

    wide = d.pivot(
        index=keys,
        columns="history_length",
        values="discounted_cost",
    )

    negative = (
        (wide.index.get_level_values(
            "persistence"
        )==.5)
        | (wide.index.get_level_values(
            "observation_error"
        )==.5)
    )

    np.testing.assert_allclose(
        wide.loc[negative,1],
        wide.loc[negative,4],
        atol=1e-5,rtol=1e-8,
    )

    d.to_csv(
        OUT/f"sku_{i+1:02d}.csv",
        index=False,
    )

    all_rows.append(d)

    pd.concat(all_rows).to_csv(
        OUT/"partial_results.csv",
        index=False,
    )

    print(
        f"[SKU PASS] {sku}, "
        f"teacher={scope['teacher_level']}, "
        f"student={scope['student_level']}",
        flush=True,
    )

results = pd.concat(
    all_rows,ignore_index=True
)

assert len(results)==120

keys = [
    "persistence",
    "observation_error",
    "history_length",
]

# Reproduce the original P4.2 SKU results.

primary = results[
    results.sku==
    "FOODS_3_570_TX_1_evaluation"
]

reference = pd.read_csv(
    "results/p4_inventory/"
    "p42_history_v1/all_results.csv"
)

check = primary.merge(
    reference[keys+["discounted_cost"]],
    on=keys,
    suffixes=("","_reference"),
    validate="one_to_one",
)

assert len(check)==12

np.testing.assert_allclose(
    check.discounted_cost,
    check.discounted_cost_reference,
    atol=1e-5,rtol=1e-8,
)

print("[PASS] Original P4.2 reproduction")

wide = results.pivot(
    index=[
        "sku",
        "persistence",
        "observation_error",
    ],
    columns="history_length",
    values="saving_vs_fixed_pct",
)

wide = wide.rename(columns={
    1:"L1_savings",
    4:"L4_savings",
})

wide["history_gain_pp"] = (
    wide.L4_savings-wide.L1_savings
)

wide = wide.reset_index()

summary = wide.groupby([
    "persistence",
    "observation_error",
])["history_gain_pp"].agg([
    "mean",
    "median",
    "min",
    "max",
])

positive = wide[
    (wide.persistence>.5)
    & (wide.observation_error==.25)
]

print("\n===== HISTORY GAIN BY SKU =====")

print(
    positive.round(6).to_string(index=False)
)

print("\n===== MEAN HISTORY GAIN (PP) =====")

print(summary.round(6).to_string())

print(
    "\nPOSITIVE HISTORY GAINS:",
    int((positive.history_gain_pp>1e-6).sum()),
    "/",len(positive)
)

print("\nMAX MATCHING ERROR:",
      results.matching_error.max())

results.to_csv(
    OUT/"all_results.csv",
    index=False,
)

wide.to_csv(
    OUT/"history_gain.csv",
    index=False,
)

summary.to_csv(
    OUT/"summary.csv",
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "n_sku":len(ids),
        "sku_ids":ids,
        "history_lengths":[1,4],
        "observation_errors":[.25,.5],
        "evaluation":"exact sparse augmented MDP",
        "source_sha256":hashlib.sha256(
            source.encode()
        ).hexdigest(),
        "original_p42_reproduction":True,
        "negative_controls":True,
    },indent=2)
)

print("\nALL P4.5-A CHECKS PASSED")
