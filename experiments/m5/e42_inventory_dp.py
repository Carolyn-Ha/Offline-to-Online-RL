from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/e4_m5")
OUT = ROOT / "e42_inventory_dp"

df = pd.read_csv(
    ROOT / "e41_preprocess/demand_series.csv"
)

demand_train = df.loc[
    df.split == "train", "demand"
].to_numpy(dtype=int)

CAP = 40
MAX_ORDER = 30
C = 1.0
H = 0.5
PENALTY = 5.0
GAMMA = 0.99
TOL = 1e-9

states = np.arange(CAP + 1)
actions = np.arange(MAX_ORDER + 1)

post = states[:, None] + actions[None, :]
feasible = post <= CAP
post = np.minimum(post, CAP)


def build_model(demand):
    d, counts = np.unique(demand, return_counts=True)
    prob = counts / counts.sum()

    transition = np.zeros((CAP + 1, CAP + 1))
    stock_cost = np.zeros(CAP + 1)

    for y in states:
        remaining = np.maximum(y - d, 0)
        shortage = np.maximum(d - y, 0)

        transition[y] = np.bincount(
            remaining,
            weights=prob,
            minlength=CAP + 1
        )

        stock_cost[y] = np.sum(
            prob * (
                H * remaining
                + PENALTY * shortage
            )
        )

    assert np.allclose(
        transition.sum(axis=1), 1
    )

    return transition, stock_cost


def q_values(v, transition, stock_cost):
    future = stock_cost + GAMMA * (transition @ v)

    q = C * actions[None, :] + future[post]
    q[~feasible] = np.inf

    return q


def solve_dp(transition, stock_cost):
    v = np.zeros(CAP + 1)

    for iteration in range(10000):
        q = q_values(v, transition, stock_cost)
        v_new = q.min(axis=1)

        error = np.max(np.abs(v_new - v))
        v = v_new

        if error < TOL:
            break
    else:
        raise RuntimeError("DP failed to converge")

    q = q_values(v, transition, stock_cost)

    policy = q.argmin(axis=1)

    residual = np.max(
        np.abs(q.min(axis=1) - v)
    )

    assert residual < 1e-7

    return v, q, policy, iteration + 1


def evaluate_policy(policy, transition, stock_cost):
    y = states + policy

    assert (y <= CAP).all()
    assert (policy <= MAX_ORDER).all()

    policy_transition = transition[y]
    immediate_cost = C * policy + stock_cost[y]

    v = np.linalg.solve(
        np.eye(CAP + 1) - GAMMA * policy_transition,
        immediate_cost
    )

    return v


# Offline teacher: optimal under pre-shift demand model.
transition, stock_cost = build_model(demand_train)

v_teacher, _, teacher, iterations = solve_dp(
    transition, stock_cost
)

v_check = evaluate_policy(
    teacher, transition, stock_cost
)

assert np.max(np.abs(v_check - v_teacher)) < 1e-6

print("\n=== OFFLINE TEACHER ===")
print("Demand mean:", demand_train.mean())
print("DP iterations:", iterations)

print(pd.DataFrame({
    "inventory": states,
    "teacher_order": teacher,
    "order_up_to": states + teacher
}).to_string(index=False))

rows = []
state_rows = []

# Controlled shifts of the training demand distribution.
for scale in [0.75, 1.0, 1.25, 1.5, 2.0]:

    shifted = np.floor(
        demand_train * scale + 0.5
    ).astype(int)

    tr, sc = build_model(shifted)

    v_star, q_star, optimal, n_iter = solve_dp(
        tr, sc
    )

    v_frozen = evaluate_policy(
        teacher, tr, sc
    )

    regret = v_frozen - v_star

    # Cost-based one-action opportunity loss.
    action_gap = (
        q_star[states, teacher] - v_star
    )

    assert regret.min() >= -1e-6
    assert action_gap.min() >= -1e-6

    if scale == 1.0:
        assert np.max(np.abs(regret)) < 1e-6

    rows.append({
        "demand_scale": scale,
        "mean_demand": shifted.mean(),
        "teacher_cost_I0": v_frozen[0],
        "optimal_cost_I0": v_star[0],
        "regret_I0": regret[0],
        "relative_regret_I0_pct":
            100 * regret[0] / max(v_star[0], 1e-10),
        "mean_state_regret": regret.mean(),
        "mean_action_gap": action_gap.mean(),
        "action_agreement":
            np.mean(teacher == optimal),
        "dp_iterations": n_iter
    })

    for i in states:
        state_rows.append({
            "demand_scale": scale,
            "inventory": i,
            "teacher_action": teacher[i],
            "optimal_action": optimal[i],
            "teacher_cost": v_frozen[i],
            "optimal_cost": v_star[i],
            "policy_regret": regret[i],
            "action_gap": action_gap[i]
        })

summary = pd.DataFrame(rows)

OUT.mkdir(parents=True, exist_ok=False)

summary.to_csv(
    OUT / "shift_summary.csv", index=False
)

pd.DataFrame(state_rows).to_csv(
    OUT / "state_utility.csv", index=False
)

print("\n=== DEMAND SHIFT RESULTS ===")
print(summary.round(5).to_string(index=False))

print("\n[INVENTORY DP DONE]", OUT)
