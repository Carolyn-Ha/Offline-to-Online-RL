from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("results/e4_m5")
OUT = ROOT / "e44_exact_utility"

df = pd.read_csv(
    ROOT / "e41_preprocess/demand_series.csv"
)

demand = df.loc[
    df.split == "train", "demand"
].to_numpy(dtype=int)

dp = pd.read_csv(
    ROOT / "e42_inventory_dp/state_utility.csv"
)

CAP = 40
MAX_ORDER = 30
GAMMA = .99
C, H, P = 1., .5, 5.

states = np.arange(CAP + 1)

def base_stock(level):
    return np.minimum(
        np.maximum(level - states, 0),
        MAX_ORDER
    ).astype(int)

teacher = base_stock(8)

dp_teacher = dp.loc[
    dp.demand_scale == 1
].sort_values("inventory").teacher_action.to_numpy()

assert np.array_equal(teacher, dp_teacher)

# E4.4-A: Synthetic logged experience.
# All demand samples come from the training period.
rng = np.random.default_rng(42)

counts = np.zeros(
    (CAP + 1, MAX_ORDER + 1),
    dtype=np.int64
)

inventory = 0

for t in range(50100):

    target = 8 + rng.choice(
        [-4, -2, 0, 2, 4],
        p=[.05, .10, .70, .10, .05]
    )

    order = int(np.clip(
        target - inventory,
        0,
        min(MAX_ORDER, CAP - inventory)
    ))

    if t >= 100:
        counts[inventory, order] += 1

    d = int(rng.choice(demand))

    inventory = max(
        inventory + order - d, 0
    )

assert counts.sum() == 50000

state_counts = counts.sum(axis=1)
teacher_counts = counts[states, teacher]

joint = teacher_counts / counts.sum()

conditional = np.divide(
    teacher_counts,
    state_counts,
    out=np.full(CAP + 1, np.nan),
    where=state_counts > 0
)

print("\n=== OFFLINE SUPPORT ===")

print(pd.DataFrame({
    "inventory": states,
    "teacher_action": teacher,
    "state_count": state_counts,
    "teacher_count": teacher_counts,
    "joint_support": joint,
    "conditional_support": conditional
}).query("state_count > 0")
  .round(5).to_string(index=False))


# E4.4-B: Exact evaluation in the shifted model.
def build_model(samples):

    d, n = np.unique(
        samples, return_counts=True
    )

    prob = n / n.sum()

    tr = np.zeros((CAP + 1, CAP + 1))
    cost = np.zeros(CAP + 1)

    for y in states:

        remaining = np.maximum(y - d, 0)
        shortage = np.maximum(d - y, 0)

        tr[y] = np.bincount(
            remaining,
            weights=prob,
            minlength=CAP + 1
        )

        cost[y] = np.sum(
            prob * (
                H * remaining
                + P * shortage
            )
        )

    assert np.allclose(tr.sum(axis=1), 1)

    return tr, cost


def evaluate(policy, tr, cost):

    y = states + policy

    transition = tr[y]
    immediate = C * policy + cost[y]

    value = np.linalg.solve(
        np.eye(CAP + 1)
        - GAMMA * transition,
        immediate
    )

    return value, transition


def action_values(policy, v, tr, cost):

    y = states + policy

    return (
        C * policy
        + cost[y]
        + GAMMA * (tr[y] @ v)
    )


def discounted_occupancy(transition):

    initial = np.zeros(CAP + 1)
    initial[0] = 1

    occupancy = np.linalg.solve(
        np.eye(CAP + 1)
        - GAMMA * transition.T,
        (1 - GAMMA) * initial
    )

    assert np.isclose(occupancy.sum(), 1)
    assert occupancy.min() > -1e-9

    return np.maximum(occupancy, 0)


def correlation(x, y):

    if len(x) < 3:
        return np.nan

    if np.ptp(x) < 1e-12:
        return np.nan

    if np.ptp(y) < 1e-10:
        return np.nan

    return float(spearmanr(x, y)[0])


summary = []
details = []

for scale in [.75, 1., 1.25, 1.5, 2.]:

    shifted = np.floor(
        demand * scale + .5
    ).astype(int)

    tr, cost = build_model(shifted)

    for level in [6, 10]:

        student = base_stock(level)

        v_student, student_transition = evaluate(
            student, tr, cost
        )

        v_teacher, _ = evaluate(
            teacher, tr, cost
        )

        q_student = action_values(
            student, v_student, tr, cost
        )

        q_teacher = action_values(
            teacher, v_student, tr, cost
        )

        assert np.allclose(
            q_student, v_student
        )

        benefit = q_student - q_teacher

        occupancy = discounted_occupancy(
            student_transition
        )

        # Compare states with adequate offline coverage
        # that are reachable under the student policy.
        valid = (
            (state_counts >= 20)
            & (occupancy > 1e-8)
        )

        # Separate states in which imitation
        # actually changes the action.
        informative = valid & (
            student != teacher
        )

        for score_name, score in [
            ("joint", joint),
            ("conditional", conditional)
        ]:

            summary.append({
                "scale": scale,
                "student_level": level,
                "score": score_name,
                "teacher_cost_I0": v_teacher[0],
                "student_cost_I0": v_student[0],
                "teacher_policy_benefit_I0":
                    v_student[0] - v_teacher[0],
                "mean_action_benefit":
                    occupancy @ benefit,
                "positive_benefit_mass":
                    occupancy[benefit > 1e-8].sum(),
                "offline_coverage":
                    occupancy[valid].sum(),
                "covered_states": valid.sum(),
                "informative_states":
                    informative.sum(),
                "rho_all_covered":
                    correlation(
                        score[valid],
                        benefit[valid]
                    ),
                "rho_action_disagreement":
                    correlation(
                        score[informative],
                        benefit[informative]
                    )
            })

        for i in states:
            details.append({
                "scale": scale,
                "student_level": level,
                "inventory": i,
                "teacher_action": teacher[i],
                "student_action": student[i],
                "joint_support": joint[i],
                "conditional_support": conditional[i],
                "state_count": state_counts[i],
                "student_occupancy": occupancy[i],
                "exact_teacher_benefit": benefit[i],
                "covered": bool(valid[i])
            })

summary = pd.DataFrame(summary)

OUT.mkdir(parents=True, exist_ok=False)

summary.to_csv(
    OUT / "utility_summary.csv", index=False
)

pd.DataFrame(details).to_csv(
    OUT / "state_utility.csv", index=False
)

np.save(OUT / "offline_counts.npy", counts)

(OUT / "manifest.json").write_text(
    json.dumps({
        "seed": 42,
        "logged_transitions": 50000,
        "teacher_base_stock": 8,
        "student_base_stocks": [6, 10],
        "behavior_targets": [4, 6, 8, 10, 12],
        "behavior_probabilities":
            [.05, .10, .70, .10, .05],
        "minimum_state_count": 20,
        "gamma": GAMMA,
        "capacity": CAP
    }, indent=2)
)

print("\n=== EXACT UTILITY RESULTS ===")

print(summary.round(5).to_string(index=False))

print("\n[EXACT UTILITY AUDIT DONE]", OUT)
