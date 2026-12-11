from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import rankdata

ROOT = Path("results/e4_m5")
OUT = ROOT / "e46_matched_guidance"

df = pd.read_csv(
    ROOT / "e41_preprocess/demand_series.csv"
)

demand = df.loc[
    df.split == "train", "demand"
].to_numpy(dtype=int)

counts = np.load(
    ROOT / "e44_exact_utility/offline_counts.npy"
)

CAP = 40
MAX_ORDER = 30
GAMMA = .99
C, H, P = 1., .5, 5.
FIXED_PROB = .5
N_SHUFFLES = 30
SLOPE = 2.

S = CAP + 1
A = MAX_ORDER + 1

states = np.arange(S)
actions = np.arange(A)

post = states[:, None] + actions[None, :]
feasible = post <= CAP
post = np.minimum(post, CAP)

eye = np.eye(S)
initial = np.zeros(S)
initial[0] = 1.


def base_stock(level):
    a = np.clip(level - states, 0, MAX_ORDER)
    policy = np.zeros((S, A))
    policy[states, a] = 1.
    return policy


teacher = base_stock(8)
teacher_action = teacher.argmax(axis=1)

students = {
    "level6": base_stock(6),
    "level10": base_stock(10),
    "mixed6_10":
        .5 * base_stock(6) + .5 * base_stock(10)
}

teacher_counts = counts[states, teacher_action]

joint = (teacher_counts + .5) / (
    counts.sum() + .5 * S * A
)

conditional = (teacher_counts + .5) / (
    counts.sum(axis=1) + .5 * A
)


def build_model(samples):

    d, n = np.unique(samples, return_counts=True)
    prob = n / n.sum()

    tr = np.zeros((S, S))
    cost = np.zeros(S)

    for y in states:
        rem = np.maximum(y - d, 0)
        short = np.maximum(d - y, 0)

        tr[y] = np.bincount(
            rem, weights=prob, minlength=S
        )

        cost[y] = prob @ (H * rem + P * short)

    T = tr[post]
    R = C * actions[None, :] + cost[post]

    return T, R


def evaluate(policy, T, R):

    assert np.allclose(policy.sum(axis=1), 1)
    assert np.all(policy[~feasible] == 0)

    transition = np.einsum(
        "sa,san->sn", policy, T
    )

    immediate = np.sum(policy * R, axis=1)

    value = np.linalg.solve(
        eye - GAMMA * transition,
        immediate
    )

    occupancy = np.linalg.solve(
        eye - GAMMA * transition.T,
        (1-GAMMA) * initial
    )

    assert np.isclose(occupancy.sum(), 1)

    return value, occupancy


def standardized_rank(score, active):

    z = np.zeros(S)
    ranks = rankdata(score[active])

    if ranks.std() > 1e-12:
        z[active] = (
            ranks - ranks.mean()
        ) / ranks.std()

    return z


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

        active = disagreement > 0

        v_student, _ = evaluate(student, T, R)

        Q = R + GAMMA * np.einsum(
            "san,n->sa", T, v_student
        )

        benefit = (
            v_student - Q[states, teacher_action]
        )

        def assess(p):

            policy = (
                p[:, None] * teacher
                + (1-p[:, None]) * student
            )

            value, occ = evaluate(policy, T, R)

            # Discounted probability that guidance
            # actually replaces a different action.
            usage = occ @ (p * disagreement)

            return value[0], float(usage)

        fixed_cost, target_usage = assess(
            np.full(S, FIXED_PROB)
        )

        def add(method, p, replicate=0):

            cost, usage = assess(p)

            rows.append({
                "scale": scale,
                "student": name,
                "method": method,
                "replicate": replicate,
                "discounted_cost": cost,
                "normalized_cost": (1-GAMMA)*cost,
                "teacher_usage": usage,
                "fixed_usage_target": target_usage,
                "saving_vs_fixed_pct":
                    100*(fixed_cost-cost)/fixed_cost
            })

        def matched_probability(score):

            z = standardized_rank(score, active)

            def probability(intercept):
                return expit(intercept + SLOPE*z)

            def error(intercept):
                _, usage = assess(
                    probability(intercept)
                )
                return usage - target_usage

            intercept = brentq(error, -50., 50.)

            p = probability(intercept)

            _, usage = assess(p)

            assert abs(usage-target_usage) < 1e-8

            return p

        add("no_guidance", np.zeros(S))
        add("frozen_teacher", np.ones(S))
        add("fixed", np.full(S, FIXED_PROB))

        add(
            "joint_support",
            matched_probability(joint)
        )

        add(
            "conditional_support",
            matched_probability(conditional)
        )

        add(
            "exact_advantage",
            matched_probability(benefit)
        )

        rng = np.random.default_rng(42000)

        for rep in range(N_SHUFFLES):

            for label, score in [
                ("joint_shuffled", joint),
                ("conditional_shuffled", conditional)
            ]:

                shuffled = score.copy()

                shuffled[active] = rng.permutation(
                    score[active]
                )

                add(
                    label,
                    matched_probability(shuffled),
                    rep
                )


results = pd.DataFrame(rows)

summary = results.groupby(
    ["scale", "student", "method"],
    as_index=False
).agg(
    discounted_cost=("discounted_cost", "mean"),
    teacher_usage=("teacher_usage", "mean"),
    saving_vs_fixed_pct=("saving_vs_fixed_pct", "mean")
)

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT / "all_results.csv", index=False
)

summary.to_csv(
    OUT / "summary.csv", index=False
)

(OUT / "manifest.json").write_text(
    json.dumps({
        "gamma": GAMMA,
        "fixed_probability": FIXED_PROB,
        "rank_logistic_slope": SLOPE,
        "shuffle_replicates": N_SHUFFLES,
        "matching_target":
            "discounted action-changing teacher usage",
        "students": list(students),
        "teacher_level": 8,
        "demand_scales": [.75, 1., 1.25, 1.5, 2.]
    }, indent=2)
)

print("\n=== SAVINGS VS MATCHED FIXED (%) ===")

print(
    summary.pivot(
        index=["scale", "student"],
        columns="method",
        values="saving_vs_fixed_pct"
    ).round(4).to_string()
)

matched = results[
    ~results.method.isin([
        "no_guidance",
        "frozen_teacher"
    ])
]

print("\n=== MAX MATCHING ERROR ===")

print(
    (
        matched.teacher_usage
        - matched.fixed_usage_target
    ).abs().max()
)

print("\n=== MEAN BY METHOD ===")

print(
    summary.groupby("method")[
        "saving_vs_fixed_pct"
    ].mean().round(4).to_string()
)

print("\n[MATCHED GUIDANCE DONE]", OUT)
