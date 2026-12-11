import __main__
import gc
from pathlib import Path

import d4rl
import gym
import numpy as np
import pandas as pd
import torch

from algorithms.finetune.cal_ql import (
    Scalar,
    TanhGaussianPolicy,
    FullyConnectedQFunction,
    compute_mean_std,
    normalize_states,
)

__main__.Scalar = Scalar

# --------------------------------------------------
# Configuration
# --------------------------------------------------
SEED = 42
DEVICE = "cpu"
BATCH_SIZE = 256

TEACHER_STEP = 59999
STUDENT_STEPS = [69999, 89999, 99999]

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e1_5")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def spearman(x, y):
    x = pd.Series(x)
    y = pd.Series(y)
    return x.corr(y, method="spearman")


def partial_rank_corr(x, y, z):
    """Rank-based partial correlation controlling for z."""
    x = pd.Series(x).rank().to_numpy()
    y = pd.Series(y).rank().to_numpy()
    z = pd.Series(z).rank().to_numpy()

    design = np.column_stack([
        np.ones(len(z)), z
    ])

    bx = np.linalg.lstsq(design, x, rcond=None)[0]
    by = np.linalg.lstsq(design, y, rcond=None)[0]

    rx = x - design @ bx
    ry = y - design @ by

    return np.corrcoef(rx, ry)[0, 1]


def predict_actions(actor, states):
    outputs = []

    with torch.no_grad():
        for start in range(0, len(states), BATCH_SIZE):
            batch = states[start:start + BATCH_SIZE]

            actions, _ = actor(
                batch, deterministic=True
            )
            outputs.append(actions.cpu().numpy())

    return np.concatenate(outputs)


def predict_q(critic, states, actions):
    outputs = []

    with torch.no_grad():
        for start in range(0, len(states), BATCH_SIZE):
            end = start + BATCH_SIZE

            values = critic(
                states[start:end],
                actions[start:end]
            )
            outputs.append(values.cpu().numpy())

    return np.concatenate(outputs)


# --------------------------------------------------
# 1. Load E1.5-B/C2 results
# --------------------------------------------------
print("[1/6] Loading prior results...", flush=True)

df = pd.read_csv(OUT / "support_benefit.csv")

required = [
    "raw_index",
    "teacher_knn_distance",
    "support_quantile",
    "estimated_benefit",
]

required += [
    f"teacher_action_{j}" for j in range(3)
]
required += [
    f"student_action_{j}" for j in range(3)
]

missing = [x for x in required if x not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

indices = df["raw_index"].to_numpy(dtype=np.int64)
support = df["teacher_knn_distance"].to_numpy()
quantiles = df["support_quantile"].to_numpy()

teacher_actions = df[
    [f"teacher_action_{j}" for j in range(3)]
].to_numpy(dtype=np.float32)

assert len(df) == 1500
assert np.isfinite(support).all()

print("States:", len(df), flush=True)

# --------------------------------------------------
# 2. Reproduce normalization and states
# --------------------------------------------------
print("[2/6] Loading Hopper states...", flush=True)

env = gym.make("hopper-medium-v2")

ql_dataset = d4rl.qlearning_dataset(env)

state_mean, state_std = compute_mean_std(
    ql_dataset["observations"],
    eps=1e-3
)

del ql_dataset
gc.collect()

raw_dataset = env.get_dataset()
raw_states = raw_dataset["observations"]

assert indices.min() >= 0
assert indices.max() < len(raw_states)

normalized = normalize_states(
    raw_states[indices],
    state_mean,
    state_std
)

states = torch.as_tensor(
    normalized.copy(),
    dtype=torch.float32,
    device=DEVICE
)

del raw_dataset, raw_states, normalized
gc.collect()

obs_dim = states.shape[1]
act_dim = teacher_actions.shape[1]
max_action = float(env.action_space.high[0])

# --------------------------------------------------
# 3. Load teacher critics
# --------------------------------------------------
print("[3/6] Loading frozen 60k critics...", flush=True)

teacher_ckpt = torch.load(
    BASE / f"checkpoint_{TEACHER_STEP}.pt",
    map_location=DEVICE
)

q1 = FullyConnectedQFunction(obs_dim, act_dim)
q2 = FullyConnectedQFunction(obs_dim, act_dim)

q1.load_state_dict(teacher_ckpt["critic1"])
q2.load_state_dict(teacher_ckpt["critic2"])

q1.eval()
q2.eval()

teacher_actions_t = torch.as_tensor(
    teacher_actions,
    dtype=torch.float32
)

q1_teacher = predict_q(
    q1, states, teacher_actions_t
)
q2_teacher = predict_q(
    q2, states, teacher_actions_t
)

q_teacher = np.minimum(
    q1_teacher, q2_teacher
)

# Confirm frozen-teacher Q values match E1.5-B.
teacher_error = np.max(np.abs(
    q_teacher - df["q_teacher"].to_numpy()
))

print("Teacher Q reproduction error:", teacher_error)

if teacher_error > 1e-3:
    raise RuntimeError(
        "Teacher Q reproduction failed."
    )

del teacher_ckpt
gc.collect()

# --------------------------------------------------
# 4. Evaluate alternative students
# --------------------------------------------------
print("[4/6] Evaluating student checkpoints...", flush=True)

all_results = []
overall_rows = []
quantile_rows = []

for step in STUDENT_STEPS:

    print(
        f"\n--- Student checkpoint {step} ---",
        flush=True
    )

    checkpoint_path = BASE / f"checkpoint_{step}.pt"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    student_ckpt = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    student = TanhGaussianPolicy(
        obs_dim, act_dim, max_action
    )

    student.load_state_dict(student_ckpt["actor"])
    student.eval()

    student_actions = predict_actions(student, states)

    # Verify 100k actor reproduces E1.5-B.
    if step == 99999:
        old_actions = df[
            [f"student_action_{j}" for j in range(act_dim)]
        ].to_numpy(dtype=np.float32)

        action_error = np.max(
            np.abs(student_actions - old_actions)
        )

        print("100k action reproduction error:",
              action_error)

        if action_error > 1e-4:
            raise RuntimeError(
                "100k student action reproduction failed."
            )

    student_actions_t = torch.as_tensor(
        student_actions,
        dtype=torch.float32
    )

    q1_student = predict_q(
        q1, states, student_actions_t
    )
    q2_student = predict_q(
        q2, states, student_actions_t
    )

    q_student = np.minimum(
        q1_student, q2_student
    )

    # Critic-specific relative action values.
    delta_q1 = q1_teacher - q1_student
    delta_q2 = q2_teacher - q2_student

    # Same benefit definition as E1.5-B.
    benefit = q_teacher - q_student

    action_distance = np.linalg.norm(
        teacher_actions - student_actions,
        axis=1
    )

    # Agreement between critic action rankings.
    agreement = (
        (np.sign(delta_q1) == np.sign(delta_q2))
        & (delta_q1 != 0)
        & (delta_q2 != 0)
    ).astype(int)

    disagreement = np.abs(
        delta_q1 - delta_q2
    )

    # Reproduce prior 100k benefit.
    if step == 99999:
        benefit_error = np.max(np.abs(
            benefit
            - df["estimated_benefit"].to_numpy()
        ))

        print("100k benefit reproduction error:",
              benefit_error)

        if benefit_error > 1e-3:
            raise RuntimeError(
                "100k benefit reproduction failed."
            )

    # Save state-level results.
    result = pd.DataFrame({
        "student_step": step + 1,
        "raw_index": indices,
        "support_quantile": quantiles,
        "teacher_knn_distance": support,
        "estimated_benefit": benefit,
        "action_distance": action_distance,
        "delta_q1": delta_q1,
        "delta_q2": delta_q2,
        "critic_sign_agreement": agreement,
        "delta_disagreement": disagreement,
        "q_teacher": q_teacher,
        "q_student": q_student,
    })

    assert np.isfinite(
        result.select_dtypes(
            include=[np.number]
        ).to_numpy()
    ).all()

    all_results.append(result)

    # Global diagnostics.
    overall_rows.append({
        "student_step": step + 1,
        "n": len(result),
        "mean_benefit": benefit.mean(),
        "median_benefit": np.median(benefit),
        "negative_rate": (benefit < 0).mean(),
        "mean_action_distance": action_distance.mean(),
        "sign_agreement": agreement.mean(),
        "mean_delta_disagreement": disagreement.mean(),
        "support_benefit_rho": spearman(
            support, benefit
        ),
        "support_disagreement_rho": spearman(
            support, disagreement
        ),
        "support_action_distance_rho": spearman(
            support, action_distance
        ),
        "partial_support_benefit_rho": partial_rank_corr(
            support, benefit, action_distance
        ),
        "partial_support_disagreement_rho": partial_rank_corr(
            support, disagreement, action_distance
        ),
        "delta_q1_q2_corr": np.corrcoef(
            delta_q1, delta_q2
        )[0, 1],
    })

    # Support-conditional results.
    for group in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        mask = quantiles == group

        quantile_rows.append({
            "student_step": step + 1,
            "support_quantile": group,
            "n": int(mask.sum()),
            "mean_support": support[mask].mean(),
            "mean_benefit": benefit[mask].mean(),
            "negative_rate": (benefit[mask] < 0).mean(),
            "mean_action_distance":
                action_distance[mask].mean(),
            "sign_agreement": agreement[mask].mean(),
            "mean_delta_disagreement":
                disagreement[mask].mean(),
        })

    del student, student_ckpt
    gc.collect()

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------
print("\n[5/6] Saving results...", flush=True)

long_df = pd.concat(
    all_results, ignore_index=True
)

overall = pd.DataFrame(overall_rows)
by_quantile = pd.DataFrame(quantile_rows)

long_df.to_csv(
    OUT / "c3_all_student_results.csv",
    index=False
)

overall.to_csv(
    OUT / "c3_student_summary.csv",
    index=False
)

by_quantile.to_csv(
    OUT / "c3_support_quantiles.csv",
    index=False
)

# --------------------------------------------------
# 6. Print summaries
# --------------------------------------------------
print("\n=== E1.5-C3 Overall Results ===")
print(overall.to_string(index=False))

print("\n=== E1.5-C3 Support Quantiles ===")
print(by_quantile.to_string(index=False))

print("\nSaved:")
print(OUT / "c3_all_student_results.csv")
print(OUT / "c3_student_summary.csv")
print(OUT / "c3_support_quantiles.csv")

print("\n[6/6] E1.5-C3 completed.")

env.close()
