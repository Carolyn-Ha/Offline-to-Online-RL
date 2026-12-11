import __main__
from pathlib import Path

import d4rl
import gym
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from algorithms.finetune.cal_ql import (
    Scalar,
    TanhGaussianPolicy,
    FullyConnectedQFunction,
    compute_mean_std,
    normalize_states,
)

__main__.Scalar = Scalar

SEED = 42
N_TRAIN = 30000
N_VAL = 1500
K = 10

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e1_5")
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load D4RL datasets
# --------------------------------------------------
print("[1/5] Loading Hopper dataset...", flush=True)

env = gym.make("hopper-medium-v2")

# Match the dataset used for Cal-QL normalization.
ql_dataset = d4rl.qlearning_dataset(env)
policy_mean, policy_std = compute_mean_std(
    ql_dataset["observations"], eps=1e-3
)

# Raw dataset retains terminal and timeout indicators.
raw = env.get_dataset()
observations = raw["observations"]
actions = raw["actions"]

N = len(observations)
obs_dim = observations.shape[1]
act_dim = actions.shape[1]

print("Raw transitions:", N, flush=True)

# --------------------------------------------------
# 2. Episode-level train/validation split
# --------------------------------------------------
print("[2/5] Creating episode split...", flush=True)

terminals = raw["terminals"].astype(bool)
timeouts = raw["timeouts"].astype(bool)

done = terminals | timeouts
ends = np.flatnonzero(done)

if len(ends) == 0 or ends[-1] != N - 1:
    ends = np.append(ends, N - 1)

starts = np.concatenate(([0], ends[:-1] + 1))

rng = np.random.default_rng(SEED)
episode_order = rng.permutation(len(starts))

n_train_episodes = int(0.8 * len(starts))
train_episodes = episode_order[:n_train_episodes]
val_episodes = episode_order[n_train_episodes:]

train_mask = np.zeros(N, dtype=bool)

for ep in train_episodes:
    train_mask[starts[ep]:ends[ep] + 1] = True

train_indices = np.flatnonzero(train_mask)
val_indices = np.flatnonzero(~train_mask)

train_sample = rng.choice(
    train_indices, size=N_TRAIN, replace=False
)
val_sample = rng.choice(
    val_indices, size=N_VAL, replace=False
)

assert len(np.intersect1d(train_sample, val_sample)) == 0

print("Episodes:", len(starts))
print("Train transitions:", len(train_indices))
print("Validation transitions:", len(val_indices))

# --------------------------------------------------
# 3. Load teacher, student, and critics
# --------------------------------------------------
print("[3/5] Loading models...", flush=True)

teacher_ckpt = torch.load(
    BASE / "checkpoint_59999.pt",
    map_location="cpu"
)
student_ckpt = torch.load(
    BASE / "checkpoint_99999.pt",
    map_location="cpu"
)

max_action = float(env.action_space.high[0])

teacher = TanhGaussianPolicy(obs_dim, act_dim, max_action)
student = TanhGaussianPolicy(obs_dim, act_dim, max_action)

q1 = FullyConnectedQFunction(obs_dim, act_dim)
q2 = FullyConnectedQFunction(obs_dim, act_dim)

teacher.load_state_dict(teacher_ckpt["actor"])
student.load_state_dict(student_ckpt["actor"])
q1.load_state_dict(teacher_ckpt["critic1"])
q2.load_state_dict(teacher_ckpt["critic2"])

for model in (teacher, student, q1, q2):
    model.eval()

# Normalize states for Cal-QL models.
val_states = normalize_states(
    observations[val_sample],
    policy_mean,
    policy_std
)

states = torch.as_tensor(val_states, dtype=torch.float32)

with torch.no_grad():
    a_t, _ = teacher(states, deterministic=True)
    a_s, _ = student(states, deterministic=True)

    q1_t = q1(states, a_t)
    q2_t = q2(states, a_t)
    q1_s = q1(states, a_s)
    q2_s = q2(states, a_s)

    q_t = torch.minimum(q1_t, q2_t)
    q_s = torch.minimum(q1_s, q2_s)

    benefit = (q_t - q_s).numpy()
    action_distance = torch.norm(
        a_t - a_s, dim=-1
    ).numpy()

a_teacher = a_t.numpy()
a_student = a_s.numpy()

# --------------------------------------------------
# 4. Fit kNN on raw state-action features
# --------------------------------------------------
print("[4/5] Computing kNN familiarity...", flush=True)

# Standardize using the full kNN training split.
train_obs = observations[train_indices]
train_act = actions[train_indices]

feature_mean = np.concatenate((
    train_obs.mean(axis=0),
    train_act.mean(axis=0)
))
feature_std = np.concatenate((
    train_obs.std(axis=0),
    train_act.std(axis=0)
)) + 1e-6

train_features = np.concatenate((
    observations[train_sample],
    actions[train_sample]
), axis=1)

teacher_features = np.concatenate((
    observations[val_sample],
    a_teacher
), axis=1)

student_features = np.concatenate((
    observations[val_sample],
    a_student
), axis=1)

train_features = (
    train_features - feature_mean
) / feature_std

teacher_features = (
    teacher_features - feature_mean
) / feature_std

student_features = (
    student_features - feature_mean
) / feature_std

knn = NearestNeighbors(
    n_neighbors=K,
    algorithm="auto",
    n_jobs=2
)
knn.fit(train_features)

teacher_distances, _ = knn.kneighbors(teacher_features)
student_distances, _ = knn.kneighbors(student_features)

teacher_support = teacher_distances.mean(axis=1)
student_support = student_distances.mean(axis=1)

# --------------------------------------------------
# 5. Save and analyze
# --------------------------------------------------
print("[5/5] Saving results...", flush=True)

df = pd.DataFrame({
    "raw_index": val_sample,
    "teacher_knn_distance": teacher_support,
    "student_knn_distance": student_support,
    "estimated_benefit": benefit,
    "action_distance": action_distance,
    "q_teacher": q_t.numpy(),
    "q_student": q_s.numpy(),
    "critic_disagreement_teacher":
        torch.abs(q1_t - q2_t).numpy(),
    "critic_disagreement_student":
        torch.abs(q1_s - q2_s).numpy(),
})

for j in range(act_dim):
    df[f"teacher_action_{j}"] = a_teacher[:, j]
    df[f"student_action_{j}"] = a_student[:, j]

df["support_quantile"] = pd.qcut(
    df["teacher_knn_distance"],
    q=5,
    labels=["Q1", "Q2", "Q3", "Q4", "Q5"]
)

df["negative_benefit"] = (
    df["estimated_benefit"] < 0
).astype(int)

summary = df.groupby(
    "support_quantile", observed=True
).agg(
    n=("estimated_benefit", "size"),
    mean_distance=("teacher_knn_distance", "mean"),
    mean_benefit=("estimated_benefit", "mean"),
    median_benefit=("estimated_benefit", "median"),
    negative_rate=("negative_benefit", "mean"),
    mean_action_distance=("action_distance", "mean"),
)

correlation = df[
    ["teacher_knn_distance", "estimated_benefit"]
].corr(method="spearman").iloc[0, 1]

assert np.isfinite(
    df.select_dtypes(include=[np.number]).to_numpy()
).all()

df.to_csv(OUT / "support_benefit.csv", index=False)
summary.to_csv(OUT / "benefit_by_quantile.csv")

print("\n=== E1.5-B Results ===")
print("Number of states:", len(df))
print("Mean estimated benefit:",
      df["estimated_benefit"].mean())
print("Negative benefit rate:",
      df["negative_benefit"].mean())
print("Mean teacher kNN distance:",
      df["teacher_knn_distance"].mean())
print("Spearman distance-benefit correlation:",
      correlation)

print("\n=== Support Quantiles ===")
print(summary.to_string())

print("\nSaved:")
print(OUT / "support_benefit.csv")
print(OUT / "benefit_by_quantile.csv")

env.close()
