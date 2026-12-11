import __main__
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

SEED = 42
N_STATES = 1500
DEVICE = "cpu"

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e1_5")
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)

# 1. Load exactly the same D4RL dataset type used in training.
env = gym.make("hopper-medium-v2")
dataset = d4rl.qlearning_dataset(env)

raw_states = dataset["observations"]
obs_dim = raw_states.shape[1]
act_dim = dataset["actions"].shape[1]

print("Dataset states:", raw_states.shape)

# 2. Reproduce training normalization.
state_mean, state_std = compute_mean_std(
    raw_states, eps=1e-3
)
normalized_states = normalize_states(
    raw_states, state_mean, state_std
)

# Pilot sampling only; this is not yet the E1 episode-held-out split.
indices = rng.choice(
    len(normalized_states),
    size=N_STATES,
    replace=False,
)

states = torch.as_tensor(
    normalized_states[indices],
    dtype=torch.float32,
    device=DEVICE,
)

# 3. Load checkpoints.
teacher_ckpt = torch.load(
    BASE / "checkpoint_59999.pt",
    map_location=DEVICE,
)
student_ckpt = torch.load(
    BASE / "checkpoint_99999.pt",
    map_location=DEVICE,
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

# 4. Calculate deterministic actions and critic estimates.
with torch.no_grad():
    a_t, _ = teacher(states, deterministic=True)
    a_s, _ = student(states, deterministic=True)

    q1_t = q1(states, a_t)
    q2_t = q2(states, a_t)
    q1_s = q1(states, a_s)
    q2_s = q2(states, a_s)

    q_t = torch.minimum(q1_t, q2_t)
    q_s = torch.minimum(q1_s, q2_s)

    benefit = q_t - q_s
    action_distance = torch.norm(a_t - a_s, dim=-1)

# 5. Save results.
df = pd.DataFrame({
    "dataset_index": indices,
    "q_teacher": q_t.numpy(),
    "q_student": q_s.numpy(),
    "estimated_benefit": benefit.numpy(),
    "action_distance": action_distance.numpy(),
    "critic_disagreement_teacher": torch.abs(q1_t - q2_t).numpy(),
    "critic_disagreement_student": torch.abs(q1_s - q2_s).numpy(),
})

for j in range(act_dim):
    df[f"teacher_action_{j}"] = a_t[:, j].numpy()
    df[f"student_action_{j}"] = a_s[:, j].numpy()

assert np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all()

df.to_csv(OUT / "benefit_pilot.csv", index=False)

print("\n=== E1.5-A Results ===")
print("Number of states:", len(df))
print("Mean estimated benefit:", df["estimated_benefit"].mean())
print("Median estimated benefit:", df["estimated_benefit"].median())
print("Negative benefit rate:", (df["estimated_benefit"] < 0).mean())
print("Mean action distance:", df["action_distance"].mean())
print("Mean teacher critic disagreement:",
      df["critic_disagreement_teacher"].mean())
print("Mean student critic disagreement:",
      df["critic_disagreement_student"].mean())
print("\nSaved:", OUT / "benefit_pilot.csv")

env.close()
