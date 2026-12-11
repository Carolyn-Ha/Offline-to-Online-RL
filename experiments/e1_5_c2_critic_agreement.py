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
    FullyConnectedQFunction,
    compute_mean_std,
    normalize_states,
)

__main__.Scalar = Scalar

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e1_5")

DEVICE = "cpu"
BATCH_SIZE = 256
REPRO_TOL = 1e-3
MARGINS = [0.01, 0.1]

# --------------------------------------------------
# 1. Load E1.5-B results
# --------------------------------------------------
print("[1/5] Loading E1.5-B results...", flush=True)

df = pd.read_csv(OUT / "support_benefit.csv")

required = [
    "raw_index",
    "teacher_knn_distance",
    "estimated_benefit",
    "support_quantile",
]

for j in range(3):
    required.extend([
        f"teacher_action_{j}",
        f"student_action_{j}",
    ])

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

indices = df["raw_index"].to_numpy(dtype=np.int64)

a_teacher = df[
    [f"teacher_action_{j}" for j in range(3)]
].to_numpy(dtype=np.float32)

a_student = df[
    [f"student_action_{j}" for j in range(3)]
].to_numpy(dtype=np.float32)

print("Number of states:", len(df))

# --------------------------------------------------
# 2. Reproduce training normalization
# --------------------------------------------------
print("[2/5] Loading Hopper states...", flush=True)

env = gym.make("hopper-medium-v2")

ql_dataset = d4rl.qlearning_dataset(env)

state_mean, state_std = compute_mean_std(
    ql_dataset["observations"],
    eps=1e-3,
)

del ql_dataset
gc.collect()

raw = env.get_dataset()

raw_states = raw["observations"]

assert indices.min() >= 0
assert indices.max() < len(raw_states)

states_np = normalize_states(
    raw_states[indices],
    state_mean,
    state_std,
)

states = torch.as_tensor(
    states_np,
    dtype=torch.float32,
    device=DEVICE,
)

actions_t = torch.as_tensor(
    a_teacher,
    dtype=torch.float32,
    device=DEVICE,
)

actions_s = torch.as_tensor(
    a_student,
    dtype=torch.float32,
    device=DEVICE,
)

del raw, raw_states
gc.collect()

# --------------------------------------------------
# 3. Load 60k critics
# --------------------------------------------------
print("[3/5] Loading 60k critics...", flush=True)

ckpt = torch.load(
    BASE / "checkpoint_59999.pt",
    map_location=DEVICE,
)

obs_dim = states.shape[1]
act_dim = actions_t.shape[1]

q1 = FullyConnectedQFunction(
    obs_dim, act_dim
)

q2 = FullyConnectedQFunction(
    obs_dim, act_dim
)

q1.load_state_dict(ckpt["critic1"])
q2.load_state_dict(ckpt["critic2"])

q1.eval()
q2.eval()

# --------------------------------------------------
# 4. Calculate Q-values independently
# --------------------------------------------------
print("[4/5] Computing critic agreement...", flush=True)

q1_t_all = []
q2_t_all = []
q1_s_all = []
q2_s_all = []

with torch.no_grad():
    for start in range(0, len(states), BATCH_SIZE):
        end = start + BATCH_SIZE

        s = states[start:end]
        at = actions_t[start:end]
        ast = actions_s[start:end]

        q1_t_all.append(q1(s, at).cpu().numpy())
        q2_t_all.append(q2(s, at).cpu().numpy())

        q1_s_all.append(q1(s, ast).cpu().numpy())
        q2_s_all.append(q2(s, ast).cpu().numpy())

q1_t = np.concatenate(q1_t_all)
q2_t = np.concatenate(q2_t_all)
q1_s = np.concatenate(q1_s_all)
q2_s = np.concatenate(q2_s_all)

# Individual critic advantages.
delta_q1 = q1_t - q1_s
delta_q2 = q2_t - q2_s

# Reproduce original clipped-double-Q benefit.
reproduced_benefit = (
    np.minimum(q1_t, q2_t)
    - np.minimum(q1_s, q2_s)
)

previous_benefit = df[
    "estimated_benefit"
].to_numpy()

max_error = np.max(
    np.abs(reproduced_benefit - previous_benefit)
)

print("\n=== Reproducibility Check ===")
print("Max absolute benefit error:", max_error)

if not np.isfinite(max_error) or max_error > REPRO_TOL:
    raise RuntimeError(
        "E1.5-B reproduction failed. "
        "Check normalization, indices, and checkpoints."
    )

print("Reproduction passed.")

# --------------------------------------------------
# 5. Agreement diagnostics
# --------------------------------------------------
print("[5/5] Analyzing and saving...", flush=True)

# Strict sign agreement.
sign1 = np.sign(delta_q1)
sign2 = np.sign(delta_q2)

agreement = (
    (sign1 == sign2)
    & (sign1 != 0)
).astype(int)

# Disagreement in estimated action advantages.
delta_disagreement = np.abs(
    delta_q1 - delta_q2
)

mean_delta = (delta_q1 + delta_q2) / 2

# Optional conservative sign-consensus diagnostics.
# Both critics must exceed the stated magnitude threshold.
for margin in MARGINS:
    name = str(margin).replace(".", "_")

    df[f"both_positive_{name}"] = (
        (delta_q1 > margin)
        & (delta_q2 > margin)
    ).astype(int)

    df[f"both_negative_{name}"] = (
        (delta_q1 < -margin)
        & (delta_q2 < -margin)
    ).astype(int)

df["delta_q1"] = delta_q1
df["delta_q2"] = delta_q2
df["mean_delta"] = mean_delta
df["delta_disagreement"] = delta_disagreement
df["critic_sign_agreement"] = agreement

df["q1_teacher"] = q1_t
df["q2_teacher"] = q2_t
df["q1_student"] = q1_s
df["q2_student"] = q2_s

# Support-conditional analysis.
summary = df.groupby(
    "support_quantile",
    observed=True
).agg(
    n=("critic_sign_agreement", "size"),
    mean_support=("teacher_knn_distance", "mean"),
    sign_agreement=("critic_sign_agreement", "mean"),
    mean_delta_q1=("delta_q1", "mean"),
    mean_delta_q2=("delta_q2", "mean"),
    mean_delta_disagreement=(
        "delta_disagreement", "mean"
    ),
    mean_benefit=("estimated_benefit", "mean"),
    negative_rate=(
        "estimated_benefit",
        lambda x: (x < 0).mean()
    ),
    both_positive_0_1=("both_positive_0_1", "mean"),
    both_negative_0_1=("both_negative_0_1", "mean"),
)

overall = pd.DataFrame([{
    "n": len(df),
    "sign_agreement_rate": agreement.mean(),
    "mean_delta_q1": delta_q1.mean(),
    "mean_delta_q2": delta_q2.mean(),
    "mean_delta_disagreement": delta_disagreement.mean(),
    "median_delta_disagreement": np.median(
        delta_disagreement
    ),
    "mean_absolute_benefit": np.mean(
        np.abs(reproduced_benefit)
    ),
    "delta_q1_q2_correlation": np.corrcoef(
        delta_q1, delta_q2
    )[0, 1],
    "max_reproduction_error": max_error,
    "both_positive_0_1": df["both_positive_0_1"].mean(),
    "both_negative_0_1": df["both_negative_0_1"].mean(),
}])

assert np.isfinite(delta_q1).all()
assert np.isfinite(delta_q2).all()
assert np.isfinite(delta_disagreement).all()

df.to_csv(
    OUT / "c2_critic_agreement.csv",
    index=False
)

summary.to_csv(
    OUT / "c2_agreement_by_support.csv"
)

overall.to_csv(
    OUT / "c2_summary.csv",
    index=False
)

print("\n=== E1.5-C2 Overall Results ===")
print(overall.to_string(index=False))

print("\n=== Agreement by Support Quantile ===")
print(summary.to_string())

print("\nSaved:")
print(OUT / "c2_critic_agreement.csv")
print(OUT / "c2_agreement_by_support.csv")
print(OUT / "c2_summary.csv")

env.close()
