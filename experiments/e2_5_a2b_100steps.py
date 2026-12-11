import __main__
import copy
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

# Configuration
SEED = 42
ACTION_SEED = 2026
STEPS = 100
EVAL_EVERY = 10
LR = 3e-5
LAMBDA = 0.1
EPS = 1e-8

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e2_5")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "no_kl", "fixed", "support", "advantage", "hybrid"
]

torch.set_num_threads(2)
torch.manual_seed(SEED)
np.random.seed(SEED)


def gaussian_params(actor, states):
    output = actor.base_network(states)
    mu, log_std = torch.split(
        output, actor.action_dim, dim=-1
    )
    log_std = (
        actor.log_std_multiplier() * log_std
        + actor.log_std_offset()
    )
    layer = actor.tanh_gaussian
    return mu, log_std.clamp(
        layer.log_std_min, layer.log_std_max
    )


def forward_kl(teacher, student, states):
    with torch.no_grad():
        mu_t, ls_t = gaussian_params(teacher, states)

    mu_s, ls_s = gaussian_params(student, states)

    return (
        ls_s - ls_t
        + (
            torch.exp(2 * ls_t)
            + (mu_t - mu_s).square()
        ) / (2 * torch.exp(2 * ls_s))
        - 0.5
    ).sum(dim=-1)


def qmin(states, actions, q1, q2):
    return torch.minimum(
        q1(states, actions),
        q2(states, actions)
    )


def normalize_weight(w):
    w = w.detach()
    return w / w.mean().clamp_min(EPS)


def grad_vector(loss, params):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    return torch.cat([
        (torch.zeros_like(p) if g is None else g)
        .reshape(-1)
        for p, g in zip(params, grads)
    ])


def grad_cosine(a, b):
    denom = a.norm() * b.norm()
    if denom.item() < EPS:
        return float("nan")
    return (torch.dot(a, b) / denom).item()


def make_actor():
    return TanhGaussianPolicy(
        obs_dim, act_dim, max_action
    )


print("[1/6] Loading E1.5 validation data...", flush=True)

df = pd.read_csv(
    "results/e1_5/support_benefit.csv"
)
assert len(df) == 1500

indices = df["raw_index"].to_numpy(
    dtype=np.int64
)
support = torch.tensor(
    df["teacher_knn_distance"].to_numpy(
        dtype=np.float32
    )
)

print("[2/6] Loading Hopper states...", flush=True)

env = gym.make("hopper-medium-v2")
dataset = d4rl.qlearning_dataset(env)

mean, std = compute_mean_std(
    dataset["observations"], eps=1e-3
)

del dataset
gc.collect()

raw = env.get_dataset()
assert indices.min() >= 0
assert indices.max() < len(raw["observations"])

normalized = normalize_states(
    raw["observations"][indices],
    mean,
    std,
)

states = torch.tensor(
    normalized.copy(), dtype=torch.float32
)

del raw, normalized
gc.collect()

obs_dim = states.shape[1]
act_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

print("[3/6] Loading models...", flush=True)

teacher_ckpt = torch.load(
    BASE / "checkpoint_59999.pt",
    map_location="cpu",
)
student_ckpt = torch.load(
    BASE / "checkpoint_99999.pt",
    map_location="cpu",
)

teacher = make_actor()
teacher.load_state_dict(teacher_ckpt["actor"])

initial_student = make_actor()
initial_student.load_state_dict(
    student_ckpt["actor"]
)

q1 = FullyConnectedQFunction(obs_dim, act_dim)
q2 = FullyConnectedQFunction(obs_dim, act_dim)

q1.load_state_dict(teacher_ckpt["critic1"])
q2.load_state_dict(teacher_ckpt["critic2"])

for model in [teacher, initial_student, q1, q2]:
    model.eval()

for model in [teacher, q1, q2]:
    for p in model.parameters():
        p.requires_grad_(False)

alpha = (
    teacher_ckpt["sac_log_alpha"]()
    .detach().exp().item()
)

print("Alpha:", alpha, flush=True)

print("[4/6] Computing fixed guidance weights...", flush=True)

with torch.no_grad():
    a_teacher, _ = teacher(
        states, deterministic=True
    )
    a_initial, _ = initial_student(
        states, deterministic=True
    )
    benefit = (
        qmin(states, a_teacher, q1, q2)
        - qmin(states, a_initial, q1, q2)
    )

previous = torch.tensor(
    df["estimated_benefit"].to_numpy(
        dtype=np.float32
    )
)
error = (benefit - previous).abs().max().item()
print("Benefit reproduction error:", error, flush=True)
assert error < 1e-3

u_iqr = (
    torch.quantile(support, 0.75)
    - torch.quantile(support, 0.25)
).clamp_min(EPS)

b_iqr = (
    torch.quantile(benefit, 0.75)
    - torch.quantile(benefit, 0.25)
).clamp_min(EPS)

w_support = torch.sigmoid(
    -(support - torch.median(support)) / u_iqr
)
w_advantage = torch.sigmoid(benefit / b_iqr)

weights = {
    "no_kl": torch.zeros_like(benefit),
    "fixed": torch.ones_like(benefit),
    "support": normalize_weight(w_support),
    "advantage": normalize_weight(w_advantage),
    "hybrid": normalize_weight(
        w_support * w_advantage
    ),
}


def evaluate(method, step, student, diagnostics=None):
    with torch.no_grad():
        actions, _ = student(
            states, deterministic=True
        )

        kl = forward_kl(
            teacher, student, states
        )
        q_values = qmin(
            states, actions, q1, q2
        )
        shift = torch.linalg.vector_norm(
            actions - a_initial, dim=-1
        )

    row = {
        "method": method,
        "step": step,
        "lr": LR,
        "lambda": LAMBDA,
        "mean_kl": kl.mean().item(),
        "median_kl": kl.median().item(),
        "mean_q": q_values.mean().item(),
        "mean_action_shift": shift.mean().item(),
        "mean_weight": weights[method].mean().item(),
    }

    if diagnostics:
        row.update(diagnostics)

    return row


print("[5/6] Running 100 updates...", flush=True)

records = []
first_losses = []

for method in METHODS:
    print("\nMethod:", method, flush=True)

    student = make_actor()
    student.load_state_dict(
        copy.deepcopy(student_ckpt["actor"])
    )
    student.eval()

    optimizer = torch.optim.Adam(
        student.parameters(), lr=LR
    )
    params = list(student.parameters())

    records.append(
        evaluate(method, 0, student)
    )

    for step in range(1, STEPS + 1):
        # Matched action-sampling seed across methods.
        torch.manual_seed(ACTION_SEED + step - 1)

        new_actions, log_pi = student(
            states, deterministic=False
        )
        q_new = qmin(
            states, new_actions, q1, q2
        )

        base_loss = (
            alpha * log_pi - q_new
        ).mean()

        kl_values = forward_kl(
            teacher, student, states
        )
        weighted_kl = (
            weights[method] * kl_values
        ).mean()

        reg_loss = LAMBDA * weighted_kl
        total_loss = base_loss + reg_loss

        if step == 1:
            first_losses.append(base_loss.item())

        should_log = (
            step == 1 or step % EVAL_EVERY == 0
        )

        diagnostics = None

        if should_log:
            g_base = grad_vector(
                base_loss, params
            )
            g_reg = grad_vector(
                reg_loss, params
            )

            diagnostics = {
                "base_loss": base_loss.item(),
                "weighted_kl": weighted_kl.item(),
                "base_grad_norm": g_base.norm().item(),
                "reg_grad_norm": g_reg.norm().item(),
                "gradient_cosine": grad_cosine(
                    g_base, g_reg
                ),
            }

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if should_log:
            row = evaluate(
                method, step, student, diagnostics
            )
            records.append(row)

            print(
                f"  step={step:3d} "
                f"KL={row['mean_kl']:.5f} "
                f"Q={row['mean_q']:.4f} "
                f"shift={row['mean_action_shift']:.5f}",
                flush=True,
            )

    del student, optimizer
    gc.collect()

gap = max(first_losses) - min(first_losses)
print("\nFirst-step base-loss gap:", gap)
assert gap < 1e-4

print("[6/6] Saving results...", flush=True)

trajectory = pd.DataFrame(records)
trajectory.to_csv(
    OUT / "a2b_100step_trajectories.csv",
    index=False,
)

final = trajectory[
    trajectory["step"] == STEPS
].copy()

final.to_csv(
    OUT / "a2b_100step_final.csv",
    index=False,
)

print("\n=== E2.5-A2-b Final Comparison ===")
print(final.to_string(index=False))

print("\nSaved:")
print(OUT / "a2b_100step_trajectories.csv")
print(OUT / "a2b_100step_final.csv")

print("E2.5-A2-b completed.")

env.close()
