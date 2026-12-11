import __main__
import copy
import gc
from pathlib import Path

import d4rl
import gym
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector

from algorithms.finetune.cal_ql import (
    Scalar,
    TanhGaussianPolicy,
    FullyConnectedQFunction,
    compute_mean_std,
    normalize_states,
)

__main__.Scalar = Scalar

# ==================================================
# Configuration
# ==================================================
DEVICE = "cpu"
SEED = 42
ACTION_SEED = 2026
LR = 3e-5
LAMBDA = 0.1
EPS = 1e-8

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)
OUT = Path("results/e2_5")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
torch.manual_seed(SEED)
np.random.seed(SEED)

METHODS = [
    "no_kl",
    "fixed",
    "support",
    "advantage",
    "hybrid",
]


# ==================================================
# Helper functions
# ==================================================
def gaussian_params(actor, states):
    output = actor.base_network(states)

    mu, log_std = torch.split(
        output, actor.action_dim, dim=-1
    )

    log_std = (
        actor.log_std_multiplier() * log_std
        + actor.log_std_offset()
    )

    log_std = torch.clamp(
        log_std,
        actor.tanh_gaussian.log_std_min,
        actor.tanh_gaussian.log_std_max,
    )

    return mu, log_std


def forward_kl(teacher, student, states):
    # Exact KL between the shared-tanh Gaussian policies.
    with torch.no_grad():
        mu_t, log_t = gaussian_params(teacher, states)

    mu_s, log_s = gaussian_params(student, states)

    var_t = torch.exp(2 * log_t)
    var_s = torch.exp(2 * log_s)

    kl = (
        log_s - log_t
        + (var_t + (mu_t - mu_s).square())
        / (2.0 * var_s)
        - 0.5
    ).sum(dim=-1)

    return kl


def normalize_weights(w):
    # Match the mean weight to the fixed-KL baseline.
    w = w.detach()
    return w / w.mean().clamp_min(EPS)


def grad_vector(loss, parameters):
    grads = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )

    return torch.cat([
        (
            torch.zeros_like(p)
            if g is None else g
        ).reshape(-1)
        for p, g in zip(parameters, grads)
    ])


def cosine_similarity(a, b):
    denom = a.norm() * b.norm()

    if denom.item() < EPS:
        return float("nan")

    return torch.dot(a, b).item() / denom.item()


# ==================================================
# 1. Load E1.5-B data
# ==================================================
print("[1/6] Loading E1.5-B data...", flush=True)

df = pd.read_csv(
    "results/e1_5/support_benefit.csv"
)

indices = df["raw_index"].to_numpy(dtype=np.int64)
support_dist = df[
    "teacher_knn_distance"
].to_numpy(dtype=np.float32)

assert len(indices) == 1500

# ==================================================
# 2. Restore Hopper normalization
# ==================================================
print("[2/6] Loading Hopper states...", flush=True)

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

normalized_states = normalize_states(
    raw_states[indices],
    state_mean,
    state_std,
)

states = torch.as_tensor(
    normalized_states.copy(),
    dtype=torch.float32,
    device=DEVICE,
)

del raw, raw_states, normalized_states
gc.collect()

obs_dim = states.shape[1]
act_dim = 3
max_action = float(env.action_space.high[0])

# ==================================================
# 3. Restore teacher/student/critics
# ==================================================
print("[3/6] Loading models...", flush=True)

teacher_ckpt = torch.load(
    BASE / "checkpoint_59999.pt",
    map_location=DEVICE,
)

student_ckpt = torch.load(
    BASE / "checkpoint_99999.pt",
    map_location=DEVICE,
)


def new_actor():
    return TanhGaussianPolicy(
        obs_dim, act_dim, max_action
    )


teacher = new_actor()
student_initial = new_actor()

teacher.load_state_dict(teacher_ckpt["actor"])
student_initial.load_state_dict(student_ckpt["actor"])

teacher.eval()
student_initial.eval()

q1 = FullyConnectedQFunction(obs_dim, act_dim)
q2 = FullyConnectedQFunction(obs_dim, act_dim)

q1.load_state_dict(teacher_ckpt["critic1"])
q2.load_state_dict(teacher_ckpt["critic2"])

q1.eval()
q2.eval()

# Freeze teacher and critics.
for model in [teacher, q1, q2]:
    for p in model.parameters():
        p.requires_grad_(False)

# Recover SAC entropy temperature from checkpoint.
log_alpha = teacher_ckpt["sac_log_alpha"]

with torch.no_grad():
    alpha = log_alpha().exp().detach().item()

print("SAC alpha:", alpha)

# ==================================================
# 4. Construct guidance weights
# ==================================================
print("[4/6] Constructing guidance weights...", flush=True)

with torch.no_grad():
    teacher_actions, _ = teacher(
        states, deterministic=True
    )
    student_actions, _ = student_initial(
        states, deterministic=True
    )

    q_teacher = torch.minimum(
        q1(states, teacher_actions),
        q2(states, teacher_actions),
    )

    q_student = torch.minimum(
        q1(states, student_actions),
        q2(states, student_actions),
    )

    estimated_benefit = q_teacher - q_student

# Check previous E1.5 result.
previous_benefit = torch.as_tensor(
    df["estimated_benefit"].to_numpy(),
    dtype=torch.float32,
)

repro_error = (
    estimated_benefit - previous_benefit
).abs().max().item()

print("Benefit reproduction error:", repro_error)

assert repro_error < 1e-3

# Support weights:
# Lower kNN distance -> higher familiarity.
u = torch.as_tensor(support_dist)

u_median = torch.median(u)
u_scale = (
    torch.quantile(u, 0.75)
    - torch.quantile(u, 0.25)
).clamp_min(EPS)

w_support_raw = torch.sigmoid(
    -(u - u_median) / u_scale
)

# Advantage weights:
# Higher estimated teacher benefit -> higher weight.
b = estimated_benefit.detach()
b_scale = (
    torch.quantile(b, 0.75)
    - torch.quantile(b, 0.25)
).clamp_min(EPS)

w_advantage_raw = torch.sigmoid(
    b / b_scale
)

weights = {
    "no_kl": torch.zeros_like(b),
    "fixed": torch.ones_like(b),
    "support": normalize_weights(w_support_raw),
    "advantage": normalize_weights(w_advantage_raw),
    "hybrid": normalize_weights(
        w_support_raw * w_advantage_raw
    ),
}

# ==================================================
# 5. Matched one-step actor updates
# ==================================================
print("[5/6] Running matched updates...", flush=True)

results = []
state_results = []

for method in METHODS:
    print(f"  Running {method}...", flush=True)

    # Same initial actor parameters for every method.
    student = new_actor()
    student.load_state_dict(
        copy.deepcopy(student_ckpt["actor"])
    )
    student.eval()

    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=LR,
    )

    params = list(student.parameters())
    before_params = parameters_to_vector(
        params
    ).detach().clone()

    # Measure pre-update teacher/student KL.
    with torch.no_grad():
        kl_before = forward_kl(
            teacher, student, states
        ).mean().item()

    # Common random numbers for SAC action sampling.
    torch.manual_seed(ACTION_SEED)

    sampled_actions, log_pi = student(
        states, deterministic=False
    )

    q_new = torch.minimum(
        q1(states, sampled_actions),
        q2(states, sampled_actions),
    )

    # SAC-style policy objective, with frozen critics.
    base_loss = (
        alpha * log_pi - q_new
    ).mean()

    kl_per_state = forward_kl(
        teacher, student, states
    )

    w = weights[method]

    kl_loss = (
        w * kl_per_state
    ).mean()

    reg_loss = LAMBDA * kl_loss
    total_loss = base_loss + reg_loss

    # Separate gradient diagnostics.
    base_grad = grad_vector(base_loss, params)
    reg_grad = grad_vector(reg_loss, params)

    base_grad_norm = base_grad.norm().item()
    reg_grad_norm = reg_grad.norm().item()

    grad_cosine = cosine_similarity(
        base_grad, reg_grad
    )

    # Exactly one optimizer update.
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    after_params = parameters_to_vector(
        params
    ).detach().clone()

    update_norm = (
        after_params - before_params
    ).norm().item()

    with torch.no_grad():
        kl_after = forward_kl(
            teacher, student, states
        ).mean().item()

        post_actions, _ = student(
            states, deterministic=True
        )

        post_q = torch.minimum(
            q1(states, post_actions),
            q2(states, post_actions),
        )

        post_q_mean = post_q.mean().item()

        action_shift = torch.norm(
            post_actions - student_actions,
            dim=-1,
        ).mean().item()

    results.append({
        "method": method,
        "lambda": LAMBDA,
        "alpha": alpha,
        "base_loss": base_loss.item(),
        "weighted_kl": kl_loss.item(),
        "regularization_loss": reg_loss.item(),
        "total_loss": total_loss.item(),
        "mean_weight": w.mean().item(),
        "weight_std": w.std().item(),
        "base_grad_norm": base_grad_norm,
        "regularization_grad_norm": reg_grad_norm,
        "gradient_cosine": grad_cosine,
        "parameter_update_norm": update_norm,
        "kl_before": kl_before,
        "kl_after": kl_after,
        "kl_change": kl_after - kl_before,
        "post_mean_q": post_q_mean,
        "mean_action_shift": action_shift,
    })

    state_results.append(pd.DataFrame({
        "method": method,
        "raw_index": indices,
        "teacher_knn_distance": support_dist,
        "estimated_benefit": b.numpy(),
        "weight": w.numpy(),
        "kl_before": kl_per_state.detach().numpy(),
    }))

    del student, optimizer
    gc.collect()

# ==================================================
# 6. Save and report
# ==================================================
print("[6/6] Saving results...", flush=True)

summary = pd.DataFrame(results)
state_df = pd.concat(
    state_results, ignore_index=True
)

assert np.isfinite(
    summary.drop(
        columns=["method", "gradient_cosine"]
    ).to_numpy(dtype=float)
).all()

summary.to_csv(
    OUT / "a2_one_step_summary_lr3e5.csv",
    index=False,
)

state_df.to_csv(
    OUT / "a2_state_weights_lr3e5.csv",
    index=False,
)

print("\n=== E2.5-A2 One-Step Results ===")
print(summary.to_string(index=False))

print("\nSaved:")
print(OUT / "a2_one_step_summary_lr3e5.csv")
print(OUT / "a2_state_weights_lr3e5.csv")

print("\nE2.5-A2 completed.")
env.close()
