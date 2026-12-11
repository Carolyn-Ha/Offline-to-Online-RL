import __main__
from pathlib import Path

import torch

from algorithms.finetune.cal_ql import (
    Scalar,
    TanhGaussianPolicy,
)

__main__.Scalar = Scalar

torch.manual_seed(42)
torch.set_num_threads(2)

BASE = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7"
)

def load_actor(step):
    checkpoint = torch.load(
        BASE / f"checkpoint_{step}.pt",
        map_location="cpu",
    )
    actor = TanhGaussianPolicy(11, 3, 1.0)
    actor.load_state_dict(checkpoint["actor"])
    return actor


def gaussian_params(actor, states):
    output = actor.base_network(states)
    mean, log_std = torch.split(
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
    return mean, log_std


def forward_kl(teacher, student, states):
    # KL(teacher || student), before the shared tanh.
    with torch.no_grad():
        mu_t, log_std_t = gaussian_params(
            teacher, states
        )

    mu_s, log_std_s = gaussian_params(
        student, states
    )

    var_t = torch.exp(2 * log_std_t)
    var_s = torch.exp(2 * log_std_s)

    kl = (
        log_std_s - log_std_t
        + (var_t + (mu_t - mu_s).square())
        / (2 * var_s)
        - 0.5
    ).sum(dim=-1)

    return kl


teacher = load_actor(59999)
student = load_actor(99999)

teacher.eval()
student.eval()

for parameter in teacher.parameters():
    parameter.requires_grad_(False)

# Synthetic normalized states are used ONLY
# for the KL implementation smoke test.
states = torch.randn(128, 11)

# 1. Identical policies must have zero KL.
identical = load_actor(59999)
identical.eval()

kl_same = forward_kl(
    teacher, identical, states
)

assert torch.allclose(
    kl_same,
    torch.zeros_like(kl_same),
    atol=1e-5,
), "Identical-policy KL is not zero."

# 2. Compute KL between distinct checkpoints.
kl = forward_kl(
    teacher, student, states
)

assert torch.isfinite(kl).all()
assert (kl >= -1e-5).all()

# 3. Test gradient flow.
student.zero_grad()
teacher.zero_grad()

loss = kl.mean()
loss.backward()

student_grad_norm = sum(
    p.grad.norm().item()
    for p in student.parameters()
    if p.grad is not None
)

teacher_grad_count = sum(
    p.grad is not None
    for p in teacher.parameters()
)

assert student_grad_norm > 0
assert teacher_grad_count == 0

# 4. Direction check against PyTorch KL.
from torch.distributions import Normal, kl_divergence

with torch.no_grad():
    mu_t, log_t = gaussian_params(teacher, states)
    mu_s, log_s = gaussian_params(student, states)

    reference = kl_divergence(
        Normal(mu_t, log_t.exp()),
        Normal(mu_s, log_s.exp()),
    ).sum(dim=-1)

max_error = (
    kl.detach() - reference
).abs().max().item()

assert max_error < 1e-4

print("\n=== E2.5-A KL Smoke Test ===")
print("Identical-policy max KL:",
      kl_same.abs().max().item())
print("Mean forward KL:", kl.mean().item())
print("Minimum forward KL:", kl.min().item())
print("Maximum forward KL:", kl.max().item())
print("Student gradient norm:", student_grad_norm)
print("Teacher gradient count:", teacher_grad_count)
print("PyTorch KL max error:", max_error)
print("All tests PASSED")
