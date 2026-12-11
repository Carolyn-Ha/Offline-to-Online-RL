"""Short online Cal-QL pilot with KL guidance."""

import argparse
import __main__
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from algorithms.finetune import cal_ql as core

__main__.Scalar = core.Scalar

parser = argparse.ArgumentParser()
parser.add_argument(
    "--method",
    choices=["no_kl", "fixed", "support", "advantage", "hybrid"],
    required=True,
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--lambda-kl", type=float, default=0.1)
parser.add_argument("--eval-freq", type=int, default=250)
parser.add_argument("--eval-episodes", type=int, default=5)
args = parser.parse_args()

ROOT = Path("results/e2_5/gradient_gate")
ROOT.mkdir(parents=True, exist_ok=True)

CKPT = Path(
    "results/calql_100k/checkpoints/"
    "Cal-QL-hopper-medium-v2-7290fbd7/"
    "checkpoint_59999.pt"
)
assert CKPT.is_file(), CKPT
assert args.steps > 0 and args.eval_freq > 0

N_ONLINE = 128
REF_N = 12000
K = 10
EPS = 1e-8

TAG = f"{args.method}_seed{args.seed}_steps{args.steps}"
EVAL_FILE = ROOT / f"{TAG}_evaluations.csv"
DIAG_FILE = ROOT / f"{TAG}_guidance.csv"

with EVAL_FILE.open("w", newline="") as f:
    csv.writer(f).writerow([
        "method", "seed", "online_step",
        "mean_raw_return", "normalized_score",
        "episode_return_std",
    ])

with DIAG_FILE.open("w", newline="") as f:
    csv.writer(f).writerow([
        "method", "seed", "online_step",
        "mean_support_distance", "mean_kl",
        "mean_weight", "mean_benefit_proxy",
        "kl_q1", "kl_q2", "kl_q3", "kl_q4", "kl_q5",
    ])

# Build kNN from normalized offline data already loaded by CORL.
original_load_data = core.ReplayBuffer.load_d4rl_dataset
reference = {}

def load_and_build_reference(self, data):
    original_load_data(self, data)

    rng = np.random.default_rng(42)
    n = len(data["observations"])
    idx = rng.choice(n, min(REF_N, n), replace=False)

    features = np.column_stack((
        data["observations"][idx],
        data["actions"][idx],
    )).astype(np.float32)

    mu = features.mean(axis=0)
    sd = features.std(axis=0) + 1e-3

    nn = NearestNeighbors(
        n_neighbors=K,
        algorithm="auto",
        n_jobs=1,
    )
    nn.fit((features - mu) / sd)

    remaining = np.setdiff1d(np.arange(n), idx)
    cal_idx = rng.choice(
        remaining, size=min(2000, len(remaining)), replace=False
    )
    cal_features = np.column_stack((
        data["observations"][cal_idx],
        data["actions"][cal_idx],
    )).astype(np.float32)

    cal_d = nn.kneighbors(
        (cal_features - mu) / sd, return_distance=True
    )[0].mean(axis=1)

    d_median = float(np.median(cal_d))
    d_iqr = max(
        float(np.quantile(cal_d, .75) - np.quantile(cal_d, .25)),
        1e-4,
    )
    edges = np.quantile(
        cal_d, [.2, .4, .6, .8]
    ).astype(float).tolist()

    reference.update(
        nn=nn, mu=mu, sd=sd,
        d_median=d_median, d_iqr=d_iqr, edges=edges,
    )
    print(
        f"[calibration] median={d_median:.4f} "
        f"IQR={d_iqr:.4f} edges={edges}",
        flush=True,
    )
    print(f"[support] fitted {len(features)} offline pairs",
          flush=True)

core.ReplayBuffer.load_d4rl_dataset = load_and_build_reference

# Capture state-normalized evaluation environment.
original_wrap = core.wrap_env
wrapped_envs = []

def wrap_capture(*a, **kw):
    env = original_wrap(*a, **kw)
    wrapped_envs.append(env)
    return env

core.wrap_env = wrap_capture

# Disable remote W&B tracking.
core.wandb_init = lambda cfg: core.wandb.init(mode="disabled")

# Log evaluations.
original_eval = core.eval_actor
eval_counter = {"value": 0}

def logged_eval(env, actor, device, n_episodes, seed):
    returns, success = original_eval(
        env, actor, device, n_episodes, seed
    )

    eval_counter["value"] += 1
    step = eval_counter["value"] * args.eval_freq
    score = float(
        env.get_normalized_score(float(np.mean(returns))) * 100
    )

    with EVAL_FILE.open("a", newline="") as f:
        csv.writer(f).writerow([
            args.method, args.seed, step,
            float(np.mean(returns)),
            score, float(np.std(returns)),
        ])

    print(
        f"[EVAL] step={step} score={score:.3f}",
        flush=True,
    )
    return returns, success

core.eval_actor = logged_eval

# Restore the original Cal-QL state and frozen teacher.
original_load_trainer = core.CalQL.load_state_dict

def restore_checkpoint(self, state):
    original_load_trainer(self, state)

    # Rebind entropy optimizers to restored Scalar modules.
    self.log_alpha = self.log_alpha.to(self._device)
    self.log_alpha_prime = self.log_alpha_prime.to(self._device)

    self.alpha_optimizer = torch.optim.Adam(
        self.log_alpha.parameters(), lr=self.policy_lr
    )
    self.alpha_optimizer.load_state_dict(
        state["sac_log_alpha_optim"]
    )

    self.alpha_prime_optimizer = torch.optim.Adam(
        self.log_alpha_prime.parameters(), lr=self.qf_lr
    )
    self.alpha_prime_optimizer.load_state_dict(
        state["cql_log_alpha_optim"]
    )

    self.teacher = core.TanhGaussianPolicy(
        11, 3, 1.0
    ).to(self._device)
    self.teacher.load_state_dict(state["actor"])
    self.teacher.eval()

    for p in self.teacher.parameters():
        p.requires_grad_(False)

    self.pilot_step = 0

    print(
        f"[checkpoint] restored total_it={self.total_it}",
        flush=True,
    )

    # Evaluate initial 60k student at online step zero.
    scores, _ = original_eval(
        wrapped_envs[1], self.actor,
        str(self._device),
        args.eval_episodes, args.seed,
    )

    baseline = float(
        wrapped_envs[1].get_normalized_score(
            float(np.mean(scores))
        ) * 100
    )

    with EVAL_FILE.open("a", newline="") as f:
        csv.writer(f).writerow([
            args.method, args.seed, 0,
            float(np.mean(scores)),
            baseline, float(np.std(scores)),
        ])

    print(f"[BASELINE] score={baseline:.3f}", flush=True)

core.CalQL.load_state_dict = restore_checkpoint


def gaussian_params(actor, states):
    output = actor.base_network(states)
    mu, log_std = torch.split(
        output, actor.action_dim, dim=-1
    )
    log_std = (
        actor.log_std_multiplier() * log_std
        + actor.log_std_offset()
    )
    dist = actor.tanh_gaussian
    return mu, log_std.clamp(
        dist.log_std_min, dist.log_std_max
    )


def forward_kl(teacher, student, states):
    with torch.no_grad():
        mu_t, log_t = gaussian_params(teacher, states)

    mu_s, log_s = gaussian_params(student, states)

    return (
        log_s - log_t
        + (
            torch.exp(2 * log_t)
            + (mu_t - mu_s).square()
        ) / (2 * torch.exp(2 * log_s))
        - 0.5
    ).sum(dim=-1)


def qmin(trainer, states, actions):
    return torch.minimum(
        trainer.critic_1(states, actions),
        trainer.critic_2(states, actions),
    )


def compute_guidance(trainer, states):
    # States are sampled from the online replay buffer.
    with torch.no_grad():
        a_teacher, _ = trainer.teacher(
            states, deterministic=True
        )
        a_student, _ = trainer.actor(
            states, deterministic=True
        )

        features = torch.cat(
            (states, a_teacher), dim=-1
        ).cpu().numpy().astype(np.float32)

        features = (
            features - reference["mu"]
        ) / reference["sd"]

        distances = reference["nn"].kneighbors(
            features, return_distance=True
        )[0].mean(axis=1)

        d = torch.as_tensor(
            distances,
            dtype=states.dtype,
            device=states.device,
        )

        benefit = (
            qmin(trainer, states, a_teacher)
            - qmin(trainer, states, a_student)
        )

        d_iqr = d.new_tensor(reference["d_iqr"])

        b_iqr = (
            torch.quantile(benefit, 0.75)
            - torch.quantile(benefit, 0.25)
        ).clamp_min(0.1)

        w_support = torch.sigmoid(
            -(d - d.new_tensor(reference["d_median"])) / d_iqr
        )

        if torch.unique(states, dim=0).shape[0] < 16:
            w_support = torch.ones_like(d)

        w_advantage = torch.sigmoid(
            benefit / b_iqr
        )

        if args.method == "fixed":
            raw = torch.ones_like(d)
        elif args.method == "support":
            raw = w_support
        elif args.method == "advantage":
            raw = w_advantage
        elif args.method == "hybrid":
            raw = w_support * w_advantage
        else:
            raw = torch.zeros_like(d)

        if args.method == "no_kl":
            weights = raw
        else:
            weights = raw / raw.mean().clamp_min(EPS)

    return weights, d, benefit


# Identify the online half of each mixed Cal-QL batch.
original_train = core.CalQL.train

def patched_train(self, batch):
    self.pilot_step += 1
    self.online_states_for_guide = (
        batch[0][-N_ONLINE:].detach()
    )
    return original_train(self, batch)

core.CalQL.train = patched_train

# Add KL to the existing actor loss only.
original_policy_loss = core.CalQL._policy_loss

def guided_policy_loss(
    self, observations, actions, new_actions, alpha, log_pi
):
    loss = original_policy_loss(
        self, observations, actions,
        new_actions, alpha, log_pi
    )

    log_now = (
        self.pilot_step == 1
        or self.pilot_step % args.eval_freq == 0
    )

    if args.method == "no_kl" and not log_now:
        return loss

    online_states = self.online_states_for_guide
    w, d, benefit = compute_guidance(
        self, online_states
    )

    kl = forward_kl(
        self.teacher, self.actor, online_states
    )

    # E2.5-D experimental TRAINING-TIME global gradient gate.
    # Computes gradients without changing .grad. Do NOT detach base loss/KL.
    # Gate is deterministic on the current online mixed training minibatch.
    gate_factor = 1.0
    if args.method == "fixed":
        actor_params_gate = [p for p in self.actor.parameters() if p.requires_grad]
        kl_objective_gate = (w * kl).mean()
        grad_base_gate = torch.autograd.grad(
            loss, actor_params_gate, retain_graph=True, allow_unused=True
        )
        grad_kl_gate = torch.autograd.grad(
            kl_objective_gate, actor_params_gate,
            retain_graph=True, allow_unused=True
        )
        with torch.no_grad():
            dot_gate = 0.0
            base_sq_gate = 0.0
            kl_sq_gate = 0.0
            for gb, gk in zip(grad_base_gate, grad_kl_gate):
                if gb is not None:
                    base_sq_gate += float(gb.detach().square().sum())
                if gk is not None:
                    kl_sq_gate += float(gk.detach().square().sum())
                if gb is not None and gk is not None:
                    dot_gate += float((gb.detach() * gk.detach()).sum())
            denom_gate = (base_sq_gate * kl_sq_gate) ** 0.5
            cosine_gate = dot_gate / denom_gate if denom_gate > 1e-12 else float("nan")
            gate_factor = 0.25 if (denom_gate > 1e-12 and cosine_gate < 0.0) else 1.0
        if self.pilot_step == 1 or self.pilot_step % args.eval_freq == 0:
            print(
                f"[GATE] step={self.pilot_step} method=fixed "
                f"cosine={cosine_gate:.5f} gate={gate_factor:.2f} "
                f"effective_lambda={args.lambda_kl * gate_factor:.5f}",
                flush=True,
            )
        del grad_base_gate, grad_kl_gate

    if args.method == "no_kl":
        total_loss = loss
    else:
        total_loss = (
            loss + args.lambda_kl * gate_factor * (w * kl).mean()
        )

    if log_now:
        # E2.5-B2: Analyze guidance signals and actor gradients.
        # Diagnostics are computed before the original backward pass.
        # retain_graph=True preserves the graph for normal training.

        with torch.no_grad():
            def safe_corr(x, y):
                x = x.detach().flatten().float()
                y = y.detach().flatten().float()

                if x.numel() < 2:
                    return float("nan")

                x = x - x.mean()
                y = y - y.mean()

                nx = torch.linalg.vector_norm(x)
                ny = torch.linalg.vector_norm(y)

                if float(nx) < 1e-10 or float(ny) < 1e-10:
                    return float("nan")

                return float(
                    torch.dot(x, y) / (nx * ny)
                )

            corr_weight_benefit = safe_corr(w, benefit)
            corr_distance_benefit = safe_corr(d, benefit)
            corr_weight_distance = safe_corr(w, d)
            benefit_std = float(
                benefit.std(unbiased=False)
            )

        actor_params = [
            param for param in self.actor.parameters()
            if param.requires_grad
        ]

        kl_objective = (w * kl).mean()

        # Compute separate gradients without accumulating into .grad.
        rl_grads = torch.autograd.grad(
            loss,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )

        kl_grads = torch.autograd.grad(
            kl_objective,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )

        # Use the coefficient actually applied to the actor loss.
        effective_lambda = (
            0.0 if args.method == "no_kl"
            else args.lambda_kl
        )

        with torch.no_grad():
            rl_sq = 0.0
            kl_sq = 0.0
            grad_dot = 0.0

            for g_rl, g_kl in zip(rl_grads, kl_grads):
                if g_rl is not None:
                    rl_sq += float(
                        g_rl.detach().square().sum()
                    )

                if g_kl is not None:
                    kl_sq += float(
                        g_kl.detach().square().sum()
                    )

                if g_rl is not None and g_kl is not None:
                    grad_dot += float(
                        (
                            g_rl.detach() * g_kl.detach()
                        ).sum()
                    )

            grad_rl_norm = rl_sq ** 0.5
            grad_kl_unscaled_norm = kl_sq ** 0.5

            if (
                grad_rl_norm > 1e-12
                and grad_kl_unscaled_norm > 1e-12
            ):
                grad_cosine = (
                    grad_dot
                    / (grad_rl_norm * grad_kl_unscaled_norm)
                )
            else:
                grad_cosine = float("nan")

            grad_kl_norm = (
                effective_lambda * grad_kl_unscaled_norm
            )
            grad_ratio = (
                grad_kl_norm / grad_rl_norm
                if grad_rl_norm > 1e-12
                else float("nan")
            )

            print(
                f"[B2] step={self.pilot_step} "
                f"method={args.method} "
                f"corr_weight_benefit={corr_weight_benefit:.5f} "
                f"corr_distance_benefit={corr_distance_benefit:.5f} "
                f"corr_weight_distance={corr_weight_distance:.5f} "
                f"benefit_std={benefit_std:.5f} "
                f"grad_cosine={grad_cosine:.5f} "
                f"grad_rl_norm={grad_rl_norm:.5f} "
                f"grad_kl_norm={grad_kl_norm:.5f} "
                f"grad_ratio={grad_ratio:.5f} "
                f"weighted_kl={float(kl_objective):.5f}",
                flush=True,
            )

        del rl_grads, kl_grads

        with torch.no_grad():
            weight_std = float(w.std(unbiased=False))
            weight_min = float(w.min())
            weight_max = float(w.max())
            weighted_kl = float((w * kl).mean())

            if (
                w.std(unbiased=False) > 1e-8
                and d.std(unbiased=False) > 1e-8
            ):
                weight_distance_corr = float(
                    torch.corrcoef(
                        torch.stack([w.detach(), d])
                    )[0, 1]
                )
            else:
                weight_distance_corr = float("nan")

            print(
                f"[WEIGHT] step={self.pilot_step} "
                f"method={args.method} "
                f"std={weight_std:.5f} "
                f"min={weight_min:.5f} "
                f"max={weight_max:.5f} "
                f"corr_distance={weight_distance_corr:.5f} "
                f"weighted_KL={weighted_kl:.5f}",
                flush=True,
            )

        cuts = torch.tensor(
            [float("-inf"), *reference["edges"], float("inf")],
            dtype=d.dtype,
            device=d.device,
        )
        quantile_kl = []

        for i in range(5):
            mask = (
                (d >= cuts[i])
                & (
                    (d <= cuts[i + 1])
                    if i == 4
                    else (d < cuts[i + 1])
                )
            )
            quantile_kl.append(
                float(kl[mask].mean().detach())
                if mask.any()
                else float("nan")
            )

        with DIAG_FILE.open("a", newline="") as f:
            csv.writer(f).writerow([
                args.method,
                args.seed,
                self.pilot_step,
                float(d.mean()),
                float(kl.mean().detach()),
                float(w.mean()),
                float(benefit.mean()),
                *quantile_kl,
            ])

    return total_loss

core.CalQL._policy_loss = guided_policy_loss

# Configure original CORL online fine-tuning.
config = core.TrainConfig()
config.env = "hopper-medium-v2"
config.device = (
    "cuda" if torch.cuda.is_available() else "cpu"
)
config.seed = args.seed
config.eval_seed = args.seed
config.offline_iterations = 0
config.online_iterations = args.steps
config.eval_freq = args.eval_freq
config.n_episodes = args.eval_episodes
config.batch_size = 256
config.mixing_ratio = 0.5
config.buffer_size = 1_050_000
config.load_model = str(CKPT)
config.checkpoints_path = None
config.normalize = True
config.normalize_reward = False
config.bc_steps = 0
config.cql_alpha_online = 10.0
config.name = f"E2.5-B-{TAG}"

print(
    f"[RUN] {TAG}, device={config.device}",
    flush=True,
)

# Our arguments were already parsed by argparse.
# Prevent the Pyrallis wrapper from parsing them again.
import sys
sys.argv = [sys.argv[0]]

core.train.__wrapped__(config)

print(
    f"[DONE] {TAG}",
    flush=True,
)
