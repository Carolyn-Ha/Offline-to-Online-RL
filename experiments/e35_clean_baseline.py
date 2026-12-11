import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from algorithms.finetune import cal_ql as core

# Compatibility with serialized checkpoint modules.
Scalar = core.Scalar

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=4)
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

seed = args.seed
eval_seed = 10000 + seed
eval_freq = 500
episodes = 10

root = Path("results/e3_5_baseline")
out = root / f"clean_s{seed}_{args.steps}"

checkpoints = list(
    Path("results/calql_100k").rglob("checkpoint_59999.pt")
)
assert len(checkpoints) == 1, checkpoints
ckpt = checkpoints[0]

out.mkdir(parents=True, exist_ok=False)

csv_path = out / "evaluations.csv"

with csv_path.open("w", newline="") as f:
    csv.writer(f).writerow([
        "seed", "online_step",
        "normalized_score", "mean_raw_return"
    ])

original_eval = core.eval_actor
original_load = core.CalQL.load_state_dict
original_wrap = core.wrap_env

envs = []
counter = 0


def wrap_capture(*a, **kw):
    env = original_wrap(*a, **kw)
    envs.append(env)
    return env


def evaluate(env, actor, device, n_episodes, step):
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all()
    )
    was_training = actor.training

    try:
        returns, success = original_eval(
            env, actor, device,
            n_episodes, eval_seed
        )
    finally:
        actor.train(was_training)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])

    raw = float(np.mean(returns))
    score = float(env.get_normalized_score(raw) * 100)

    with csv_path.open("a", newline="") as f:
        csv.writer(f).writerow([
            seed, step, score, raw
        ])

    print(
        f"[CLEAN EVAL] step={step} score={score:.6f}",
        flush=True
    )

    return returns, success


def restore(self, state):
    original_load(self, state)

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

    assert {
        id(p) for p in self.log_alpha.parameters()
    } == {
        id(p)
        for g in self.alpha_optimizer.param_groups
        for p in g["params"]
    }

    # Reproduce RNG consumption from teacher initialization.
    # This policy is never used for training.
    dummy = core.TanhGaussianPolicy(
        11, 3, 1.0
    ).to(self._device)
    del dummy

    print("[RESTORED]", self.total_it, flush=True)
    print("[ALPHA]", self.log_alpha().exp().item(), flush=True)
    print(
        "[ACTOR LR]",
        self.actor_optimizer.param_groups[0]["lr"],
        flush=True
    )

    assert self.total_it == 60000
    assert len(envs) == 2

    evaluate(
        envs[1], self.actor,
        str(self._device), episodes, 0
    )


def logged_eval(env, actor, device, n_episodes, seed):
    global counter
    counter += 1

    return evaluate(
        env, actor, device, n_episodes,
        counter * eval_freq
    )


core.wrap_env = wrap_capture
core.CalQL.load_state_dict = restore
core.eval_actor = logged_eval

core.wandb_init = lambda cfg: core.wandb.init(
    mode="disabled"
)

config = core.TrainConfig()
config.env = "hopper-medium-v2"
config.device = "cuda"
config.seed = seed
config.eval_seed = eval_seed
config.offline_iterations = 0
config.online_iterations = args.steps
config.eval_freq = eval_freq
config.n_episodes = episodes
config.batch_size = 256
config.mixing_ratio = 0.5
config.buffer_size = 1050000
config.load_model = str(ckpt)
config.checkpoints_path = None
config.normalize = True
config.normalize_reward = False
config.bc_steps = 0
config.cql_alpha_online = 10.0

print("[CHECKPOINT]", ckpt, flush=True)
print("[CLEAN CONFIG]", config, flush=True)

core.train.__wrapped__(config)

assert counter == args.steps // eval_freq
(out / "DONE.json").write_text('{"completed": true}')

print("[CLEAN BASELINE DONE]", out, flush=True)
