import copy
import __main__
from pathlib import Path

import gym
import d4rl
import torch
import numpy as np
import pandas as pd

from algorithms.finetune import cal_ql as core

__main__.Scalar = core.Scalar

torch.set_num_threads(1)

assert not torch.cuda.is_available()

ROOT = Path("results/e2_6_study/pilot_s0_evalfix")

OUT = Path("results/p3_identification/p33_rollout_smoke")
OUT.mkdir(parents=True, exist_ok=False)

HORIZON = 100
GAMMA = 0.99

env = gym.make("hopper-medium-v2")
raw = env.unwrapped
sim = raw.sim

with np.load(
    "results/e3_3_cvae/cvae_main/normalization.npz"
) as norm:

    mu = norm["core_mu"].reshape(-1).copy()
    sd = norm["core_sd"].reshape(-1).copy()

wrappers = []
obj = env

while hasattr(obj, "env"):
    wrappers.append(obj)
    obj = obj.env


def normalize(obs):

    s = (np.asarray(obs)-mu)/sd

    assert s.shape == (11,)
    assert np.isfinite(s).all()

    return torch.as_tensor(
        s, dtype=torch.float32
    ).unsqueeze(0)


def action(actor, obs):

    with torch.no_grad():
        a, _ = actor(
            normalize(obs),
            deterministic=True,
        )

    return a.squeeze(0).numpy()


def capture(obs):

    np.testing.assert_allclose(
        obs,
        raw._get_obs(),
        rtol=1e-8,
        atol=1e-8,
    )

    return {
        "sim": copy.deepcopy(sim.get_state()),
        "rng": copy.deepcopy(raw.np_random),
        "obs": obs.copy(),
        "timers": [
            (w, w._elapsed_steps)
            for w in wrappers
            if "_elapsed_steps" in vars(w)
        ],
    }


def restore(snap):

    sim.set_state(copy.deepcopy(snap["sim"]))
    sim.forward()

    raw.np_random = copy.deepcopy(snap["rng"])

    for wrapper, elapsed in snap["timers"]:
        wrapper._elapsed_steps = elapsed

    np.testing.assert_allclose(
        raw._get_obs(),
        snap["obs"],
        rtol=1e-10,
        atol=1e-10,
    )


def rollout(snapshot, first_action, continuation):

    restore(snapshot)

    obs = snapshot["obs"].copy()

    rewards = []

    for t in range(HORIZON):

        a = (
            first_action if t == 0
            else action(continuation, obs)
        )

        obs, reward, done, _ = env.step(a)

        rewards.append(float(reward))

        if done:
            break

    rewards = np.asarray(rewards)

    discounted = np.sum(
        rewards * GAMMA**np.arange(len(rewards))
    )

    return discounted, rewards


rows = []

for stage in (100, 500, 1000):

    p = torch.load(
        ROOT / f"checkpoint_{stage:04d}.pt",
        map_location="cpu",
    )

    st = p["trainer"]

    def actor_new(state):

        a = core.TanhGaussianPolicy(
            11, 3, 1.0,
            orthogonal_init=p["orthogonal_init"],
        )

        a.load_state_dict(state)

        return a.eval().requires_grad_(False)

    def critic_new(key):

        q = core.FullyConnectedQFunction(
            11, 3,
            p["orthogonal_init"],
            p["q_layers"],
        )

        q.load_state_dict(st[key])

        return q.eval().requires_grad_(False)

    teacher = actor_new(p["teacher"])
    student = actor_new(st["actor"])

    q1 = critic_new("critic1")
    q2 = critic_new("critic2")

    for trial in range(2):

        env.seed(3301 + trial)

        obs = env.reset()

        # Collect a state under the student policy.

        elapsed = 0

        for _ in range(20 + trial*20):

            obs, _, done, _ = env.step(
                action(student, obs)
            )

            elapsed += 1

            if done:
                obs = env.reset()
                elapsed = 0

        snap = capture(obs)

        at = action(teacher, obs)
        ast = action(student, obs)

        s = normalize(obs)

        def q(a):

            a = torch.as_tensor(
                a, dtype=torch.float32
            ).unsqueeze(0)

            with torch.no_grad():
                return float(torch.minimum(
                    q1(s, a),
                    q2(s, a),
                ).item())

        estimated_advantage = q(at) - q(ast)

        # Same initial state and continuation policy.

        gs, rs = rollout(
            snap, ast, student
        )

        gs_repeat, rs_repeat = rollout(
            snap, ast, student
        )

        np.testing.assert_allclose(
            rs, rs_repeat,
            rtol=1e-8, atol=1e-8,
        )

        gt, rt = rollout(
            snap, at, student
        )

        gs_after, rs_after = rollout(
            snap, ast, student
        )

        np.testing.assert_allclose(
            rs, rs_after,
            rtol=1e-8, atol=1e-8,
        )

        actual_advantage = gt - gs

        row = {
            "stage": stage,
            "trial": trial,
            "elapsed": elapsed,
            "critic_advantage": estimated_advantage,
            "rollout_advantage": actual_advantage,
            "teacher_return": gt,
            "student_return": gs,
            "teacher_steps": len(rt),
            "student_steps": len(rs),
            "action_distance": np.linalg.norm(at-ast),
        }

        rows.append(row)

        print("[PASS]", row, flush=True)

env.close()

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "rollout_smoke.csv",
    index=False,
)

print("\n===== RESULTS =====")
print(df.round(6).to_string(index=False))

(OUT / "DONE.json").write_text(
    '{"status":"passed","rows":6}'
)

print("\nALL COUNTERFACTUAL ROLLOUT TESTS PASSED")
