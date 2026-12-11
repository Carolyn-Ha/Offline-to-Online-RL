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

OUT = Path("results/p3_identification/p33_rollout_aligned_mc32")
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


import json
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

N_MC = 32
ELAPSED = 240

REF = Path(
    "results/p3_identification/"
    "p33_rollout_replication_v1"
)

assert (REF / "DONE.json").exists()

reference = pd.read_csv(
    REF / "rollout_results.csv"
)

rows = []
draws = []

def aligned_rollout(
    snapshot, first_action, student,
    stochastic, seed, horizon
):

    restore(snapshot)

    obs = snapshot["obs"].copy()

    rewards = []

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(seed)

        for t in range(horizon):

            if t == 0:

                a = first_action

            else:

                with torch.no_grad():

                    a, _ = student(
                        normalize(obs),
                        deterministic=not stochastic,
                    )

                a = a.squeeze(0).numpy()

            obs, reward, done, info = env.step(a)

            rewards.append(float(reward))

            if done:
                break

    return np.asarray(rewards)


def discounted(rewards, horizon):

    r = rewards[:horizon]

    return float(np.sum(
        r * GAMMA**np.arange(len(r))
    ))

for stage in (1000,):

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


    ref = reference[
        (reference["stage"] == stage)
        & (reference["elapsed"] == ELAPSED)
    ].sort_values("episode")

    assert len(ref) == 40

    with np.load(
        REF / f"state_bank_{stage}.npz"
    ) as bank:

        bank_obs = bank["observations"].copy()

    for i, (_, record) in enumerate(ref.iterrows()):

        episode = int(record["episode"])
        seed = int(record["seed"])
        sid = int(record["state_id"])

        env.seed(seed)

        obs = env.reset()

        for _ in range(ELAPSED):

            obs, _, done, _ = env.step(
                action(student, obs)
            )

            assert not done

        # Verify exact replication state.

        np.testing.assert_allclose(
            obs,
            bank_obs[sid],
            rtol=1e-7,
            atol=1e-7,
        )

        snap = capture(obs)

        at = action(teacher, obs)
        ast = action(student, obs)

        remaining = (
            env._max_episode_steps - ELAPSED
        )

        assert remaining >= 250

        # Deterministic reference.

        dt = aligned_rollout(
            snap, at, student,
            False, 0, remaining
        )

        ds = aligned_rollout(
            snap, ast, student,
            False, 0, remaining
        )

        d250 = (
            discounted(dt, 250)
            - discounted(ds, 250)
        )

        dfull = (
            discounted(dt, remaining)
            - discounted(ds, remaining)
        )

        np.testing.assert_allclose(
            d250,
            record["rollout_advantage_250"],
            rtol=1e-7,
            atol=1e-7,
        )

        mc250 = []
        mcfull = []
        survival = []

        for repeat in range(N_MC):

            draw_seed = (
                830000 + episode*100 + repeat + 8
            )

            rt = aligned_rollout(
                snap, at, student,
                True, draw_seed, remaining
            )

            rs = aligned_rollout(
                snap, ast, student,
                True, draw_seed, remaining
            )

            if i == 0 and repeat == 0:

                rt_repeat = aligned_rollout(
                    snap, at, student,
                    True, draw_seed, remaining
                )

                np.testing.assert_allclose(
                    rt, rt_repeat,
                    rtol=1e-8, atol=1e-8,
                )

            u250 = (
                discounted(rt, 250)
                - discounted(rs, 250)
            )

            ufull = (
                discounted(rt, remaining)
                - discounted(rs, remaining)
            )

            mc250.append(u250)
            mcfull.append(ufull)

            survival.append(
                len(rt)-len(rs)
            )

            draws.append({
                "stage": stage,
                "episode": episode,
                "state_id": sid,
                "repeat": repeat,
                "draw_seed": draw_seed,
                "stochastic_250": u250,
                "stochastic_full": ufull,
                "teacher_steps": len(rt),
                "student_steps": len(rs),
            })

        rows.append({
            "stage": stage,
            "episode": episode,
            "state_id": sid,
            "critic_advantage":
                record["critic_advantage"],
            "deterministic_250": d250,
            "deterministic_full": dfull,
            "stochastic_250": np.mean(mc250),
            "stochastic_full": np.mean(mcfull),
            "stochastic_full_mc_sd":
                np.std(mcfull, ddof=1),
            "stochastic_full_mc_se":
                np.std(mcfull, ddof=1)
                / np.sqrt(N_MC),
            "stochastic_survival_gain":
                np.mean(survival),
        })

        # Save intermediate results.

        pd.DataFrame(rows).to_csv(
            OUT / "state_results.csv",
            index=False,
        )

        pd.DataFrame(draws).to_csv(
            OUT / "mc_draws.csv",
            index=False,
        )

        print(
            f"[PASS] {i+1}/{len(ref)} "
            f"D250={d250:.4f} "
            f"S250={np.mean(mc250):.4f} "
            f"Sfull={np.mean(mcfull):.4f}",
            flush=True,
        )

env.close()

df = pd.DataFrame(rows)

assert len(df) == 40
assert len(draws) == 40*N_MC

rng = np.random.default_rng(42)

summary = []

for method in [
    "deterministic_250",
    "deterministic_full",
    "stochastic_250",
    "stochastic_full",
]:

    y = df[method].to_numpy()

    x = df["critic_advantage"].to_numpy()

    boot = rng.choice(
        y,
        size=(10000, len(y)),
        replace=True,
    ).mean(axis=1)

    keep = y != 0
    labels = y[keep] > 0

    auc = (
        roc_auc_score(labels, x[keep])
        if np.unique(labels).size == 2
        else np.nan
    )

    summary.append({
        "method": method,
        "mean": y.mean(),
        "median": np.median(y),
        "ci_low": np.quantile(boot, .025),
        "ci_high": np.quantile(boot, .975),
        "positive_fraction": (y > 0).mean(),
        "critic_spearman":
            spearmanr(x, y).correlation,
        "critic_auroc": auc,
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "summary.csv",
    index=False,
)

print("\n===== ESTIMAND ALIGNMENT RESULTS =====")

print(summary.round(6).to_string(index=False))

print("\n===== MC UNCERTAINTY =====")

print(
    df["stochastic_full_mc_se"]
    .describe().to_string()
)

print("\nMean stochastic survival gain:",
      df["stochastic_survival_gain"].mean())

(OUT / "DONE.json").write_text(
    json.dumps({
        "states": len(df),
        "mc_draws": len(draws),
        "mc_per_state": N_MC,
        "gamma": GAMMA,
        "backup_entropy": False,
        "max_target_backup": False,
        "stage": 1000,
        "elapsed": ELAPSED,
    }, indent=2)
)

print("\nALL ALIGNED ROLLOUTS COMPLETE")
