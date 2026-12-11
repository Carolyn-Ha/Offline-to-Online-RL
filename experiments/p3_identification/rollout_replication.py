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

OUT = Path("results/p3_identification/p33_rollout_replication_v1")
OUT.mkdir(parents=True, exist_ok=False)

HORIZON = 250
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
from sklearn.neighbors import NearestNeighbors

N_EPISODES = 40

SAMPLE_TIMES = (20, 60, 120, 240, 480)

HORIZONS = (25, 100, 250)

ref = np.load(ROOT / "knn_reference.npz")

nn = NearestNeighbors(
    n_neighbors=int(ref["k"]),
    n_jobs=1,
).fit(ref["x"])

rows = []
coverage = []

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


    bank = []

    print(f"===== COLLECTING STAGE {stage} =====", flush=True)

    # Collect states before evaluating any branches.

    for episode in range(N_EPISODES):

        seed = 61000 + episode

        env.seed(seed)
        obs = env.reset()

        collected = 0
        terminated = False

        for elapsed in range(1, max(SAMPLE_TIMES)+1):

            obs, reward, done, _ = env.step(
                action(student, obs)
            )

            if done:
                terminated = True
                break

            if elapsed in SAMPLE_TIMES:

                snap = capture(obs)

                bank.append((
                    episode,
                    seed,
                    elapsed,
                    snap,
                ))

                collected += 1

        coverage.append({
            "stage": stage,
            "episode": episode,
            "seed": seed,
            "collected": collected,
            "last_step": elapsed,
            "terminated": terminated,
        })

    assert len(bank) > 0

    print(
        f"[BANK] stage={stage} states={len(bank)}",
        flush=True,
    )

    saved_states = []
    saved_observations = []
    saved_teacher_actions = []
    saved_student_actions = []
    saved_qpos = []
    saved_qvel = []

    for i, (episode, seed, elapsed, snap) in enumerate(bank):

        obs = snap["obs"]

        s = normalize(obs)

        at = action(teacher, obs)
        ast = action(student, obs)

        def q(a):

            a = torch.as_tensor(
                a, dtype=torch.float32
            ).unsqueeze(0)

            with torch.no_grad():

                return float(torch.minimum(
                    q1(s, a),
                    q2(s, a),
                ).item())

        critic_advantage = q(at) - q(ast)

        feature = np.concatenate([
            s.squeeze(0).numpy(),
            at,
        ])[None, :]

        distance = nn.kneighbors(
            (feature-ref["mu"])/ref["sd"],
            return_distance=True,
        )[0].mean()

        gt, rt = rollout(snap, at, student)

        gs, rs = rollout(snap, ast, student)

        # Additional restoration tests at full horizon.

        if i % 25 == 0:

            gs_repeat, rs_repeat = rollout(
                snap, ast, student
            )

            np.testing.assert_allclose(
                rs, rs_repeat,
                rtol=1e-8, atol=1e-8,
            )

        row = {
            "stage": stage,
            "state_id": i,
            "episode": episode,
            "seed": seed,
            "elapsed": elapsed,
            "critic_advantage": critic_advantage,
            "knn_familiarity": -float(distance),
            "action_distance": float(
                np.linalg.norm(at-ast)
            ),
            "teacher_steps": len(rt),
            "student_steps": len(rs),
        }

        for h in HORIZONS:

            rth = rt[:h]
            rsh = rs[:h]

            gth = float(np.sum(
                rth * GAMMA**np.arange(len(rth))
            ))

            gsh = float(np.sum(
                rsh * GAMMA**np.arange(len(rsh))
            ))

            row[f"teacher_return_{h}"] = gth
            row[f"student_return_{h}"] = gsh
            row[f"rollout_advantage_{h}"] = gth-gsh

        assert all(
            np.isfinite(v)
            for v in row.values()
        )

        rows.append(row)

        saved_states.append(
            s.squeeze(0).numpy().copy()
        )

        saved_observations.append(obs.copy())
        saved_teacher_actions.append(at.copy())
        saved_student_actions.append(ast.copy())
        saved_qpos.append(snap["sim"].qpos.copy())
        saved_qvel.append(snap["sim"].qvel.copy())

        if (i+1) % 10 == 0 or i+1 == len(bank):

            print(
                f"[ROLLOUT] stage={stage} "
                f"{i+1}/{len(bank)}",
                flush=True,
            )

    np.savez_compressed(
        OUT / f"state_bank_{stage}.npz",
        states=np.asarray(saved_states),
        observations=np.asarray(saved_observations),
        teacher_actions=np.asarray(saved_teacher_actions),
        student_actions=np.asarray(saved_student_actions),
        qpos=np.asarray(saved_qpos),
        qvel=np.asarray(saved_qvel),
        state_ids=np.arange(len(bank)),
        episodes=np.asarray([b[0] for b in bank]),
        seeds=np.asarray([b[1] for b in bank]),
        elapsed=np.asarray([b[2] for b in bank]),
    )

    pd.DataFrame(rows).to_csv(
        OUT / "rollout_results.csv",
        index=False,
    )

    pd.DataFrame(coverage).to_csv(
        OUT / "collection_coverage.csv",
        index=False,
    )

    print(f"[STAGE DONE] {stage}", flush=True)

env.close()

df = pd.DataFrame(rows)

assert not df.duplicated(
    ["stage", "state_id"]
).any()

print("\n===== STATES PER CHECKPOINT =====")
print(df.groupby("stage").size())

print("\n===== MEAN ROLLOUT ADVANTAGE =====")

print(
    df.groupby("stage")[
        [
            "critic_advantage",
            "rollout_advantage_25",
            "rollout_advantage_100",
            "rollout_advantage_250",
        ]
    ].mean().to_string()
)

(OUT / "DONE.json").write_text(
    json.dumps({
        "rows": len(df),
        "episodes_per_stage": N_EPISODES,
        "sample_times": SAMPLE_TIMES,
        "horizons": HORIZONS,
        "gamma": GAMMA,
        "continuation": "deterministic_student",
    }, indent=2)
)

print("\nALL FULL COUNTERFACTUAL ROLLOUTS COMPLETE")
