
import csv
import __main__
from algorithms.finetune.cal_ql import Scalar
__main__.Scalar = Scalar

from pathlib import Path



import d4rl

import gym

import numpy as np

import torch



from algorithms.finetune.cal_ql import (

    TanhGaussianPolicy,

    compute_mean_std,

    wrap_env,

)



ROOT = Path.home() / "CORL"

CKPT_DIR = ROOT / "results/calql_100k/checkpoints/Cal-QL-hopper-medium-v2-7290fbd7"

OUT_DIR = ROOT / "results/teacher_reeval"

OUT_DIR.mkdir(parents=True, exist_ok=True)



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STEPS = [60000, 70000, 90000, 100000]

SEEDS = list(range(1000, 1020))



print("Device:", DEVICE, flush=True)



# Reconstruct the original observation normalization.

data_env = gym.make("hopper-medium-v2")

dataset = d4rl.qlearning_dataset(data_env)

state_mean, state_std = compute_mean_std(

    dataset["observations"], eps=1e-3

)

data_env.close()



env = gym.make("hopper-medium-v2")

env = wrap_env(env, state_mean, state_std)



state_dim = env.observation_space.shape[0]

action_dim = env.action_space.shape[0]

max_action = float(env.action_space.high[0])



actor = TanhGaussianPolicy(

    state_dim,

    action_dim,

    max_action,

    orthogonal_init=True,

).to(DEVICE)

actor.eval()



rows = []



for step in STEPS:

    checkpoint = CKPT_DIR / f"checkpoint_{step - 1}.pt"

    print("Evaluating:", checkpoint.name, flush=True)



    saved = torch.load(checkpoint, map_location="cpu")

    actor.load_state_dict(saved["actor"])

    actor.eval()



    returns = []



    for seed in SEEDS:

        env.seed(seed)

        state = env.reset()

        done = False

        total_reward = 0.0



        while not done:

            action = actor.act(state, DEVICE)

            state, reward, done, info = env.step(action)

            total_reward += float(reward)



        normalized = float(

            env.get_normalized_score(total_reward) * 100.0

        )



        returns.append(normalized)

        rows.append({

            "updates": step,

            "seed": seed,

            "episode_return": total_reward,

            "d4rl_score": normalized,

        })



    scores = np.asarray(returns)

    mean = scores.mean()

    sd = scores.std(ddof=1)

    ci = 2.093 * sd / np.sqrt(len(scores))



    print(

        f"{step} updates: mean={mean:.3f}, "

        f"SD={sd:.3f}, 95% CI=[{mean-ci:.3f}, {mean+ci:.3f}]",

        flush=True,

    )



    # Save completed results after each checkpoint.

    with open(OUT_DIR / "episode_results.csv", "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=rows[0].keys())

        writer.writeheader()

        writer.writerows(rows)



env.close()

print("Evaluation complete.", flush=True)

