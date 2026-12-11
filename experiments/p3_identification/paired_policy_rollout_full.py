import argparse
import copy
import csv
import json
import __main__
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import gym
import d4rl

from sklearn.neighbors import NearestNeighbors
from algorithms.finetune import cal_ql as core

__main__.Scalar = core.Scalar

torch.set_num_threads(1)

assert not torch.cuda.is_available()

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--name", required=True)
parser.add_argument(
    "--stage",
    type=int,
    choices=[100, 500, 1000],
    required=True,
)
args = parser.parse_args()

ROOT = Path("results/e2_6_study/pilot_s0_evalfix")
OUT = Path("results/p3_identification") / args.name

assert (ROOT / "DONE.json").exists()
OUT.mkdir(parents=True, exist_ok=False)

EPS = 1e-8

STAGES = [args.stage]
LAMBDAS = [0.1]

ref = np.load(ROOT / "knn_reference.npz")

nn = NearestNeighbors(
    n_neighbors=int(ref["k"]),
    n_jobs=1,
).fit(ref["x"])


def gaussian(actor, states):
    mu, ls = torch.split(
        actor.base_network(states),
        actor.action_dim,
        dim=-1,
    )

    ls = (
        actor.log_std_multiplier() * ls
        + actor.log_std_offset()
    )

    return mu, ls.clamp(
        actor.tanh_gaussian.log_std_min,
        actor.tanh_gaussian.log_std_max,
    )


def kl(teacher, actor, states):
    with torch.no_grad():
        mt, lt = gaussian(teacher, states)

    ms, ls = gaussian(actor, states)

    return (
        ls - lt
        + (
            torch.exp(2 * lt)
            + (mt - ms).square()
        ) / (2 * torch.exp(2 * ls))
        - 0.5
    ).sum(-1)


def gradients(loss, params):
    gs = torch.autograd.grad(
        loss, params,
        retain_graph=True,
        allow_unused=True,
    )

    return torch.cat([
        (torch.zeros_like(p) if g is None else g)
        .detach().reshape(-1)
        for p, g in zip(params, gs)
    ])


def cosine(a, b):
    den = float(a.norm() * b.norm())
    return float(a @ b) / den if den > EPS else np.nan


def match_ratio(target, reference):
    target = float(target)
    reference = float(reference)

    assert np.isfinite(target)
    assert np.isfinite(reference)

    if abs(reference) <= EPS:
        if abs(target) <= EPS:
            return 1.0
        raise RuntimeError("Degenerate matching denominator")

    return target / reference



with np.load(
    "results/e3_3_cvae/cvae_main/normalization.npz"
) as norm:

    state_mu = norm["core_mu"].reshape(-1).copy()
    state_sd = norm["core_sd"].reshape(-1).copy()

eval_env = gym.make("hopper-medium-v2")

EVAL_SEEDS = (
    list(range(71000, 71003))
    if args.smoke
    else list(range(72000, 72010))
)

episode_records = []

@torch.no_grad()
def evaluate_policy(actor, seed):

    eval_env.seed(seed)

    obs = eval_env.reset()

    total = 0.0
    steps = 0

    for _ in range(eval_env._max_episode_steps):

        x = torch.as_tensor(
            (obs-state_mu)/state_sd,
            dtype=torch.float32,
        ).unsqueeze(0)

        act, _ = actor(
            x, deterministic=True
        )

        obs, reward, done, _ = eval_env.step(
            act.squeeze(0).numpy()
        )

        total += float(reward)
        steps += 1

        if done:
            break

    score = float(
        eval_env.get_normalized_score(total)*100
    )

    assert np.isfinite(total)
    assert np.isfinite(score)

    return total, score, steps


records = []

for stage in STAGES:

    p = torch.load(
        ROOT / f"checkpoint_{stage:04d}.pt",
        map_location="cpu",
    )

    st = p["trainer"]
    alpha = float(p["alpha"])

    assert p["states"].shape[1:] == (256, 11)
    assert torch.isfinite(p["states"]).all()

    def actor_new(state):
        a = core.TanhGaussianPolicy(
            11, 3, 1.0,
            orthogonal_init=p["orthogonal_init"],
        )
        a.load_state_dict(state)
        return a.eval()

    def critic_new(key):
        q = core.FullyConnectedQFunction(
            11, 3,
            p["orthogonal_init"],
            p["q_layers"],
        )
        q.load_state_dict(st[key])
        return q.eval().requires_grad_(False)

    teacher = actor_new(p["teacher"])
    teacher.requires_grad_(False)

    init = actor_new(st["actor"])

    q1 = critic_new("critic1")
    q2 = critic_new("critic2")

    def q(states, actions):
        return torch.minimum(
            q1(states, actions),
            q2(states, actions),
        ).reshape(-1)

    # Use distinct held-out states without exact overlap.

    h = np.load(ROOT / f"holdout_{stage:04d}.npy")

    train_set = {
        row.tobytes()
        for row in p["states"].numpy().reshape(-1, 11)
    }

    h = np.asarray([
        row for row in np.unique(h, axis=0)
        if row.tobytes() not in train_set
    ], dtype=np.float32)

    assert len(h) >= 32

    h = torch.as_tensor(h)

    batches = p["states"][:2] if args.smoke else p["states"]

    print(
        f"[STAGE] {stage} | batches={len(batches)} "
        f"| holdout={len(h)}",
        flush=True,
    )

    for bi, batch in enumerate(batches):

        s = batch.float()
        online = s[-128:]

        with torch.no_grad():

            at, _ = teacher(online, deterministic=True)
            ast, _ = init(online, deterministic=True)

            features = torch.cat(
                (online, at), dim=-1
            ).numpy()

            distances = nn.kneighbors(
                (features - ref["mu"]) / ref["sd"],
                return_distance=True,
            )[0].mean(axis=1)

            d = torch.as_tensor(
                distances, dtype=online.dtype
            )

            benefit = q(online, at) - q(online, ast)

            ws = torch.sigmoid(
                -(d - float(ref["median"]))
                / max(float(ref["iqr"]), EPS)
            )

            if torch.unique(online, dim=0).shape[0] < 16:
                ws = torch.ones_like(ws)

            scale = (
                torch.quantile(benefit, .75)
                - torch.quantile(benefit, .25)
            ).clamp_min(.1)

            wa = torch.sigmoid(benefit / scale)

            ws = ws / ws.mean().clamp_min(EPS)
            wa = wa / wa.mean().clamp_min(EPS)

        gen = torch.Generator().manual_seed(
            83000 + stage + bi
        )

        perm = torch.randperm(len(ws), generator=gen)

        for lam in LAMBDAS:

            methods = [
                "no_kl",
                "fixed",
                "support",
                "support_shuffled",
                "support_penalty_matched",
                "support_gradient_matched",
                "advantage",
                "advantage_shuffled",
                "advantage_penalty_matched",
                "advantage_gradient_matched",
            ]

            outcomes = {}

            for method in methods:

                a = actor_new(st["actor"])

                optim = torch.optim.Adam(a.parameters())

                optim.load_state_dict(
                    copy.deepcopy(st["actor_optim"])
                )

                params = list(a.parameters())

                before = torch.cat([
                    x.detach().reshape(-1).clone()
                    for x in params
                ])

                torch.manual_seed(93000 + stage + bi)

                ac, lp = a(s, deterministic=False)

                loss = (
                    alpha * lp.reshape(-1) - q(s, ac)
                ).mean()

                kv = kl(teacher, a, online)
                k = kv.mean()

                assert kv.shape == ws.shape == wa.shape

                g = gradients(loss, params)
                h_uniform = gradients(k, params)

                coefficient = lam
                weight = torch.ones_like(kv)

                if method.startswith("support"):
                    target = ws
                elif method.startswith("advantage"):
                    target = wa
                else:
                    target = torch.ones_like(kv)

                weighted_k = (target * kv).mean()

                if method == "no_kl":
                    coefficient = 0.0

                elif method.endswith("_penalty_matched"):
                    coefficient *= match_ratio(
                        weighted_k.detach(), k.detach()
                    )

                elif method.endswith("_gradient_matched"):
                    signal = method.split("_")[0]

                    target_norm = outcomes[signal]["reg_grad"]

                    uniform_grad = gradients(
                        (weight * kv).mean(), params
                    )

                    coefficient = match_ratio(
                        target_norm,
                        uniform_grad.double().norm(),
                    )

                elif method.endswith("_shuffled"):
                    weight = target[perm]

                    assert torch.equal(
                        weight.sort().values,
                        target.sort().values,
                    )

                elif method in ("support", "advantage"):
                    weight = target

                reg = coefficient * (weight * kv).mean()
                rg = gradients(reg, params)

                optim.zero_grad(set_to_none=True)
                (loss + reg).backward()
                optim.step()

                after = torch.cat([
                    x.detach().reshape(-1)
                    for x in params
                ])

                with torch.no_grad():

                    action, _ = a(h, deterministic=True)
                    post_q = q(h, action).mean()
                    post_kl = kl(teacher, a, h).mean()

                    torch.manual_seed(103000 + stage + bi)

                    ac, lp = a(h, deterministic=False)

                    surrogate = (
                        q(h, ac)
                        - alpha * lp.reshape(-1)
                    ).mean()

                returns = []
                scores = []

                for eval_seed in EVAL_SEEDS:

                    ret, score, length = evaluate_policy(
                        a, eval_seed
                    )

                    returns.append(ret)
                    scores.append(score)

                    episode_records.append({
                        "stage": stage,
                        "batch": bi,
                        "lambda_base": lam,
                        "method": method,
                        "eval_seed": eval_seed,
                        "raw_return": ret,
                        "normalized_score": score,
                        "episode_length": length,
                    })

                outcomes[method] = dict(
                    stage=stage,
                    batch=bi,
                    lambda_base=lam,
                    method=method,
                    base_loss=float(loss.detach()),
                    effective_lambda=coefficient,
                    penalty=float(reg.detach()),
                    rl_grad=float(g.norm()),
                    reg_grad=float(rg.norm()),
                    weighted_cosine=cosine(g, rg),
                    parameter_displacement=float(
                        (after - before).norm()
                    ),
                    post_q=float(post_q),
                    post_kl=float(post_kl),
                    post_surrogate=float(surrogate),
                    post_return=float(np.mean(returns)),
                    post_score=float(np.mean(scores)),
                )

            # Verify paired controls.

            losses = [
                r["base_loss"]
                for r in outcomes.values()
            ]

            assert max(losses) - min(losses) < 1e-4

            for signal in ("support", "advantage"):

                adaptive = outcomes[signal]

                pm = outcomes[signal + "_penalty_matched"]
                gm = outcomes[signal + "_gradient_matched"]

                assert np.isclose(
                    adaptive["penalty"], pm["penalty"],
                    rtol=1e-5, atol=1e-7,
                )

                assert np.isclose(
                    adaptive["reg_grad"], gm["reg_grad"],
                    rtol=1e-4, atol=1e-7,
                )

            baseline = outcomes["no_kl"]

            for row in outcomes.values():

                row["q_gain"] = (
                    row["post_q"] - baseline["post_q"]
                )

                row["surrogate_gain"] = (
                    row["post_surrogate"]
                    - baseline["post_surrogate"]
                )

                row["kl_change"] = (
                    row["post_kl"] - baseline["post_kl"]
                )

                row["return_gain"] = (
                    row["post_return"]
                    - baseline["post_return"]
                )

                row["score_gain"] = (
                    row["post_score"]
                    - baseline["post_score"]
                )

                records.append(row)

            pd.DataFrame(records).to_csv(
                OUT / "partial_matching.csv",
                index=False,
            )

            pd.DataFrame(episode_records).to_csv(
                OUT / "partial_episode_returns.csv",
                index=False,
            )

            print(
                f"[PASS] stage={stage} batch={bi} lambda={lam}",
                flush=True,
            )

eval_env.close()

episodes = pd.DataFrame(episode_records)

assert not episodes.duplicated([
    "stage", "batch", "lambda_base",
    "method", "eval_seed"
]).any()

episodes.to_csv(
    OUT / "episode_returns.csv",
    index=False,
)

df = pd.DataFrame(records)

assert len(episodes) == len(df)*len(EVAL_SEEDS)

if args.smoke:
    assert len(df) == 20
    assert len(episodes) == 60
else:
    assert len(df) == 200
    assert len(episodes) == 2000

df.to_csv(OUT / "paired_matching.csv", index=False)

cols = [
    "return_gain",
    "score_gain",
    "q_gain",
    "surrogate_gain",
    "kl_change",
    "penalty",
    "reg_grad",
    "effective_lambda",
    "parameter_displacement",
]

summary = (
    df.groupby(["stage", "lambda_base", "method"])[cols]
      .mean()
      .reset_index()
)

summary.to_csv(OUT / "summary.csv", index=False)

print(summary.round(7).to_string(index=False))

(OUT / "DONE.json").write_text(
    json.dumps({
        "smoke": args.smoke,
        "rows": len(df),
        "stages": STAGES,
        "lambdas": LAMBDAS,
    }, indent=2)
)

print("ALL P3.3-F POLICY ROLLOUT CHECKS PASSED")
