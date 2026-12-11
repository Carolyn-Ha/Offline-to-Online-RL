from pathlib import Path
import hashlib
import json
import copy
import numpy as np
import pandas as pd
import torch

# ==========================================
# Reuse the validated P3.5-B2 infrastructure.
# ==========================================

src = Path(
    "experiments/p35_outcome/prospective_rollout.py"
)

source = src.read_text()
anchor = "\nrecords = []\n"

assert source.count(anchor) == 1

prefix = source.split(anchor, 1)[0]

base = {}
exec(compile(prefix, str(src), "exec"), base)

args = base["args"]
ROOT = base["ROOT"]
OUT = base["OUT"]

core = base["core"]
EPS = base["EPS"]

ref = base["ref"]
nn = base["nn"]

kl = base["kl"]
gradients = base["gradients"]
cosine = base["cosine"]

evaluate_policy = base["evaluate_policy"]
eval_env = base["eval_env"]

torch.set_num_threads(1)

assert not torch.cuda.is_available()

# ==========================================
# Experimental configuration
# ==========================================

STAGE = args.stage
LAM = 0.1

METHODS = [
    "no_kl",
    "fixed",
    "support",
    "advantage"
]

HORIZONS = (
    [1, 5]
    if args.smoke
    else [1, 5, 20, 50]
)

STARTS = (
    [0, 4]
    if args.smoke
    else [0, 4, 8, 12, 16]
)

# Fresh seeds, disjoint from B2 and B3.
# Smoke and full evaluations are also disjoint.

if args.smoke:

    VALIDATION_SEEDS = list(range(75000, 75004))
    TEST_SEEDS = list(range(76000, 76004))

else:

    VALIDATION_SEEDS = list(range(77000, 77016))
    TEST_SEEDS = list(range(78000, 78016))

EVAL_SEEDS = VALIDATION_SEEDS + TEST_SEEDS

assert not (
    set(VALIDATION_SEEDS) & set(TEST_SEEDS)
)

# ==========================================
# Restore the original training checkpoint.
# ==========================================

checkpoint = ROOT / f"checkpoint_{STAGE:04d}.pt"

p = torch.load(
    checkpoint,
    map_location="cpu"
)

st = p["trainer"]
alpha = float(p["alpha"])

assert "actor_optim" in st

assert p["states"].shape == (20, 256, 11)
assert torch.isfinite(p["states"]).all()

def actor_new(state):

    a = core.TanhGaussianPolicy(
        11, 3, 1.0,
        orthogonal_init=p["orthogonal_init"]
    )

    a.load_state_dict(state)

    return a.eval()

def critic_new(key):

    q = core.FullyConnectedQFunction(
        11, 3,
        p["orthogonal_init"],
        p["q_layers"]
    )

    q.load_state_dict(st[key])

    return q.eval().requires_grad_(False)

teacher = actor_new(p["teacher"])
teacher.requires_grad_(False)

q1 = critic_new("critic1")
q2 = critic_new("critic2")

def q(states, actions):

    return torch.minimum(
        q1(states, actions),
        q2(states, actions)
    ).reshape(-1)

# Reproduce B2's held-out state construction.

h = np.load(ROOT / f"holdout_{STAGE:04d}.npy")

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

# B2 results used ONLY for horizon-one
# implementation reproduction.

old = pd.read_csv(
    Path("results/p35_outcome")
    / f"prospective_full_s{STAGE}_v1"
    / "paired_matching.csv"
).set_index(["batch", "method"])

assert len(old) == 80

# ==========================================
# Shared batch sequences
# ==========================================

def batch_sequence(start):

    rng = np.random.default_rng(
        [350500, STAGE, start]
    )

    first_epoch = [
        start
    ] + rng.permutation([
        i for i in range(20)
        if i != start
    ]).tolist()

    sequence = first_epoch

    while len(sequence) < max(HORIZONS):

        sequence += rng.permutation(
            20
        ).tolist()

    return sequence[:max(HORIZONS)]

# ==========================================
# Reproduce the original guidance signals.
# ==========================================

@torch.no_grad()
def guidance_weights(actor, online):

    at, _ = teacher(
        online, deterministic=True
    )

    ast, _ = actor(
        online, deterministic=True
    )

    features = torch.cat(
        (online, at), dim=-1
    ).numpy()

    distances = nn.kneighbors(
        (features - ref["mu"]) / ref["sd"],
        return_distance=True
    )[0].mean(axis=1)

    d = torch.as_tensor(
        distances,
        dtype=online.dtype
    )

    benefit = q(online, at) - q(online, ast)

    ws = torch.sigmoid(
        -(d - float(ref["median"]))
        / max(float(ref["iqr"]), EPS)
    )

    if torch.unique(
        online, dim=0
    ).shape[0] < 16:

        ws = torch.ones_like(ws)

    scale = (
        torch.quantile(benefit, .75)
        - torch.quantile(benefit, .25)
    ).clamp_min(.1)

    wa = torch.sigmoid(benefit / scale)

    ws = ws / ws.mean().clamp_min(EPS)
    wa = wa / wa.mean().clamp_min(EPS)

    return ws, wa

episode_rows = []
update_rows = []
block_rows = []
reproduction_rows = []
sequence_records = []

print(
    f"[CONFIG] stage={STAGE} "
    f"starts={STARTS} horizons={HORIZONS} "
    f"episodes={len(EVAL_SEEDS)}",
    flush=True
)

# ==========================================
# Main multi-update diagnostic
# ==========================================

for start in STARTS:

    sequence = batch_sequence(start)

    sequence_records.append({
        "start_batch": start,
        "sequence": sequence
    })

    first_losses = []

    for method in METHODS:

        print(
            f"[START] stage={STAGE} "
            f"start={start} method={method}",
            flush=True
        )

        a = actor_new(st["actor"])

        optim = torch.optim.Adam(
            a.parameters()
        )

        optim.load_state_dict(
            copy.deepcopy(st["actor_optim"])
        )

        params = list(a.parameters())

        initial_params = torch.cat([
            x.detach().reshape(-1).clone()
            for x in params
        ])

        penalty_sum = 0.0
        reg_grad_sum = 0.0

        for step, bi in enumerate(
            sequence, start=1
        ):

            s = p["states"][bi].float()
            online = s[-128:]

            ws, wa = guidance_weights(
                a, online
            )

            # Match the exact B2 random seed
            # for the first actor update.

            random_seed = (
                93000 + STAGE + bi
                if step == 1
                else 195000 + STAGE * 1000
                     + start * 100 + step
            )

            torch.manual_seed(random_seed)

            ac, lp = a(
                s, deterministic=False
            )

            loss = (
                alpha * lp.reshape(-1)
                - q(s, ac)
            ).mean()

            kv = kl(teacher, a, online)

            assert kv.shape == ws.shape == wa.shape

            coefficient = (
                0.0 if method == "no_kl"
                else LAM
            )

            if method == "support":
                weight = ws
            elif method == "advantage":
                weight = wa
            else:
                weight = torch.ones_like(kv)

            reg = coefficient * (
                weight * kv
            ).mean()

            g = gradients(loss, params)
            rg = gradients(reg, params)

            loss_value = float(loss.detach())
            penalty = float(reg.detach())
            reg_norm = float(rg.norm())

            assert np.isfinite(loss_value)
            assert np.isfinite(penalty)
            assert np.isfinite(reg_norm)

            optim.zero_grad(set_to_none=True)

            (loss + reg).backward()

            optim.step()

            after = torch.cat([
                x.detach().reshape(-1)
                for x in params
            ])

            assert torch.isfinite(after).all()

            displacement = float(
                (after - initial_params).norm()
            )

            penalty_sum += penalty
            reg_grad_sum += reg_norm

            update_rows.append({
                "stage": STAGE,
                "start_batch": start,
                "method": method,
                "update": step,
                "training_batch": bi,
                "random_seed": random_seed,
                "base_loss": loss_value,
                "effective_lambda": coefficient,
                "penalty": penalty,
                "rl_grad": float(g.norm()),
                "reg_grad": reg_norm,
                "weighted_cosine": cosine(g, rg),
                "parameter_displacement":
                    displacement,
            })

            # ==============================
            # Horizon-one reproduction check
            # ==============================

            if step == 1:

                first_losses.append(loss_value)

                old_row = old.loc[
                    (start, method)
                ]

                with torch.no_grad():

                    action, _ = a(
                        h, deterministic=True
                    )

                    post_q = float(
                        q(h, action).mean()
                    )

                    post_kl = float(
                        kl(teacher, a, h).mean()
                    )

                checks = {
                    "base_loss": loss_value,
                    "penalty": penalty,
                    "reg_grad": reg_norm,
                    "parameter_displacement":
                        displacement,
                    "post_q": post_q,
                    "post_kl": post_kl
                }

                for metric, value in checks.items():

                    reference = float(
                        old_row[metric]
                    )

                    np.testing.assert_allclose(
                        value,
                        reference,
                        rtol=1e-4,
                        atol=1e-5,
                        err_msg=(
                            f"{start} {method} "
                            f"{metric}"
                        )
                    )

                    reproduction_rows.append({
                        "stage": STAGE,
                        "start_batch": start,
                        "method": method,
                        "metric": metric,
                        "reference": reference,
                        "observed": value,
                        "absolute_error":
                            abs(value-reference)
                    })

            # ==============================
            # Evaluate the same evolving actor
            # at the designated horizons.
            # ==============================

            if step not in HORIZONS:
                continue

            with torch.no_grad():

                action, _ = a(
                    h, deterministic=True
                )

                post_q = float(
                    q(h, action).mean()
                )

                post_kl = float(
                    kl(teacher, a, h).mean()
                )

            returns = []
            scores = []

            for seed in EVAL_SEEDS:

                ret, score, length = (
                    evaluate_policy(a, seed)
                )

                returns.append(ret)
                scores.append(score)

                episode_rows.append({
                    "stage": STAGE,
                    "start_batch": start,
                    "method": method,
                    "horizon": step,
                    "eval_seed": seed,
                    "split": (
                        "validation"
                        if seed in VALIDATION_SEEDS
                        else "test"
                    ),
                    "raw_return": ret,
                    "normalized_score": score,
                    "episode_length": length,
                })

            block_rows.append({
                "stage": STAGE,
                "start_batch": start,
                "method": method,
                "horizon": step,
                "mean_return": np.mean(returns),
                "mean_score": np.mean(scores),
                "post_q": post_q,
                "post_kl": post_kl,
                "penalty_sum": penalty_sum,
                "reg_grad_sum": reg_grad_sum,
                "nominal_budget":
                    step * coefficient,
                "parameter_displacement":
                    displacement,
            })

            print(
                f"[EVAL] stage={STAGE} "
                f"start={start} "
                f"method={method} "
                f"horizon={step} "
                f"score={np.mean(scores):.6f}",
                flush=True
            )

        pd.DataFrame(episode_rows).to_csv(
            OUT / "partial_episodes.csv",
            index=False
        )

    assert (
        max(first_losses) - min(first_losses)
    ) < 1e-4

    print(
        f"[PASS] stage={STAGE} start={start}",
        flush=True
    )

eval_env.close()

# ==========================================
# Final data validation
# ==========================================

episodes = pd.DataFrame(episode_rows)
updates = pd.DataFrame(update_rows)
blocks = pd.DataFrame(block_rows)
reproduction = pd.DataFrame(reproduction_rows)

expected_blocks = (
    len(STARTS)
    * len(METHODS)
    * len(HORIZONS)
)

assert len(blocks) == expected_blocks

assert len(episodes) == (
    expected_blocks * len(EVAL_SEEDS)
)

assert len(updates) == (
    len(STARTS)
    * len(METHODS)
    * max(HORIZONS)
)

assert len(reproduction) == (
    len(STARTS) * len(METHODS) * 6
)

assert not episodes.duplicated([
    "stage",
    "start_batch",
    "method",
    "horizon",
    "eval_seed"
]).any()

assert not blocks.duplicated([
    "stage",
    "start_batch",
    "method",
    "horizon"
]).any()

# Verify training batch and stochastic-action
# seed matching across all methods.

for col in ["training_batch", "random_seed"]:

    assert (
        updates.groupby([
            "start_batch", "update"
        ])[col].nunique() == 1
    ).all()

# ==========================================
# Paired return comparisons
# ==========================================

keys = [
    "stage",
    "start_batch",
    "horizon",
    "eval_seed",
    "split"
]

wide = episodes.pivot(
    index=keys,
    columns="method",
    values="normalized_score"
).reset_index()

assert np.isfinite(
    wide[METHODS].to_numpy()
).all()

gains = []

for method in METHODS:

    x = wide[keys].copy()

    x["method"] = method

    x["gain_vs_no_kl"] = (
        wide[method] - wide["no_kl"]
    )

    x["gain_vs_fixed"] = (
        wide[method] - wide["fixed"]
    )

    gains.append(x)

gains = pd.concat(
    gains, ignore_index=True
)

summary = (
    gains.groupby([
        "stage",
        "horizon",
        "split",
        "method"
    ])[[
        "gain_vs_no_kl",
        "gain_vs_fixed"
    ]]
    .mean()
    .reset_index()
)

strength = (
    blocks.groupby([
        "stage",
        "horizon",
        "method"
    ])[[
        "nominal_budget",
        "penalty_sum",
        "reg_grad_sum",
        "parameter_displacement",
        "post_q",
        "post_kl"
    ]]
    .mean()
    .reset_index()
)

episodes.to_csv(
    OUT / "episode_returns.csv",
    index=False
)

updates.to_csv(
    OUT / "update_diagnostics.csv",
    index=False
)

blocks.to_csv(
    OUT / "block_results.csv",
    index=False
)

gains.to_csv(
    OUT / "paired_gains.csv",
    index=False
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

strength.to_csv(
    OUT / "strength_summary.csv",
    index=False
)

reproduction.to_csv(
    OUT / "one_step_reproduction.csv",
    index=False
)

(OUT / "batch_sequences.json").write_text(
    json.dumps(sequence_records, indent=2)
)

(OUT / "DONE.json").write_text(
    json.dumps({
        "smoke": args.smoke,
        "stage": STAGE,
        "methods": METHODS,
        "horizons": HORIZONS,
        "start_batches": STARTS,
        "lambda": LAM,
        "validation_seeds": VALIDATION_SEEDS,
        "test_seeds": TEST_SEEDS,
        "episode_count": len(episodes),
        "block_count": len(blocks),
        "update_count": len(updates),
        "one_step_reproduction_passed": True,
        "optimizer_restored": True,
        "critics_frozen": True,
        "teacher_frozen": True,
        "matched_training_sequences": True,
        "advantage_weights_recomputed": True,
        "stored_batches_reused": True,
        "new_training_interactions": 0,
        "independent_training_seed": False,
        "source_sha256": hashlib.sha256(
            source.encode()
        ).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()
    }, indent=2)
)

print("\n========== P3.5-C SUMMARY ==========")
print(summary.round(6).to_string(index=False))

print("\n========== REALIZED STRENGTH ==========")
print(strength.round(6).to_string(index=False))

print("\nALL P3.5-C CHECKS PASSED")
