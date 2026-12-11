from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from experiments.p1_cvae.scoring import FrozenCVAEScorer

torch.set_num_threads(1)

assert not torch.cuda.is_available()

ROOT = Path(
    "results/p3_identification/p33_rollout_full_v1"
)

OUT = Path(
    "results/p3_identification/p33_cvae_calibration"
)

assert (ROOT / "DONE.json").exists()

OUT.mkdir(parents=True, exist_ok=False)

df = pd.read_csv(ROOT / "rollout_results.csv")

assert len(df) == 279

scorer = FrozenCVAEScorer(
    device="cpu",
    seed=4201,
    mc=16,
)

records = []
stability = []

for stage in (100, 500, 1000):

    g = (
        df[df["stage"] == stage]
        .sort_values("state_id")
        .reset_index(drop=True)
    )

    with np.load(
        ROOT / f"state_bank_{stage}.npz"
    ) as bank:

        s = torch.as_tensor(
            bank["states"],
            dtype=torch.float32,
        )

        a = torch.as_tensor(
            bank["teacher_actions"],
            dtype=torch.float32,
        )

        assert np.array_equal(
            bank["state_ids"],
            g["state_id"].to_numpy(),
        )

        assert np.array_equal(
            bank["episodes"],
            g["episode"].to_numpy(),
        )

        assert np.array_equal(
            bank["seeds"],
            g["seed"].to_numpy(),
        )

        assert np.array_equal(
            bank["elapsed"],
            g["elapsed"].to_numpy(),
        )

    assert s.shape == (len(g), 11)
    assert a.shape == (len(g), 3)

    elbos = []
    reconstructions = []

    for repeat in range(4):

        gen = torch.Generator(
            device="cpu"
        ).manual_seed(
            420100 + stage + repeat
        )

        eps = torch.randn(
            (16, len(s), scorer.model.latent),
            generator=gen,
        )

        elbo, mse, latent_kl = scorer.score(
            s, a, eps=eps
        )

        assert elbo.shape == mse.shape == (len(g),)

        elbos.append(
            -elbo.cpu().numpy()
        )

        reconstructions.append(
            -mse.cpu().numpy()
        )

    elbos = np.stack(elbos)
    reconstructions = np.stack(reconstructions)

    # Larger familiarity scores indicate
    # more familiar teacher actions.

    g["cvae_elbo_16"] = elbos[0]

    g["cvae_elbo_64"] = elbos.mean(axis=0)

    g["cvae_reconstruction_16"] = reconstructions[0]

    g["cvae_reconstruction_64"] = (
        reconstructions.mean(axis=0)
    )

    g["cvae_mc_std"] = elbos.std(axis=0)

    for repeat in range(1, 4):

        stability.append({
            "stage": stage,
            "repeat": repeat,
            "spearman_vs_first": spearmanr(
                elbos[0], elbos[repeat]
            ).correlation,
        })

    print(
        f"[PASS] stage={stage} "
        f"states={len(g)} "
        f"rho_16_vs_64="
        f"{spearmanr(elbos[0], elbos.mean(0)).correlation:.6f}",
        flush=True,
    )

    records.append(g)

data = pd.concat(
    records, ignore_index=True
)

assert len(data) == 279

assert not data.duplicated(
    ["stage", "state_id"]
).any()

data.to_csv(
    OUT / "state_scores.csv",
    index=False,
)

pd.DataFrame(stability).to_csv(
    OUT / "mc_stability.csv",
    index=False,
)

SIGNALS = [
    "critic_advantage",
    "knn_familiarity",
    "action_distance",
    "cvae_elbo_16",
    "cvae_elbo_64",
    "cvae_reconstruction_16",
    "cvae_reconstruction_64",
]

rows = []

def evaluate(g, stage, elapsed):

    for h in (25, 100, 250):

        y = g[
            f"rollout_advantage_{h}"
        ].to_numpy()

        keep = y != 0

        labels = y[keep] > 0

        for signal in SIGNALS:

            x = g[signal].to_numpy()

            assert np.isfinite(x).all()

            rho = (
                spearmanr(x, y).correlation
                if np.unique(x).size > 1
                and np.unique(y).size > 1
                else np.nan
            )

            auc = (
                roc_auc_score(labels, x[keep])
                if np.unique(labels).size == 2
                else np.nan
            )

            rows.append({
                "stage": stage,
                "elapsed": elapsed,
                "horizon": h,
                "signal": signal,
                "spearman": rho,
                "auroc": auc,
                "n": len(g),
                "positive_n": int((y > 0).sum()),
                "negative_n": int((y < 0).sum()),
            })

for stage, g in data.groupby("stage"):

    evaluate(g, stage, "ALL")

    for elapsed, sub in g.groupby("elapsed"):

        evaluate(sub, stage, str(elapsed))

cal = pd.DataFrame(rows)

cal.to_csv(
    OUT / "calibration.csv",
    index=False,
)

print("\n===== MC STABILITY =====")

print(
    pd.DataFrame(stability)
    .round(6).to_string(index=False)
)

print("\n===== CHECKPOINT-LEVEL CALIBRATION =====")

print(
    cal[
        (cal["elapsed"] == "ALL")
        & (cal["horizon"] == 250)
    ].round(6).to_string(index=False)
)

print("\n===== WITHIN-ELAPSED CALIBRATION =====")

print(
    cal[
        (cal["elapsed"] != "ALL")
        & (cal["horizon"] == 250)
        & cal["signal"].isin([
            "critic_advantage",
            "knn_familiarity",
            "cvae_elbo_16",
            "cvae_elbo_64",
        ])
    ].round(6).to_string(index=False)
)

paths = [
    Path("experiments/p1_cvae/scoring.py"),
    Path("results/e3_3_cvae/cvae_main/model.pt"),
    Path("results/e3_3_cvae/cvae_main/normalization.npz"),
]

(OUT / "DONE.json").write_text(
    json.dumps({
        "rows": len(data),
        "primary_mc": 16,
        "sensitivity_mc": 64,
        "device": "cpu",
        "hashes": {
            str(p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in paths
        },
    }, indent=2)
)

print("\nALL CVAE CALIBRATION CHECKS PASSED")
