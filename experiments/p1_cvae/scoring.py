"""P1: Frozen CVAE scoring for online teacher guidance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.e33_cvae import CVAE

FIT = Path("results/e3_3_cvae/cvae_main")


class FrozenCVAEScorer:

    def __init__(self, device="cpu", seed=4201, mc=16):

        self.device = torch.device(device)
        self.mc = mc

        assert (FIT/"TRAIN_DONE.json").exists()

        manifest = json.loads(
            (FIT/"manifest.json").read_text()
        )

        # Preserve the training process's RNG state.
        with torch.random.fork_rng(devices=[]):
            model = CVAE(
                manifest["state_dim"],
                manifest["action_dim"],
                manifest["latent"]
            )

        model.load_state_dict(
            torch.load(FIT/"model.pt", map_location="cpu")
        )

        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)

        with np.load(FIT/"normalization.npz") as norm:
            for key in [
                "state_mu", "state_sd",
                "core_mu", "core_sd"
            ]:
                value = torch.as_tensor(
                    norm[key],
                    device=self.device,
                    dtype=torch.float32
                ).reshape(-1)

                assert torch.isfinite(value).all()
                setattr(self, key, value)

        assert (self.state_sd > 0).all()
        assert (self.core_sd > 0).all()

        calibration = pd.read_csv(
            FIT/"dev_calibration.csv"
        ).set_index("estimator")

        row = calibration.loc["negative_elbo"]

        self.median = float(row["median"])
        self.iqr = float(row["iqr"])

        assert np.isfinite(self.median)
        assert np.isfinite(self.iqr) and self.iqr > 0

        self.generator = torch.Generator(
            device=self.device
        ).manual_seed(seed)

    @torch.no_grad()
    def normalize(self, states):

        raw = states*self.core_sd+self.core_mu

        return (raw-self.state_mu)/self.state_sd

    @torch.no_grad()
    def score(self, states, actions, eps=None):

        assert states.ndim == 2
        assert actions.ndim == 2
        assert len(states) == len(actions)
        assert states.shape[1] == self.model.sdim
        assert actions.shape[1] == self.model.adim

        assert torch.isfinite(states).all()
        assert torch.isfinite(actions).all()

        x = self.normalize(states)

        if eps is None:
            eps = torch.randn(
                (self.mc, len(x), self.model.latent),
                device=self.device,
                generator=self.generator
            )

        negative_elbo, mse, latent_kl = \
            self.model.terms(x, actions, eps)

        assert torch.isfinite(negative_elbo).all()
        assert torch.isfinite(mse).all()
        assert torch.isfinite(latent_kl).all()

        return negative_elbo, mse, latent_kl

    @torch.no_grad()
    def weights(self, scores, states=None):

        logits = -(scores-self.median)/self.iqr

        # Equivalent to sigmoid / mean(sigmoid),
        # computed stably to avoid underflow.
        log_raw = F.logsigmoid(logits)

        w = torch.softmax(log_raw, dim=0)*scores.numel()

        if states is not None:
            if torch.unique(states, dim=0).shape[0] < 16:
                w = torch.ones_like(scores)

        assert torch.isfinite(w).all()
        assert (w >= 0).all()

        assert abs(float(w.mean())-1.0) < 1e-5

        return w.detach()

