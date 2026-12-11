from pathlib import Path
import os

# Reuse the existing setup without executing
# the original multi-update experiment.

original = Path(
    "experiments/p35_outcome/multi_update.py"
)

original_text = original.read_text()
marker = "\nepisode_rows = []\n"

assert original_text.count(marker) == 1

setup = original_text.split(marker, 1)[0]

exec(
    compile(setup, str(original), "exec"),
    globals()
)

assert OUT.resolve() == Path(
    os.environ["P35_C1_OUT"]
).resolve()

assert STAGE == 1000
assert args.smoke

# ==========================================
# P3.5-C-C1 configuration
# ==========================================

STARTS = [0, 4]
HORIZONS = [1, 5]

METHODS = [
    "fixed",
    "no_kl",
    "support_matched",
    "advantage_matched",
    "support_shuffled_matched",
    "advantage_shuffled_matched"
]

TOL = 1e-5

archive = pd.read_csv(
    "results/p35_outcome/"
    "multi_update_full_s1000_v1/"
    "update_diagnostics.csv"
).set_index([
    "start_batch", "method", "update"
])

targets = {}
rows = []
baseline_checks = []

print(
    "[CONFIG] P3.5-C-C1",
    STAGE, STARTS, METHODS,
    flush=True
)

# ==========================================
# Controlled actor trajectories
# ==========================================

for start in STARTS:

    sequence = batch_sequence(start)

    for method in METHODS:

        a = actor_new(st["actor"])

        optim = torch.optim.Adam(
            a.parameters()
        )

        optim.load_state_dict(
            copy.deepcopy(st["actor_optim"])
        )

        params = list(a.parameters())

        initial = torch.cat([
            x.detach().reshape(-1).clone()
            for x in params
        ])

        for step, bi in enumerate(
            sequence, start=1
        ):

            s = p["states"][bi].float()
            online = s[-128:]

            ws, wa = guidance_weights(
                a, online
            )

            seed = (
                93000 + STAGE + bi
                if step == 1
                else 195000 + STAGE * 1000
                     + start * 100 + step
            )

            torch.manual_seed(seed)

            ac, lp = a(
                s, deterministic=False
            )

            loss = (
                alpha * lp.reshape(-1)
                - q(s, ac)
            ).mean()

            kv = kl(teacher, a, online)

            if method.startswith("support"):
                weight = ws
            elif method.startswith("advantage"):
                weight = wa
            else:
                weight = torch.ones_like(kv)

            # Independent deterministic shuffle;
            # does not alter the actor RNG stream.
            if "shuffled" in method:

                generator = torch.Generator()

                generator.manual_seed(
                    351000 + start * 100 + step
                )

                perm = torch.randperm(
                    len(weight),
                    generator=generator
                )

                weight = weight[perm]

            weight = weight.detach()

            np.testing.assert_allclose(
                float(weight.mean()),
                1.0,
                atol=1e-5
            )

            raw_reg = LAM * (
                weight * kv
            ).mean()

            raw_rg = gradients(
                raw_reg, params
            )

            raw_norm = float(raw_rg.norm())

            # Same-actor uniform reference,
            # recorded as a secondary diagnostic.
            local_fixed_rg = gradients(
                LAM * kv.mean(),
                params
            )

            local_fixed_norm = float(
                local_fixed_rg.norm()
            )

            key = (start, step)

            # Primary reference:
            # actual Fixed KL trajectory.
            if method == "fixed":

                targets[key] = raw_norm
                target = raw_norm
                coefficient = LAM

            elif method == "no_kl":

                target = 0.0
                coefficient = 0.0

            else:

                target = targets[key]

                assert np.isfinite(raw_norm)
                assert raw_norm > 1e-10
                assert target > 1e-10

                coefficient = (
                    LAM * target / raw_norm
                )

            assert np.isfinite(coefficient)

            reg = coefficient * (
                weight * kv
            ).mean()

            g = gradients(loss, params)
            rg = gradients(reg, params)

            actual_norm = float(rg.norm())

            error = abs(actual_norm - target)

            relative_error = (
                error / max(target, 1e-10)
            )

            before = torch.cat([
                x.detach().reshape(-1).clone()
                for x in params
            ])

            optim.zero_grad(set_to_none=True)

            (loss + reg).backward()
            optim.step()

            after = torch.cat([
                x.detach().reshape(-1)
                for x in params
            ])

            assert torch.isfinite(after).all()
            assert torch.isfinite(g).all()
            assert torch.isfinite(rg).all()

            displacement = float(
                (after - initial).norm()
            )

            rows.append({
                "stage": STAGE,
                "start_batch": start,
                "method": method,
                "update": step,
                "training_batch": bi,
                "random_seed": seed,
                "base_loss": float(loss.detach()),
                "weight_mean": float(weight.mean()),
                "weight_std": float(weight.std()),
                "effective_lambda": coefficient,
                "penalty": float(reg.detach()),
                "rl_grad": float(g.norm()),
                "raw_reg_grad": raw_norm,
                "local_fixed_grad": local_fixed_norm,
                "target_reg_grad": target,
                "actual_reg_grad": actual_norm,
                "absolute_error": error,
                "relative_error": relative_error,
                "weighted_cosine": cosine(g, rg),
                "cosine_with_local_fixed":
                    cosine(rg, local_fixed_rg),
                "step_displacement": float(
                    (after - before).norm()
                ),
                "parameter_displacement":
                    displacement
            })

            # Preserve diagnostics even if a
            # subsequent assertion fails.
            pd.DataFrame(rows).to_csv(
                OUT / "partial_diagnostics.csv",
                index=False
            )

            assert relative_error < TOL, (
                method, start, step,
                target, actual_norm
            )

            # Verify that the baseline trajectory
            # reproduces the previous experiment.
            if method in ["fixed", "no_kl"]:

                previous = archive.loc[
                    (start, method, step)
                ]

                checks = {
                    "base_loss": float(loss.detach()),
                    "penalty": float(reg.detach()),
                    "reg_grad": actual_norm,
                    "parameter_displacement":
                        displacement
                }

                for metric, observed in checks.items():

                    expected = float(previous[metric])

                    np.testing.assert_allclose(
                        observed,
                        expected,
                        rtol=1e-4,
                        atol=1e-5,
                        err_msg=(
                            f"{start} {method} "
                            f"{step} {metric}"
                        )
                    )

                    baseline_checks.append({
                        "start_batch": start,
                        "method": method,
                        "update": step,
                        "metric": metric,
                        "expected": expected,
                        "observed": observed,
                        "absolute_error":
                            abs(expected-observed)
                    })

        print(
            f"[PASS] start={start} "
            f"method={method}",
            flush=True
        )

# ==========================================
# Final validation
# ==========================================

df = pd.DataFrame(rows)
checks = pd.DataFrame(baseline_checks)

expected_count = (
    len(STARTS)
    * len(METHODS)
    * max(HORIZONS)
)

assert len(df) == expected_count == 60
assert len(checks) == 80

assert not df.duplicated([
    "start_batch", "method", "update"
]).any()

for col in ["training_batch", "random_seed"]:

    assert (
        df.groupby([
            "start_batch", "update"
        ])[col].nunique() == 1
    ).all()

matched = df[
    df["method"].str.endswith("_matched")
]

assert len(matched) == 40
assert matched["relative_error"].max() < TOL

summary = df.groupby("method").agg(
    updates=("update", "count"),
    raw_grad=("raw_reg_grad", "mean"),
    target_grad=("target_reg_grad", "mean"),
    actual_grad=("actual_reg_grad", "mean"),
    max_relative_error=("relative_error", "max"),
    mean_lambda=("effective_lambda", "mean"),
    min_lambda=("effective_lambda", "min"),
    max_lambda=("effective_lambda", "max"),
    mean_cosine=("weighted_cosine", "mean"),
    mean_step_displacement=(
        "step_displacement", "mean"
    )
).reset_index()

df.to_csv(
    OUT / "matching_diagnostics.csv",
    index=False
)

checks.to_csv(
    OUT / "baseline_reproduction.csv",
    index=False
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

eval_env.close()

metadata = {
    "experiment_id": "P3.5-C-C1",
    "title": "Realized-Strength Matching Validation",
    "stage": STAGE,
    "methods": METHODS,
    "start_batches": STARTS,
    "updates": len(df),
    "matched_updates": len(matched),
    "baseline_checks": len(checks),
    "matching_tolerance": TOL,
    "max_relative_error": float(
        matched["relative_error"].max()
    ),
    "matching_reference":
        "fixed_trajectory_per_update",
    "baseline_reproduction_passed": True,
    "matching_passed": True,
    "evaluation_episodes": 0,
    "new_training_interactions": 0,
    "optimizer_restored": True,
    "critics_frozen": True,
    "teacher_frozen": True,
    "source_sha256": hashlib.sha256(
        original.read_bytes()
    ).hexdigest(),
    "checkpoint_sha256": hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()
}

(OUT / "DONE.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n===== MATCHING SUMMARY =====")
print(summary.to_string(index=False))

print("\n===== VALIDATION METADATA =====")
print(json.dumps(metadata, indent=2))

print("\nALL P3.5-C-C1 CHECKS PASSED")
