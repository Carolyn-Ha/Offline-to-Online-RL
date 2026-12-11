import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from prepare_loop import (
    extract_train,
    build_warmup_source,
)

P2_FILE = Path(__file__).resolve()

P2_CORE = Path("algorithms/finetune/cal_ql.py")

P2_BASE = Path(
    "experiments/e2_5_b_online_pilot.py"
)

P2_P1 = Path(
    "experiments/p1_cvae/online_study.py"
)

P2_ROOT = Path("results/p2_warmup/online")


def p2_sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def p2_replace(source, old, new):
    assert source.count(old) == 1, (
        "Source anchor mismatch: " + old
    )
    return source.replace(old, new, 1)


def p2_build_loop(warmup):

    source = extract_train(
        P2_CORE.read_text()
    )

    source = build_warmup_source(
        source, warmup
    )

    anchor = (
        "    for t in range(int(config.offline_iterations)"
        " + int(config.online_iterations)):\n"
    )

    source = p2_replace(
        source,
        anchor,
        "    _p2_start(trainer, config)\n" + anchor,
    )

    anchor = "        # Evaluate episode\n"

    source = p2_replace(
        source,
        anchor,
        "        _p2_record(t, config, trainer, online_buffer)\n"
        + anchor,
    )

    compile(source, "<p2_core>", "exec")

    return source


def p2_install(ns, opt, run):

    # Reuse the original P1 installation.
    install(ns, opt, run)

    core = ns["core"]

    import torch

    warmup = P2_WARMUP
    trace = run / "warmup_trace.csv"

    models = (
        "actor",
        "critic_1",
        "critic_2",
        "target_critic_1",
        "target_critic_2",
        "log_alpha",
        "log_alpha_prime",
    )

    initial = {}

    def snapshot(trainer):
        return {
            f"{name}.{key}": value.detach().cpu().clone()
            for name in models
            for key, value in getattr(
                trainer, name
            ).state_dict().items()
        }

    def start(trainer, config):

        assert config.offline_iterations == 0
        assert config.online_iterations == opt.steps
        assert trainer.pilot_step == 0
        assert trainer.total_it == 60000

        if warmup > 0:
            initial.update(snapshot(trainer))

        with trace.open("w", newline="") as f:
            csv.writer(f).writerow([
                "env_step",
                "update_step",
                "total_it",
                "buffer_size",
                "warmup_active",
            ])

    def record(t, config, trainer, buffer):

        env_step = t + 1

        expected_updates = max(
            0, env_step - warmup
        )

        assert trainer.pilot_step == expected_updates

        assert trainer.total_it == (
            60000 + expected_updates
        )

        assert buffer._size == min(
            env_step, config.buffer_size
        )

        if warmup > 0 and env_step == warmup:

            current = snapshot(trainer)

            assert current.keys() == initial.keys()

            for key in initial:
                assert torch.equal(
                    current[key], initial[key]
                ), f"Parameter changed: {key}"

            print(
                "[P2 FROZEN PARAMETERS PASS]",
                flush=True,
            )

            initial.clear()

        with trace.open("a", newline="") as f:
            csv.writer(f).writerow([
                env_step,
                trainer.pilot_step,
                trainer.total_it,
                buffer._size,
                int(env_step <= warmup),
            ])

    loop = p2_build_loop(warmup)

    (run / "warmup_executed_loop.py").write_text(
        loop
    )

    metadata = {
        "warmup": warmup,
        "interaction_budget": opt.steps,
        "expected_updates": opt.steps - warmup,
        "arm": opt.arm,
        "seed": opt.seed,
        "core_sha256": p2_sha(P2_CORE),
        "base_sha256": p2_sha(P2_BASE),
        "p1_sha256": p2_sha(P2_P1),
        "p2_sha256": p2_sha(P2_FILE),
    }

    (run / "p2_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    # Compile into the existing core namespace.
    # Only this process receives the modified loop.
    core.__dict__["_p2_start"] = start
    core.__dict__["_p2_record"] = record

    local = {}

    exec(
        compile(loop, "<p2_core>", "exec"),
        core.__dict__,
        local,
    )

    core.train.__wrapped__ = local["train"]


def p2_wrapper_source():

    source = P2_P1.read_text()

    source = p2_replace(
        source,
        "ROOT = Path('results/p1_cvae/online')",
        "ROOT = Path('results/p2_warmup/online')",
    )

    source = p2_replace(
        source,
        "'_install_study':install",
        "'_install_study':p2_install",
    )

    compile(source, "<p2_wrapper>", "exec")

    return source


def p2_main():

    global P2_WARMUP

    parser = argparse.ArgumentParser(
        add_help=False
    )

    parser.add_argument(
        "--warmup", type=int, default=0
    )

    parser.add_argument(
        "--check-only", action="store_true"
    )

    args, remaining = parser.parse_known_args()

    P2_WARMUP = args.warmup

    assert P2_WARMUP >= 0

    if args.check_only:

        for w in (0, 128, 500, 1000):

            p2_build_loop(w)

            print(
                f"[PASS] W={w}: integrated loop compilation"
            )

        p2_wrapper_source()

        print("[PASS] P1 wrapper transformation")
        print("ALL P2 INTEGRATION SOURCE CHECKS PASSED")

        return

    def argument(name):
        assert remaining.count(name) == 1
        return remaining[remaining.index(name) + 1]

    assert remaining[0] == "online"
    assert argument("--arm") in ("no_kl", "fixed")

    steps = int(argument("--steps"))
    freq = int(argument("--eval-freq"))
    name = argument("--name")

    assert 0 <= P2_WARMUP < steps
    assert freq > 0 and steps % freq == 0

    run = P2_ROOT / name
    assert not run.exists(), run

    # Retain P1's original CLI and configuration.
    sys.path.insert(
        0, str(P2_P1.resolve().parent)
    )

    sys.argv = [str(P2_P1), *remaining]

    source = p2_wrapper_source()

    globals()["__file__"] = str(P2_P1.resolve())

    exec(
        compile(source, str(P2_P1), "exec"),
        globals(),
    )


if __name__ == "__main__":
    p2_main()
