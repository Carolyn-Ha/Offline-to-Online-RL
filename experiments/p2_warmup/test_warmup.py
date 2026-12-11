from types import SimpleNamespace

from prepare_loop import build_warmup_source

SOURCE = """\
def train(config):
    for t in range(config.online_iterations):
        events.append(("interaction", t + 1))
        events.append(("insertion", t + 1))

        if t < config.offline_iterations:
            batch = offline_buffer.sample(config.batch_size)
        else:
            events.append(("sample", t + 1))
            batch = t + 1

        log_dict = trainer.train(batch)
        # Evaluate episode
        if (t + 1) % config.eval_freq == 0:
            events.append(("evaluation", t + 1))
"""

STEPS = 10000

for warmup in (0, 128, 500, 1000):

    events = []

    trainer = SimpleNamespace(
        train=lambda batch: events.append(
            ("update", batch)
        )
    )

    ns = {
        "events": events,
        "trainer": trainer,
    }

    source = build_warmup_source(
        SOURCE, warmup
    )

    exec(compile(source, "<test>", "exec"), ns)

    config = SimpleNamespace(
        offline_iterations=0,
        online_iterations=STEPS,
        eval_freq=500,
        batch_size=256,
    )

    ns["train"](config)

    def steps(event):
        return [
            t for name, t in events
            if name == event
        ]

    assert steps("interaction") == list(
        range(1, STEPS + 1)
    )

    assert steps("insertion") == list(
        range(1, STEPS + 1)
    )

    expected_updates = list(
        range(warmup + 1, STEPS + 1)
    )

    assert steps("sample") == expected_updates
    assert steps("update") == expected_updates

    assert steps("evaluation") == list(
        range(500, STEPS + 1, 500)
    )

    print(
        f"W={warmup:4d} | "
        f"interactions={len(steps('interaction'))} | "
        f"updates={len(steps('update'))} | "
        f"first_update={steps('update')[0]} | "
        f"evaluations={len(steps('evaluation'))} | PASS"
    )

print("ALL CPU WARMUP TESTS PASSED")
