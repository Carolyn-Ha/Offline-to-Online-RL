import ast
import textwrap
import difflib
from pathlib import Path

CORE = Path("algorithms/finetune/cal_ql.py")


def extract_train(source):
    tree = ast.parse(source)

    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "train"
    ]

    assert len(nodes) == 1

    node = nodes[0]
    lines = source.splitlines(keepends=True)

    return "".join(
        lines[node.lineno - 1:node.end_lineno]
    )


def build_warmup_source(source, warmup):

    assert isinstance(warmup, int)
    assert warmup >= 0

    if warmup == 0:
        return source

    start = (
        "        if t < config.offline_iterations:\n"
        "            batch = offline_buffer.sample"
        "(config.batch_size)\n"
    )

    end = "        # Evaluate episode\n"

    assert source.count(start) == 1
    assert source.count(end) == 1

    i = source.index(start)
    j = source.index(end)

    assert i < j

    block = source[i:j]

    assert block.count(
        "log_dict = trainer.train(batch)"
    ) == 1

    guard = (
        "        if (t < config.offline_iterations "
        "or t - config.offline_iterations "
        f">= {warmup}):\n"
    )

    patched = (
        source[:i]
        + guard
        + textwrap.indent(block, "    ")
        + source[j:]
    )

    compile(patched, "<p2_warmup>", "exec")

    return patched


def main():

    original = extract_train(CORE.read_text())

    assert build_warmup_source(
        original, 0
    ) == original

    print("[PASS] W=0 preserves original source")

    for w in (128, 500, 1000):

        patched = build_warmup_source(
            original, w
        )

        compile(patched, "<warmup>", "exec")

        print(f"[PASS] W={w}: compilation")

    patched = build_warmup_source(
        original, 500
    )

    print("\n===== SOURCE DIFF =====")

    print("".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile="original",
        tofile="warmup_500",
    )))

    print("ALL SOURCE CHECKS PASSED")


if __name__ == "__main__":
    main()
