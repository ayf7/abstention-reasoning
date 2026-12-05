"""Rewrite a generated dataset into the canonical answer format and re-score it.

    python -m pipeline.tasks.leetcode.canonicalize IN.json OUT.json

Each generation (a record's, or each of its `samples` for --sample-strategy all)
goes through `canonicalize`; rewritten ones are re-verified and their `correct` /
`metadata` replaced, and an "all" record's pass rate is recomputed. Generations
that cannot be rewritten (thinking never closed, no code after it) are kept unchanged.
"""

import argparse
from collections import Counter
from pathlib import Path

from pipeline.core.io import load_json, save_json
from pipeline.tasks.leetcode.task import LeetCodeTask, canonicalize


def canonicalize_dataset(records: list[dict]) -> tuple[list[dict], Counter]:
    out = [{**r, "samples": [dict(s) for s in r["samples"]]} if "samples" in r else dict(r) for r in records]
    # (sample dict to update, its ground truth): a record's samples, or the record itself
    units = [(s, r["ground_truth"]) for r in out for s in r.get("samples", [r])]
    rewritten = [(s, gt, g) for s, gt in units if (g := canonicalize(s["generation"])) is not None]
    scored = LeetCodeTask().check_correctness_batch([gt for _, gt, _ in rewritten], [g for _, _, g in rewritten])
    for (s, _, g), (ok, meta) in zip(rewritten, scored):
        s.update(generation=g, correct=ok, metadata=meta, canonicalized=True)
    for r in out:
        if "samples" in r:
            r["num_correct_samples"] = sum(s["correct"] for s in r["samples"])
            r["pass_rate"] = r["num_correct_samples"] / r["num_samples"]
    stats = Counter(s["metadata"]["verdict"] for s, _ in units)
    stats["not_rewritable"] = len(units) - len(rewritten)
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("output must differ from input")
    records, stats = canonicalize_dataset(load_json(args.input))
    save_json(args.output, records)
    print(f"{args.input.name}: {dict(stats)} -> {args.output}")


if __name__ == "__main__":
    main()
