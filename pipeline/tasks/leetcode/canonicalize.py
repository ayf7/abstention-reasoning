"""Rewrite a generated dataset into the canonical answer format and re-score it.

    python -m pipeline.tasks.leetcode.canonicalize IN.json OUT.json

Each record's generation goes through `canonicalize`; rewritten records are
re-verified and their `correct` / `metadata` replaced. Records that cannot be
rewritten (thinking never closed, no code after it) are kept unchanged.

`--sample-strategy all` records (one per prompt, with a `samples` list) are
rewritten sample by sample, and their pass_rate / num_correct_samples / correct
are recomputed from the re-scored samples.
"""

import argparse
from collections import Counter
from pathlib import Path

from pipeline.core.io import load_json, save_json
from pipeline.tasks.leetcode.task import LeetCodeTask, canonicalize


def canonicalize_dataset(records: list[dict]) -> tuple[list[dict], Counter]:
    out = [dict(r, samples=[dict(s) for s in r["samples"]]) if "samples" in r else dict(r) for r in records]
    # (record holding the generation, ground truth); a sample's ground truth is its record's.
    units = [(s, r["ground_truth"]) for r in out for s in r["samples"]] if out and "samples" in out[0] \
        else [(r, r["ground_truth"]) for r in out]
    rewritten = [(u, gt, g) for u, gt in units if (g := canonicalize(u["generation"])) is not None]
    scored = LeetCodeTask().check_correctness_batch([gt for _, gt, _ in rewritten], [g for _, _, g in rewritten])
    for (u, _, g), (ok, meta) in zip(rewritten, scored):
        u.update(generation=g, correct=ok, metadata=meta, canonicalized=True)
    for r in out:
        if "samples" in r:
            n = sum(s["correct"] for s in r["samples"])
            r.update(pass_rate=n / len(r["samples"]), num_correct_samples=n, correct=n > 0)
    stats = Counter((u.get("metadata") or {}).get("verdict") for u, _ in units)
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
