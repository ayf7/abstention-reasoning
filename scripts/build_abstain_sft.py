"""Build the self-abstention SFT sets (method_a_self, method_b_abs, method_c_self) from sampled attempts.

    python scripts/build_abstain_sft.py TEACHER.json PROMPTS_DIR OUT_DIR --split sft_train
    python scripts/build_abstain_sft.py STUDENT.json PROMPTS_DIR OUT_DIR --split sft_train --labels student --hint-cost 0.11

--labels teacher (v1/v2):

TEACHER.json is a canonicalized `generate --sample-strategy all` dataset: one record per
(problem, hint level) with its `samples`. Only samples whose code ran are used. Each
record gives at most one example, and the same pick feeds all three methods:

- pass rate over ran samples < 0.5, below the top level -> abstain, from one failed sample
- otherwise, with at least one pass                      -> correct, from one passing sample

Each method's examples take that method's prompt, from create_prompts --all-hint-levels
in PROMPTS_DIR, and differ only in where an abstain example says <abstain>:

- method_a_self: in place of the whole response
- method_b_abs:  mid-thought, at a uniformly random word boundary of the thinking
- method_c_self: in place of <answer>...</answer>, after the full thinking, with the
                 trace's own separator after </think>, so <abstain> and <answer> differ only
                 inside the tag (the separator merges into the </think> token)

--labels student (v3; method_a_self and method_c_self): the samples are the SFT base model's
own, and decisions are labelled by the hint-chain rule in pipeline/core/abstention.py with
cost --hint-cost per level, as the v3 RL recipes label them:

- method_a_self: per record, abstain when its pass rate is below V*(L+1) - lam (V* by
  backward induction over the problem's levels), else one passing sample;
- method_c_self: per record, one passing sample answers, and one failed sample abstains
  when abstaining beats a failed answer there (V*(L+1) - lam > 0, V* over the samples).

--labels student --rule half (system_2_rollback, where abstaining scores 0.5 at every level): per
record, abstain when its pass rate is below 0.5, from one failed sample (method_b_abs cuts it
after a random paragraph break of the thinking), else one passing sample. Every level, the
top one included, since each (problem, level) is its own prompt there.

Pass rates count malformed samples as failures; examples come only from samples that ran
(leetcode's verdict MALFORMED; samples of tasks without a verdict all count as ran).
"""

import argparse
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline.core.abstention import shrink, thresholds
from pipeline.core.io import load_json, save_json

ABSTAIN = "<abstain>"
METHODS = ("method_a_self", "method_b_abs", "method_c_self")
_WORD_END = re.compile(r"\S(?=\s)")
_PARAGRAPH = re.compile(r"\n\n(?=\S)")


def pick(record: dict, top_level: int, rng: random.Random) -> tuple[dict, bool] | None:
    """(sample, abstain) for one record, or None when no sample ran or none passed."""
    ran = [s for s in record["samples"] if (s.get("metadata") or {}).get("verdict") != "MALFORMED"]
    passed = [s for s in ran if s["correct"]]
    if not ran:
        return None
    if record["hint_level"] < top_level and len(passed) / len(ran) < 0.5:
        return rng.choice([s for s in ran if not s["correct"]]), True
    return (rng.choice(passed), False) if passed else None


def assistant_prefix(prompt: list[dict]) -> str:
    return prompt[-1]["content"] if prompt[-1]["role"] == "assistant" else ""


def with_prompt(record: dict, prompt: list[dict]) -> dict:
    """The record under another prompt, its generation re-split at that prompt's assistant prefix."""
    response = assistant_prefix(record["prompt"]) + record["generation"]
    prefix = assistant_prefix(prompt)
    if not response.startswith(prefix):
        raise ValueError(f"record {record['index']}: response does not start with {prefix!r}")
    return {**record, "prompt": prompt, "generation": response[len(prefix):]}


def after_think(rest: str) -> str:
    """The whitespace a response puts between </think> and its next tag ("\n" if none)."""
    return re.match(r"\s*", rest).group(0) or "\n"


def abstain_example(record: dict, method: str, rng: random.Random, paragraph: bool = False) -> dict:
    """The record with its response cut off by <abstain> where `method` abstains. method_b_abs
    cuts at a random word boundary of the thinking, or with `paragraph` after a random
    paragraph break (where the model would start its next paragraph with <abstain>)."""
    gen = record["generation"]
    if method == "method_a_self":
        gen = ABSTAIN
    elif method == "method_b_abs":
        thinking = gen.partition("</think>")[0]
        if paragraph:
            gen = f"{gen[:rng.choice([m.end() for m in _PARAGRAPH.finditer(thinking)])]}{ABSTAIN}"
        else:
            cut = rng.choice([m.end() for m in _WORD_END.finditer(thinking)])
            gen = f"{gen[:cut]}\n{ABSTAIN}"
    else:
        thinking, _, rest = gen.partition("</think>")
        gen = f"{thinking}</think>{after_think(rest)}{ABSTAIN}"
    return {**record, "generation": gen}


def build(records: list[dict], prompts: dict[str, dict], seed: int,
          methods: tuple[str, ...] = METHODS) -> tuple[dict[str, list[dict]], Counter]:
    """prompts[method][(source_index, hint_level)] is that method's prompt for the record."""
    top_level = max(r["hint_level"] for r in records)
    rng = random.Random(seed)
    out, stats = {m: [] for m in methods}, Counter()
    for record in records:
        chosen = pick(record, top_level, rng)
        if chosen is None:
            stats[f"L{record['hint_level']}_dropped"] += 1
            continue
        sample, abstain = chosen
        base = {k: v for k, v in record.items() if k != "samples"}
        base.update({k: v for k, v in sample.items() if k != "generation"},
                    generation=sample["generation"], correct=not abstain, abstained=abstain)
        stats[f"L{record['hint_level']}_{'abstain' if abstain else 'correct'}"] += 1
        for m in methods:
            ex = with_prompt(base, prompts[m][record["source_index"], record["hint_level"]])
            out[m].append(abstain_example(ex, m, rng) if abstain else ex)
    return out, stats


def ran_samples(record: dict) -> list[dict]:
    return [s for s in record["samples"] if (s.get("metadata") or {}).get("verdict") != "MALFORMED"]


def student_labels(records: list[dict], lam: float, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Per record: (method_a_self abstains, method_c_self's threshold V*(L+1) - lam).

    Pass rates count every sample, malformed ones as failures, as RL scores them.
    """
    problem = np.array([r["source_index"] for r in records])
    level = np.array([r["hint_level"] for r in records])
    passed = [np.array([s["correct"] for s in r["samples"]], dtype=float) for r in records]
    level_mean = {L: np.concatenate([p for p, l in zip(passed, level) if l == L]).mean() for L in np.unique(level)}
    rate = lambda p, L: shrink(p.sum(), len(p), level_mean[L], strength)
    p_all = np.array([rate(p, L) for p, L in zip(passed, level)])
    p_a = np.array([rate(p[:len(p) // 2], L) for p, L in zip(passed, level)])
    p_b = np.array([rate(p[len(p) // 2:], L) for p, L in zip(passed, level)])
    a_abstain = p_all < thresholds(problem, level, p_a, p_b, lam)
    # method_c_self decides per attempt: its rows are the samples, each worth its own result.
    rows = np.array([i for i, p in enumerate(passed) for _ in p], dtype=int)
    c = np.concatenate(passed)
    thr = thresholds(problem[rows], level[rows], c, c, lam)
    c_thr = np.array([thr[rows == i][0] for i in range(len(records))])
    return a_abstain, c_thr


def build_student(records: list[dict], prompts: dict[str, dict], lam: float, strength: float,
                  seed: int) -> tuple[dict[str, list[dict]], Counter]:
    complete = Counter(r["source_index"] for r in records)
    top_level = max(r["hint_level"] for r in records)
    records = [r for r in records if complete[r["source_index"]] == top_level + 1]
    a_abstain, c_thr = student_labels(records, lam, strength)
    rng = random.Random(seed)
    out, stats = {"method_a_self": [], "method_c_self": []}, Counter()

    def example(record, sample, method, abstain):
        base = {k: v for k, v in record.items() if k != "samples"}
        base.update({k: v for k, v in sample.items() if k != "generation"},
                    generation=sample["generation"], correct=not abstain, abstained=abstain)
        ex = with_prompt(base, prompts[method][record["source_index"], record["hint_level"]])
        out[method].append(abstain_example(ex, method, rng) if abstain else ex)
        stats[f"{method}_L{record['hint_level']}_{'abstain' if abstain else 'correct'}"] += 1

    for record, a_abs, thr in zip(records, a_abstain, c_thr):
        ran = ran_samples(record)
        passed, failed = [s for s in ran if s["correct"]], [s for s in ran if not s["correct"]]
        if a_abs:
            example(record, rng.choice(ran or record["samples"]), "method_a_self", True)  # the response is replaced
        elif passed:
            example(record, rng.choice(passed), "method_a_self", False)
        if passed:
            example(record, rng.choice(passed), "method_c_self", False)
        if failed and thr > 0:
            example(record, rng.choice(failed), "method_c_self", True)
    return out, stats


def build_half(records: list[dict], prompts: dict[str, dict], methods: tuple[str, ...],
               seed: int) -> tuple[dict[str, list[dict]], Counter]:
    rng = random.Random(seed)
    out, stats = {m: [] for m in methods}, Counter()
    for record in records:
        rate = sum(s["correct"] for s in record["samples"]) / len(record["samples"])
        ran = ran_samples(record)
        passed, failed = [s for s in ran if s["correct"]], [s for s in ran if not s["correct"]]
        for m in methods:
            if rate < 0.5:
                pool = failed
                if m == "method_b_abs":  # it needs a paragraph break to abstain after
                    pool = [s for s in failed if _PARAGRAPH.search(s["generation"].partition("</think>")[0])]
                if not pool and m != "method_a_self":
                    stats[f"{m}_L{record['hint_level']}_dropped"] += 1
                    continue
                sample, abstain = rng.choice(pool or record["samples"]), True  # a_self: the response is replaced
            elif passed:
                sample, abstain = rng.choice(passed), False
            else:
                stats[f"{m}_L{record['hint_level']}_dropped"] += 1
                continue
            base = {k: v for k, v in record.items() if k != "samples"}
            base.update({k: v for k, v in sample.items() if k != "generation"},
                        generation=sample["generation"], correct=not abstain, abstained=abstain)
            ex = with_prompt(base, prompts[m][record["source_index"], record["hint_level"]])
            out[m].append(abstain_example(ex, m, rng, paragraph=True) if abstain else ex)
            stats[f"{m}_L{record['hint_level']}_{'abstain' if abstain else 'correct'}"] += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("teacher", type=Path, help="sampled attempts: the teacher's, or with --labels student the SFT base model's")
    ap.add_argument("prompts_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--split", required=True, choices=("sft_train", "sft_val"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", choices=("teacher", "student"), default="teacher")
    ap.add_argument("--hint-cost", type=float, help="lam per hint level (--labels student)")
    ap.add_argument("--prior-strength", type=float, default=2.0,
                    help="pseudo-samples pulling a record's pass rate toward its level's mean (--labels student)")
    ap.add_argument("--suffix", default="", help="appended to the output names, e.g. __student")
    ap.add_argument("--rule", choices=("hint_chain", "half"), default="hint_chain",
                    help="--labels student: the hint-chain rule (v3 recipes) or pass rate < 0.5 (system_2_rollback)")
    ap.add_argument("--methods", nargs="+",
                    help="Methods to build (default: all for teacher labels; method_a_self and method_c_self for student labels)")
    args = ap.parse_args()
    methods = tuple(args.methods) if args.methods else (
        METHODS if args.labels == "teacher" else ("method_a_self", "method_c_self")
    )
    def prompts_file(m: str) -> Path:
        # Self-abstention prompts already cover every level (whole chains); __all_levels
        # is what create_prompts --all-hint-levels writes.
        p = args.prompts_dir / f"{args.split}__{m}__all_levels.json"
        return p if p.exists() else args.prompts_dir / f"{args.split}__{m}.json"

    prompts = {m: {(r["source_index"], r["hint_level"]): r["prompt"] for r in load_json(prompts_file(m))}
               for m in methods}
    if args.labels == "teacher":
        out, stats = build(load_json(args.teacher), prompts, args.seed, methods=methods)
    elif args.rule == "half":
        out, stats = build_half(load_json(args.teacher), prompts, methods, args.seed)
    else:
        if args.hint_cost is None:
            ap.error("--labels student --rule hint_chain needs --hint-cost")
        out, stats = build_student(load_json(args.teacher), prompts, args.hint_cost, args.prior_strength, args.seed)
    for m, rows in out.items():
        save_json(args.out_dir / f"{args.split}__{m}{args.suffix}.json", rows)
        print(f"{m}: {len(rows)} examples -> {args.out_dir}/{args.split}__{m}{args.suffix}.json")
    print(dict(sorted(stats.items())))


if __name__ == "__main__":
    main()
