"""Build sys_1_joint_composed's SFT set (answer/abstain mix) from a single-problem probe.

    python -m scripts.build_sys_1_joint_composed_sft PROBE.json PROMPTS.json OUT.json --task math \
        --data-name math_o2 --split sft_train --hint-mix 0:0.7,1:0.3 [--extra RESAMPLE_1.json ...] \
        [--resample-out RESAMPLE_PROMPTS.json --probe-prompts PROBE_PROMPTS.json]

PROBE.json is `generate --method no_hint_reference --sample-strategy all --num-samples 8` over the
split's single problems (LeetCode: canonicalized first, pipeline.tasks.leetcode.canonicalize).
PROMPTS.json is the split's sys_1_joint_composed prompts: one row per (group, solved subparts).

Every row is ranked by difficulty -- P, the product of the probe pass rates of its unsolved
subparts (1.0 when all are solved), ascending, then their summed mean sample length descending --
and --hint-mix splits the ranking as in build_sys_2_rollback_sft.py (sys_1_joint): the hardest
share (key 1) abstains, the rest (key 0) answer. A row with every subpart solved always answers.

- key 1: ONLY <request>i</request>, i the unsolved subpart with the lowest pass rate (ties at
  random). Kept only if that subpart has a failed probe sample; marked abstained.
- key 0: "<think>" + a stitched composed generation (pipeline.commands.data): a random correct
  probe trace per unsolved subpart, and the expert solution's answer for a solved one (the trace
  answer if the grader rejects it). Re-graded; rows that fail are dropped.

Answer rows lacking a correct trace for some unsolved subpart are dropped; --resample-out writes
the probe prompts (--probe-prompts) of those subparts for another round, whose outputs come back
as --extra (merged by problem index; the ranking always comes from PROBE.json). Abstain rows over
the key-1 share by more than 5 points are trimmed, easiest first.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from pipeline.commands.data import _single_problem_trace, expert_solution_answer, stitched_composed_generation
from pipeline.core.composed import ComposedTask
from pipeline.core.hint_schedule import DifficultyProfile, parse_hint_mix, schedule_by_mix
from pipeline.core.io import load_json, save_json
from pipeline.core.method import Method, partition_path, resolve_data_name
from pipeline.tasks import get_task
from scripts.build_sys_2_rollback_sft import ABSTAIN_SHARE_TOLERANCE, trim_abstains

METHOD = "sys_1_joint_composed"
_SOLUTION_SPLIT = re.compile(r"(?:^|\n\n)Solution to Subpart (\d+):\n")


def _gt_key(task_name: str, gt, keys=None) -> str:
    if task_name == "math" and isinstance(gt, dict):
        gt = {key: gt.get(key) for key in ("problem", "answer")}
    elif keys is not None and isinstance(gt, dict):
        # Prompts may add fields (countdown: hints); compare the partition's own.
        gt = {key: gt.get(key) for key in keys}
    return json.dumps(gt, sort_keys=True, default=str)


def match_probe(probe: list[dict], problems: list[dict], task, task_name: str) -> dict[int, int]:
    """Partition problem index per probe record index (by index, else a unique ground-truth match)."""
    by_index = {p["index"]: p for p in problems}
    sample_gt = task.get_ground_truth(problems[0]) if problems else None
    keys = sorted(sample_gt) if isinstance(sample_gt, dict) else None
    by_gt: dict[str, list[dict]] = {}
    for p in problems:
        by_gt.setdefault(_gt_key(task_name, task.get_ground_truth(p), keys), []).append(p)
    matched = {}
    for record in probe:
        key = _gt_key(task_name, record.get("ground_truth"), keys)
        problem = by_index.get(record["index"])
        if problem is None or _gt_key(task_name, task.get_ground_truth(problem), keys) != key:
            candidates = by_gt.get(key, [])
            problem = candidates[0] if len(candidates) == 1 else None
        if problem is not None:
            matched[record["index"]] = problem["index"]
    return matched


def hinted_solutions(row: dict) -> dict[int, str]:
    if not row.get("hinted_subparts"):
        return {}
    parts = _SOLUTION_SPLIT.split(row["hint_sequence"])
    solutions = {int(i): s.strip() for i, s in zip(parts[1::2], parts[2::2])}
    if set(solutions) != {int(i) for i in row["hinted_subparts"]}:
        raise ValueError(f"Prompt {row['index']}: hint_sequence does not match hinted_subparts")
    return solutions


def build(probe: list[dict], extras: list[list[dict]], prompts: list[dict], problems: list[dict],
          task_name: str, mix: dict[int, float], seed: int,
          grade=None) -> tuple[list[dict], set[int], Counter]:
    """(SFT rows, probe record indices of subparts answer rows lacked a correct trace for, stats).

    grade(ground_truths, generations) -> [(correct, metadata)] defaults to ComposedTask grading.
    """
    if set(mix) - {0, 1}:
        raise ValueError(f"hint mix keys must be 0 (answer) and 1 (abstain), got {sorted(mix)}")
    task = get_task(task_name)
    if grade is None:
        grade = ComposedTask(task).check_correctness_batch
    to_problem = match_probe(probe, problems, task, task_name)
    to_record = {problem: record for record, problem in to_problem.items()}
    pass_rate, effort, samples = {}, {}, {}
    for record in probe:
        if record["index"] not in to_problem:
            continue
        problem = to_problem[record["index"]]
        pass_rate[problem] = float(record["pass_rate"])
        lengths = [s["token_count"] for s in record["samples"] if s.get("token_count")]
        effort[problem] = sum(lengths) / len(lengths) if lengths else 0.0
        samples[problem] = list(record["samples"])
    for records in extras:
        for record in records:
            problem = to_problem.get(record["index"])
            if problem is None:
                problem = match_probe([record], problems, task, task_name).get(record["index"])
            if problem is not None:
                samples.setdefault(problem, []).extend(record["samples"])

    stats = Counter()
    rows = []
    for row in prompts:
        indices = [int(i) for i in row["source_indices"]]
        if any(i not in pass_rate for i in indices):
            stats["no_probe_dropped"] += 1
            continue
        rows.append(row)
    rates, efforts = {}, {}
    for row in rows:
        solved = {int(i) for i in row["hinted_subparts"]}
        unsolved = [i for n, i in enumerate(row["source_indices"], start=1) if n not in solved]
        p = 1.0
        for i in unsolved:
            p *= pass_rate[int(i)]
        rates[row["index"]] = p
        efforts[row["index"]] = sum(effort[int(i)] for i in unsolved)
    profile = DifficultyProfile(num_samples=max((r["num_samples"] for r in probe), default=0),
                                pass_rates=rates, effort=efforts)
    schedule = schedule_by_mix(rows, profile, mix)

    rng = random.Random(seed)
    out, missing = [], set()
    answer_rows, answer_inputs = [], []
    for row in rows:
        k = len(row["source_indices"])
        solved = {int(i) for i in row["hinted_subparts"]}
        unsolved = [n for n in range(1, k + 1) if n not in solved]
        level = len(solved)
        abstain = schedule[row["index"]] == 1 and bool(unsolved)
        base = {key: v for key, v in row.items() if key != "samples"}
        if abstain:
            lowest = min(pass_rate[int(row["source_indices"][n - 1])] for n in unsolved)
            choices = [n for n in unsolved if pass_rate[int(row["source_indices"][n - 1])] == lowest]
            subpart = rng.choice(choices)
            failed = [s for s in samples[int(row["source_indices"][subpart - 1])] if not s["correct"]]
            if not failed:
                stats[f"L{level}_abstain_dropped"] += 1
                continue
            out.append({**base, "generation": f"<request>{subpart}</request>", "correct": False,
                        "abstained": True, "requested_subpart": subpart})
            stats[f"L{level}_abstain"] += 1
            continue
        traces = []
        for n in range(1, k + 1):
            problem = int(row["source_indices"][n - 1])
            clean = [t for s in samples[problem] if s["correct"]
                     for t in [_single_problem_trace(s.get("generation", ""))] if t is not None]
            traces.append(rng.choice(clean) if clean else None)
        lacking = [n for n in unsolved if traces[n - 1] is None]
        if lacking:
            stats[f"L{level}_answer_dropped"] += 1
            missing.update(to_record[int(row["source_indices"][n - 1])] for n in lacking)
            continue
        solutions = hinted_solutions(row)
        expert = {n: expert_solution_answer(task_name, s) for n, s in solutions.items()}
        if any(answer is None and traces[n - 1] is None for n, answer in expert.items()):
            stats[f"L{level}_answer_dropped"] += 1
            continue
        filled = [t if t is not None else ("", expert[n]) for n, t in enumerate(traces, start=1)]
        hinted = {n: answer if answer is not None else filled[n - 1][1] for n, answer in expert.items()}
        answer_rows.append((row, level, base))
        answer_inputs.append((filled, hinted, traces))

    generations = [stitched_composed_generation(f, h) for f, h, _ in answer_inputs]
    graded = list(grade([r["ground_truth"] for r, _, _ in answer_rows], generations)) if generations else []
    # A solved subpart whose expert answer the grader rejects falls back to a correct trace's answer.
    retry = {}
    for n, (ok, metadata) in enumerate(graded):
        filled, hinted, traces = answer_inputs[n]
        flags = (metadata or {}).get("subpart_correct") or []
        rejected = {i for i in hinted if i - 1 < len(flags) and not flags[i - 1] and traces[i - 1] is not None}
        if not ok and rejected:
            retry[n] = stitched_composed_generation(filled, {
                i: traces[i - 1][1] if i in rejected else answer for i, answer in hinted.items()})
    if retry:
        regraded = grade([answer_rows[n][0]["ground_truth"] for n in retry], list(retry.values()))
        for (n, generation), result in zip(retry.items(), regraded):
            if result[0]:
                generations[n], graded[n] = generation, result
    for (row, level, base), generation, (ok, metadata) in zip(answer_rows, generations, graded):
        if not ok:
            stats[f"L{level}_answer_regrade_failed"] += 1
            continue
        # The prompt has no assistant prefix: the response opens its own thinking.
        out.append({**base, "generation": "<think>" + generation, "correct": True, "abstained": False,
                    "metadata": metadata})
        stats[f"L{level}_answer"] += 1

    out.sort(key=lambda r: r["index"])
    ease = lambda r: (-rates[r["index"]], efforts[r["index"]])
    return trim_abstains(out, mix.get(1, 0.0), ease, stats), missing, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("probe", type=Path, help="no_hint_reference --sample-strategy all probe of the split")
    ap.add_argument("prompts", type=Path, help="the split's sys_1_joint_composed prompts")
    ap.add_argument("output", type=Path)
    ap.add_argument("--task", required=True)
    ap.add_argument("--data-name", help="partition namespace (default: the task's)")
    ap.add_argument("--split", required=True, help="partition split the probe and prompts cover (e.g. sft_train)")
    ap.add_argument("--hint-mix", default="0:0.7,1:0.3", help="shares answering (0) and abstaining (1)")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="resampling outputs to merge in")
    ap.add_argument("--resample-out", type=Path,
                    help="write the probe prompts of subparts answer rows still lack a correct trace for here")
    ap.add_argument("--probe-prompts", type=Path, help="the prompts PROBE.json was generated from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.resample_out is not None and args.probe_prompts is None:
        ap.error("--resample-out needs --probe-prompts")

    Method.load(METHOD, args.task)
    data_name = resolve_data_name(args.task, args.data_name)
    mix = parse_hint_mix(args.hint_mix)
    out, missing, stats = build(load_json(args.probe), [load_json(p) for p in args.extra],
                                load_json(args.prompts), load_json(partition_path(data_name, args.split)),
                                args.task, mix, args.seed)
    save_json(args.output, out)
    abstained = sum(r["abstained"] for r in out)
    print(f"{METHOD}: {len(out)} examples ({abstained} abstain) -> {args.output}")
    print(dict(sorted(stats.items())))
    share = abstained / len(out) if out else 0.0
    if share < mix.get(1, 0.0) - ABSTAIN_SHARE_TOLERANCE:
        print(f"WARNING: abstain share {share:.1%} is more than 5 points under the requested "
              f"{mix.get(1, 0.0):.0%}", file=sys.stderr)
    if args.resample_out is not None:
        save_json(args.resample_out, [p for p in load_json(args.probe_prompts) if p["index"] in missing])
        print(f"{len(missing)} subparts lack a correct trace -> {args.resample_out}")


if __name__ == "__main__":
    main()
