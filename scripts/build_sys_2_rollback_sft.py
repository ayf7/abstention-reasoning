"""Build sys_2_rollback's SFT set (abstain mix) from a probe of the SFT prompts.

    python scripts/build_sys_2_rollback_sft.py PROBE.json PROMPTS.json OUT.json --task countdown \
        --hint-mix 0:0.7,1:0.3 [--extra RESAMPLE_1.json ...] \
        [--resample-out RESAMPLE_PROMPTS.json --probe-prompts PROBE_PROMPTS.json]

PROBE.json is `generate --method hint_reference --sample-strategy all --num-samples 8` over the
hint_reference prompts of the split: one record per (problem, hint level) row, holding its
samples. PROMPTS.json is the split's sys_2_rollback prompts (same rows, same assistant prefix).

Every row is ranked by difficulty -- pass rate ascending, then mean sample length descending
-- and --hint-mix ("0:0.7,1:0.3") splits the ranking: the hardest share (key 1) abstains, the
rest (key 0) answer. Both get the sys_2_rollback prompt; no hint is ever supplied.

- key 0: a random correct sample.
- key 1: a random failed sample (any failure, including a truncated one), cut after a random
  paragraph break of its thinking and followed by the method's abstain tag
  (<request></request>); marked abstained. LeetCode probes should be canonicalized first
  (pipeline.tasks.leetcode.canonicalize), so a correct answer without <answer> tags is not
  counted as a failure.

Rows without a usable sample are dropped and counted. Dropped answer rows push the abstain
share above the mix, so when it ends up more than 5 points over the key-1 share, the easiest
abstain rows (highest pass rate, then shortest samples) are trimmed until it matches. --extra adds samples from resampling
runs (merged into their rows by index); the ranking always comes from PROBE.json alone, so it
does not move between rounds. --resample-out writes the probe prompts (--probe-prompts, the
hint_reference prompts PROBE.json was generated from) of the key-0 rows that still lack a correct
sample, for the next resampling round (empty when none do).

With --method sys_1_joint, abstention is just the request tag, before any thinking.
A failed sample is still required, but no paragraph break is needed.
"""

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

from pipeline.core.hint_schedule import DifficultyProfile, parse_hint_mix, schedule_by_mix
from pipeline.core.io import load_json, save_json
from pipeline.core.method import Method

METHOD = "sys_2_rollback"
ABSTAIN_SHARE_TOLERANCE = 0.05
_PARAGRAPH = re.compile(r"\n\n(?=\S)")


def profile_of(records: list[dict]) -> DifficultyProfile:
    """Pass rate and mean sample length per row index."""
    rates, effort = {}, {}
    for r in records:
        rates[r["index"]] = float(r["pass_rate"])
        lengths = [s["token_count"] for s in r["samples"] if s.get("token_count")]
        if lengths:
            effort[r["index"]] = sum(lengths) / len(lengths)
    return DifficultyProfile(num_samples=max(r["num_samples"] for r in records), pass_rates=rates, effort=effort)


def assistant_prefix(prompt: list[dict]) -> str:
    return prompt[-1]["content"] if prompt[-1]["role"] == "assistant" else ""


def regenerate(generation: str, old_prompt: list[dict], new_prompt: list[dict]) -> str:
    """A generation re-split at the new prompt's assistant prefix."""
    response = assistant_prefix(old_prompt) + generation
    prefix = assistant_prefix(new_prompt)
    if not response.startswith(prefix):
        raise ValueError(f"response does not start with {prefix!r}")
    return response[len(prefix):]


def cut_points(generation: str) -> list[int]:
    """Ends of the paragraph breaks inside the thinking, where an abstain tag can start."""
    thinking = generation.partition("</think>")[0]
    return [m.end() for m in _PARAGRAPH.finditer(thinking)]


def build(probe: list[dict], extras: list[list[dict]], prompts: list[dict], mix: dict[int, float],
          tag: str, seed: int, *, before_think: bool = False) -> tuple[list[dict], list[dict], Counter]:
    """(SFT rows, probe records of key-0 rows lacking a correct sample, stats)."""
    if set(mix) - {0, 1}:
        raise ValueError(f"hint mix keys must be 0 (answer) and 1 (abstain), got {sorted(mix)}")
    schedule = schedule_by_mix(probe, profile_of(probe), mix)
    samples = {r["index"]: list(r["samples"]) for r in probe}
    for records in extras:
        for r in records:
            samples[r["index"]].extend(r["samples"])
    by_row = {(p["source_index"], p["hint_level"]): p for p in prompts}

    rng = random.Random(seed)
    out, missing, stats = [], [], Counter()
    profile, probe_index = profile_of(probe), {}
    for record in sorted(probe, key=lambda r: r["index"]):
        abstain = schedule[record["index"]] == 1
        pool = samples[record["index"]]
        if abstain:
            pool = [s for s in pool if not s["correct"]]
        else:
            pool = [s for s in pool if s["correct"]]
        target = by_row[record["source_index"], record["hint_level"]]
        sample, generation = None, None
        if abstain and before_think:
            if pool:
                sample, generation = rng.choice(pool), tag
        elif abstain:
            cuttable = [(s, g, points) for s in pool
                        for g in [regenerate(s["generation"], record["prompt"], target["prompt"])]
                        for points in [cut_points(g)] if points]
            if cuttable:
                sample, g, points = rng.choice(cuttable)
                generation = g[:rng.choice(points)] + tag
        elif pool:
            sample = rng.choice(pool)
            generation = regenerate(sample["generation"], record["prompt"], target["prompt"])
        key = f"L{record['hint_level']}_{'abstain' if abstain else 'answer'}"
        if sample is None:
            stats[f"{key}_dropped"] += 1
            if not abstain:
                missing.append(record)
            continue
        row = {k: v for k, v in record.items() if k != "samples"}
        row.update({k: v for k, v in sample.items() if k != "generation"})
        row.update(index=target["index"], prompt=target["prompt"], generation=generation,
                   correct=not abstain, abstained=abstain)
        out.append(row)
        probe_index[id(row)] = record["index"]
        stats[key] += 1
    # Easiest first: highest pass rate, then shortest samples.
    ease = lambda r: (-profile.pass_rates[probe_index[id(r)]], profile.effort.get(probe_index[id(r)], 0.0))
    return trim_abstains(out, mix.get(1, 0.0), ease, stats), missing, stats


def trim_abstains(rows: list[dict], share: float, ease, stats: Counter) -> list[dict]:
    """Drop the easiest abstain rows when abstains exceed `share` by more than the tolerance."""
    abstains = [r for r in rows if r["abstained"]]
    answers = len(rows) - len(abstains)
    if share >= 1 or not rows or len(abstains) / len(rows) <= share + ABSTAIN_SHARE_TOLERANCE:
        return rows
    keep = round(share * answers / (1 - share))
    easiest = sorted(abstains, key=ease)
    dropped = {id(r) for r in easiest[:len(abstains) - keep]}
    for r in easiest[:len(abstains) - keep]:
        stats[f"L{r['hint_level']}_abstain_trimmed"] += 1
        stats[f"L{r['hint_level']}_abstain"] -= 1
    return [r for r in rows if id(r) not in dropped]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("probe", type=Path, help="hint_reference --sample-strategy all probe of the split")
    ap.add_argument("prompts", type=Path, help="the split's sys_2_rollback prompts")
    ap.add_argument("output", type=Path)
    ap.add_argument("--task", required=True, help="task whose sys_2_rollback config gives the abstain tag")
    ap.add_argument("--method", choices=(METHOD, "sys_1_joint"), default=METHOD,
                    help="target method (default: sys_2_rollback)")
    ap.add_argument("--hint-mix", default="0:0.7,1:0.3", help="shares answering (0) and abstaining (1)")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="resampling outputs to merge in")
    ap.add_argument("--resample-out", type=Path,
                    help="write the probe prompts of key-0 rows still lacking a correct sample here")
    ap.add_argument("--probe-prompts", type=Path, help="the prompts PROBE.json was generated from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.resample_out is not None and args.probe_prompts is None:
        ap.error("--resample-out needs --probe-prompts")

    method = Method.load(args.method, args.task)
    probe = load_json(args.probe)
    out, missing, stats = build(probe, [load_json(p) for p in args.extra], load_json(args.prompts),
                                parse_hint_mix(args.hint_mix), method.abstain_tag, args.seed,
                                before_think=method.abstain == "before_think")
    save_json(args.output, out)
    abstained = sum(r["abstained"] for r in out)
    print(f"{method.name}: {len(out)} examples ({abstained} abstain) -> {args.output}")
    print(dict(sorted(stats.items())))
    wanted_share = parse_hint_mix(args.hint_mix).get(1, 0.0)
    share = abstained / len(out) if out else 0.0
    if share < wanted_share - ABSTAIN_SHARE_TOLERANCE:
        print(f"WARNING: abstain share {share:.1%} is more than 5 points under the requested {wanted_share:.0%} "
              f"({sum(v for k, v in stats.items() if 'abstain_dropped' in k)} abstain rows had no usable failed sample)",
              file=sys.stderr)
    if args.resample_out is not None:
        wanted = {r["index"] for r in missing}
        save_json(args.resample_out, [p for p in load_json(args.probe_prompts) if p["index"] in wanted])
        print(f"{len(missing)} answer rows lack a correct sample -> {args.resample_out}")


if __name__ == "__main__":
    main()
