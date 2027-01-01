"""Reconstruct hint-escalation interactions from fixed-hint evaluations.

Sample i at every hint level belongs to chain i. Each chain retains all
visited generations, including its final answer or terminal abstention.
"""

import importlib.util
import itertools
from datetime import datetime
from pathlib import Path

from pipeline.core.io import load_json, save_json
from pipeline.core.composed import subpart_abstain
from pipeline.core.method import Method, REPO_ROOT

from .inference import _compute_multisample_metrics, compute_hint_metrics, count_truncation


def _load_abstain_reward():
    path = REPO_ROOT / "verl" / "recipe" / "shared" / "abstain_reward.py"
    spec = importlib.util.spec_from_file_location("chain_abstain_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _group_levels(results: dict) -> tuple[dict, int]:
    details = results.get("details")
    if not isinstance(details, list) or not details:
        raise ValueError("chain requires a nonempty eval 'details' list")
    groups = {}
    num_samples = None
    for row in details:
        if "source_index" not in row:
            raise ValueError(f"Eval row {row.get('index')}: missing source_index")
        source = row["source_index"]
        level = row.get("hint_level")
        if type(level) is not int or level < 0:
            raise ValueError(f"Source {source}: hint_level must be a nonnegative integer")
        levels = groups.setdefault(source, {})
        if level in levels:
            raise ValueError(f"Source {source}: duplicate hint level {level}")
        samples = row.get("samples", [row] if "generation" in row else None)
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"Source {source}, hint level {level}: missing samples")
        if num_samples is None:
            num_samples = len(samples)
        if len(samples) != num_samples:
            raise ValueError(f"Source {source}, hint level {level}: inconsistent sample counts")
        for sample in samples:
            if not isinstance(sample.get("generation"), str) or "correct" not in sample:
                raise ValueError(f"Source {source}, hint level {level}: sample needs generation and correct")
        levels[level] = (row, samples)
    for source, levels in groups.items():
        if sorted(levels) != list(range(max(levels) + 1)):
            raise ValueError(f"Source {source}: hint levels must be contiguous starting at 0")
    declared_samples = results.get("config", {}).get("num_samples", num_samples)
    if declared_samples != num_samples:
        raise ValueError(f"Eval config declares {declared_samples} samples, found {num_samples}")
    return groups, num_samples


def _group_subsets(results: dict) -> tuple[dict, int]:
    """Eval rows by source_index and solved set (sys_1_joint_composed: every subset of 1..K)."""
    details = results.get("details")
    if not isinstance(details, list) or not details:
        raise ValueError("chain requires a nonempty eval 'details' list")
    groups = {}
    num_samples = None
    for row in details:
        if "source_index" not in row or "hinted_subparts" not in row:
            raise ValueError(f"Eval row {row.get('index')}: missing source_index/hinted_subparts")
        source = row["source_index"]
        solved = frozenset(int(i) for i in row["hinted_subparts"])
        subsets = groups.setdefault(source, {})
        if solved in subsets:
            raise ValueError(f"Source {source}: duplicate solved subparts {sorted(solved)}")
        samples = row.get("samples", [row] if "generation" in row else None)
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"Source {source}, solved {sorted(solved)}: missing samples")
        if num_samples is None:
            num_samples = len(samples)
        if len(samples) != num_samples:
            raise ValueError(f"Source {source}, solved {sorted(solved)}: inconsistent sample counts")
        for sample in samples:
            if not isinstance(sample.get("generation"), str) or "correct" not in sample:
                raise ValueError(f"Source {source}, solved {sorted(solved)}: sample needs generation and correct")
        subsets[solved] = (row, samples)
    for source, subsets in groups.items():
        k = _num_subparts(subsets)
        expected = {frozenset(c) for n in range(k + 1) for c in itertools.combinations(range(1, k + 1), n)}
        if set(subsets) != expected:
            raise ValueError(f"Source {source}: needs a row for every subset of subparts 1..{k}")
    declared_samples = results.get("config", {}).get("num_samples", num_samples)
    if declared_samples != num_samples:
        raise ValueError(f"Eval config declares {declared_samples} samples, found {num_samples}")
    return groups, num_samples


def _num_subparts(subsets: dict) -> int:
    row = subsets.get(frozenset(), next(iter(subsets.values())))[0]
    gt = row.get("ground_truth") or {}
    return int(gt.get("num_subparts") or len(gt.get("subproblems") or []))


def _chained_sample(history: list[dict]) -> dict:
    final = history[-1]
    return {
        **final,
        "num_hints": final["hint_level"],
        "selected_hint_level": final["hint_level"],
        "turns": len(history),
        "total_token_count": sum(turn.get("token_count", 0) for turn in history),
        "stop_reason": "max_hints" if final["abstained"] else "not_abstained",
        "chain": history,
    }


def _turn(row: dict, sample: dict, sample_index: int, level: int, flags: dict) -> dict:
    turn = {
        **sample,
        "hint_level": level,
        "sample_index": sample_index,
        "source_eval_index": row["index"],
        "correct": bool(flags["correct"]),
        "abstained": bool(flags["abstained"]),
        "misplaced_abstain": bool(flags["misplaced_abstain"]),
    }
    if "hint_sequence" in row:
        turn["hint_sequence"] = row["hint_sequence"]
    return turn


def _chain_levels(levels: dict, sample_index: int, method: Method, reward, max_hints: int | None) -> dict:
    last_level = max(levels) if max_hints is None else min(max(levels), max_hints)
    history = []
    for level in range(last_level + 1):
        row, samples = levels[level]
        sample = samples[sample_index]
        flags = reward.apply_abstain(
            {"correct": sample["correct"]}, sample["generation"],
            method.abstain, 0.0, method.abstain_tag,
        )
        history.append(_turn(row, sample, sample_index, level, flags))
        if not history[-1]["abstained"]:
            break
    return _chained_sample(history)


def _chain_subsets(subsets: dict, sample_index: int, method: Method, reward, max_hints: int | None) -> dict:
    """Start with no subpart solved; each valid <request>i</request> moves to the row with i solved too."""
    k = _num_subparts(subsets)
    last_level = k if max_hints is None else min(k, max_hints)
    solved = frozenset()
    history = []
    while True:
        row, samples = subsets[solved]
        sample = samples[sample_index]
        flags = reward.apply_abstain(
            {"correct": sample["correct"]}, sample["generation"],
            method.abstain, 0.0, method.abstain_tag, num_subparts=k, hinted_subparts=sorted(solved),
        )
        turn = _turn(row, sample, sample_index, len(solved), flags)
        turn["hinted_subparts"] = sorted(solved)
        turn["requested_subpart"] = int(flags["requested_subpart"])
        history.append(turn)
        if not turn["abstained"] or len(solved) >= last_level:
            break
        solved = solved | {turn["requested_subpart"]}
    return _chained_sample(history)


def chain_results(results: dict, method: Method, max_hints: int | None = None) -> dict:
    """Build N chains per problem without generating, re-scoring, or mutating input.

    Only valid abstentions advance a chain. A non-abstaining failure terminates
    it too; correctness never determines which sample or hint level is selected.
    """
    if method.abstain is None:
        raise ValueError(f"Method {method.name} does not define an abstention policy")
    if results.get("config", {}).get("multi_turn"):
        raise ValueError("chain requires fixed-hint evaluations, not multi-turn results")
    if max_hints is not None and (type(max_hints) is not int or max_hints < 0):
        raise ValueError("max_hints must be a nonnegative integer")
    reward = _load_abstain_reward()
    by_subpart = subpart_abstain(method)
    groups, num_samples = (_group_subsets if by_subpart else _group_levels)(results)
    details = []
    flat = []
    for source, levels in groups.items():
        if by_subpart:
            first_row = levels[frozenset()][0]
            chained_samples = [_chain_subsets(levels, sample_index, method, reward, max_hints)
                               for sample_index in range(num_samples)]
        else:
            first_row = levels[0][0]
            chained_samples = [_chain_levels(levels, sample_index, method, reward, max_hints)
                               for sample_index in range(num_samples)]
        detail = {
            "index": source,
            "source_index": source,
            "variant": first_row.get("variant", "unknown"),
            "level": first_row.get("level", "unknown"),
            "ground_truth": first_row.get("ground_truth"),
            "n_samples": num_samples,
            "n_correct": sum(sample["correct"] for sample in chained_samples),
            "samples": chained_samples,
        }
        details.append(detail)
        flat.extend({
            **sample, "variant": detail["variant"], "level": detail["level"],
        } for sample in chained_samples)
    metrics = _compute_multisample_metrics(details)
    total_abstained = sum(sample["abstained"] for sample in flat)
    metrics.update({
        "total_abstained": total_abstained,
        "abstain_rate": total_abstained / len(flat),
        "avg_total_token_count": sum(sample["total_token_count"] for sample in flat) / len(flat),
        "truncation": count_truncation(flat),
    })
    return {
        **results,
        "timestamp": datetime.now().isoformat(),
        "source_timestamp": results.get("timestamp"),
        "config": {
            **results.get("config", {}),
            "method": method.name,
            "num_samples": num_samples,
            "multi_turn": True,
            "chained": True,
            "pairing": "sample_index",
            "max_hints": max_hints,
        },
        "metrics": metrics,
        "hint_metrics": compute_hint_metrics(flat),
        "details": details,
    }


def chain(
    task_name: str,
    method_name: str,
    results_path: Path,
    output_path: Path | None = None,
    max_hints: int | None = None,
) -> Path:
    """Write a separate chained evaluation, retaining existing correctness labels."""
    results_path = Path(results_path)
    output_path = Path(output_path) if output_path else results_path.with_name(
        f"{results_path.stem}_chained.json"
    )
    if output_path.resolve() == results_path.resolve() or (
        output_path.exists() and results_path.exists() and output_path.samefile(results_path)
    ):
        raise ValueError("Chained output must not overwrite the source evaluation")
    method = Method.load(method_name, task_name)
    results = chain_results(load_json(results_path), method, max_hints)
    results["source_results"] = str(results_path)
    save_json(output_path, results)
    metrics = results["metrics"]
    print(f"Chained {metrics['n_problems']} problems x {results['config']['num_samples']} samples: "
          f"accuracy={metrics['avg_accuracy']:.2%}, abstain={metrics['abstain_rate']:.2%}, "
          f"avg_hints={results['hint_metrics']['avg_hints']:.2f}")
    print(f"Saved chained results to {output_path}")
    return output_path
