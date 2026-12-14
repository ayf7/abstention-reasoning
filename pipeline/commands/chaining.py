"""Reconstruct hint-escalation interactions from fixed-hint evaluations.

Sample i at every hint level belongs to chain i. Each chain retains all
visited generations, including its final answer or terminal abstention.
"""

import importlib.util
from datetime import datetime
from pathlib import Path

from pipeline.core.io import load_json, save_json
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
    groups, num_samples = _group_levels(results)
    reward = _load_abstain_reward()
    details = []
    flat = []
    for source, levels in groups.items():
        last_level = max(levels) if max_hints is None else min(max(levels), max_hints)
        first_row = levels[0][0]
        chained_samples = []
        for sample_index in range(num_samples):
            history = []
            for level in range(last_level + 1):
                row, samples = levels[level]
                sample = samples[sample_index]
                flags = reward.apply_abstain(
                    {"correct": sample["correct"]}, sample["generation"],
                    method.abstain, 0.0, method.abstain_tag,
                )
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
                history.append(turn)
                if not turn["abstained"]:
                    break
            final = history[-1]
            chained_samples.append({
                **final,
                "num_hints": final["hint_level"],
                "selected_hint_level": final["hint_level"],
                "turns": len(history),
                "total_token_count": sum(turn.get("token_count", 0) for turn in history),
                "stop_reason": "max_hints" if final["abstained"] else "not_abstained",
                "chain": history,
            })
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
