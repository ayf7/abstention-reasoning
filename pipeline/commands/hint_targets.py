"""Annotate a method's rl_val prompts with hint targets from a reference evaluation.

The reference is a hint_reference RL run evaluated on rl_val at every hint
level with N samples (`evaluate --split rl_val --num-samples N`). The output is
a new parquet next to the method's rl_val file; the base file is never changed:

    data/<data>/problems_with_format/rl_val__<method>__ref-<run>[-t<tokens>][-th<threshold>].parquet

Composed methods (--compose-k K) use a hint_reference_composed run evaluated the same
way (`evals/rl_val_k<K>_<N>s.json`, default budget 2048*K); each K-problem group is one
problem, and its optimal level is the fewest hints on the best subparts with which the
reference solves all K.

Added columns (scalars and strings only, so they pass through verl's dataset
collation unchanged):
    ref_run_id          reference hint_reference run folder
    ref_problem_id      problem id the target belongs to (source_index, else index)
    ref_optimal_k       smallest hint level with reference P(correct) > threshold
    ref_fallback        True when no level passed (ref_optimal_k is then ref_max_k)
    ref_max_k           highest hint level the reference was evaluated at
    ref_p_correct       JSON list of reference P(correct) at levels 0..ref_max_k
    ref_should_abstain  fixed-hint-level rows only: hint_level < ref_optimal_k
Provenance (reference eval and base file hashes, threshold, eval config) is
stored in the parquet schema metadata under `hint_target`.
"""

import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

from pipeline.core.hint_targets import (
    DEFAULT_PARETO_EPS,
    DEFAULT_PARETO_LAMBDA,
    DEFAULT_THRESHOLD,
    build_hint_targets,
    hint_acc_score,
    select_hint_acc,
)
from pipeline.core.io import _json_shards, json_exists, load_json, load_parquet_shards
from pipeline.core.method import REPO_ROOT, Method, resolve_data_name, resolve_models_name
from pipeline.core.method_names import HINT_REFERENCE

DEFAULT_REF_SAMPLES = 10
DEFAULT_REF_MAX_NEW_TOKENS = 2048  # hint_reference's RL response budget, per subpart for composed methods
METADATA_KEY = b"hint_target"
REF_COLUMNS = ("ref_run_id", "ref_problem_id", "ref_optimal_k", "ref_fallback", "ref_max_k", "ref_p_correct", "ref_should_abstain")


def reference_method_name(compose_k: int | None = None) -> str:
    """hint_reference, or hint_reference_composed for composed methods (compose_k set)."""
    return f"{HINT_REFERENCE}_composed" if compose_k else HINT_REFERENCE


def default_ref_max_new_tokens(compose_k: int | None = None) -> int:
    """The reference eval's default budget: 2048, or 2048*K for K composed subparts."""
    return DEFAULT_REF_MAX_NEW_TOKENS * (compose_k or 1)


def reference_eval_path(task_name: str, models_name: str, ref_run_id: str,
                        num_samples: int = DEFAULT_REF_SAMPLES,
                        max_new_tokens: int | None = None,
                        compose_k: int | None = None) -> Path:
    """`models/<models>/hint_reference_rl/<run>/evals/rl_val_<N>s[_t<tokens>].json`.

    Composed (compose_k=K): `hint_reference_composed_rl/<run>/evals/rl_val_k<K>_<N>s[_t<tokens>].json`,
    where the token tag marks a budget other than 2048*K."""
    default_tokens = default_ref_max_new_tokens(compose_k)
    if max_new_tokens is None:
        max_new_tokens = default_tokens
    suffix = (f"_k{compose_k}" if compose_k else "") + (f"_{num_samples}s" if num_samples > 1 else "") + (
        f"_t{max_new_tokens}" if max_new_tokens != default_tokens else "")
    return Method.load(reference_method_name(compose_k), task_name).eval_path(
        models_name, "rl", ref_run_id, "rl_val", suffix)


def annotated_val_desc(ref_run_id: str, max_new_tokens: int | None = None,
                       threshold: float = DEFAULT_THRESHOLD, compose_k: int | None = None) -> str:
    desc = f"ref-{ref_run_id}"
    if max_new_tokens is not None and max_new_tokens != default_ref_max_new_tokens(compose_k):
        desc += f"-t{max_new_tokens}"
    if threshold != DEFAULT_THRESHOLD:
        desc += f"-th{threshold:g}"
    return desc


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _problem_keys(table) -> list[int]:
    """Problem id per row: source_index for per-hint-level files, index otherwise.

    Cross-checked against primitive.index, which every prompts file carries."""
    key_column = "source_index" if "source_index" in table.column_names else "index"
    keys = table.column(key_column).to_pylist()
    if "primitive" in table.column_names:
        for row, (key, primitive) in enumerate(zip(keys, table.column("primitive").to_pylist())):
            if isinstance(primitive, dict) and "index" in primitive and primitive["index"] != key:
                raise ValueError(f"Row {row}: {key_column}={key} but primitive.index={primitive['index']}")
    return [int(key) for key in keys]


def _check_composed_groups(table, keys: list[int], results: dict, compose_k: int) -> None:
    """Composed prompts and reference must group the same K source problems under each id.

    Groups are the create_prompts seed's shuffle of the partition, so a different seed or
    partition would silently pair prompts with another group's targets."""
    if "source_indices" not in table.column_names:
        raise ValueError("Composed rl_val prompts lack source_indices; re-run create_prompts")
    reference: dict[int, list[int]] = {}
    for row in results["details"]:
        if "source_indices" not in row:
            raise ValueError(f"Reference row {row.get('index')} lacks source_indices; not a composed evaluation")
        group = [int(i) for i in row["source_indices"]]
        if reference.setdefault(int(row["source_index"]), group) != group:
            raise ValueError(f"Reference group {row['source_index']} has conflicting source_indices")
    for key, group in zip(keys, table.column("source_indices").to_pylist()):
        group = [int(i) for i in group]
        if len(group) != compose_k:
            raise ValueError(f"Prompt group {key} has {len(group)} subparts, expected K={compose_k}")
        if reference[key] != group:
            raise ValueError(f"Prompt group {key} is problems {group} but the reference's is {reference[key]}; "
                             "prompts and reference were composed with different seeds or partitions")


def annotate_val(
    task_name: str,
    method_name: str,
    ref_run_id: str,
    data_name: str | None = None,
    models_name: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    ref_num_samples: int = DEFAULT_REF_SAMPLES,
    ref_max_new_tokens: int | None = None,
    ref_eval_path: Path | None = None,
    prompts_path: Path | None = None,
    output_path: Path | None = None,
    force: bool = False,
    compose_k: int | None = None,
) -> Path:
    """Write `<method>`'s rl_val prompts with per-problem reference hint targets.

    Composed methods (K problems per datapoint) take their targets from a
    hint_reference_composed run with the same K: a group's optimal level is the
    fewest hints, placed on the best subparts, with which the reference solves all K
    (pipeline/core/hint_targets.py). ref_max_new_tokens defaults to 2048, or 2048*K."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    method = Method.load(method_name, task_name)
    method.set_compose_k(compose_k)
    compose_k = method.compose_k if method.composed else None
    reference = reference_method_name(compose_k)
    if ref_max_new_tokens is None:
        ref_max_new_tokens = default_ref_max_new_tokens(compose_k)
    data_name = resolve_data_name(task_name, data_name)
    models_name = resolve_models_name(data_name, models_name)
    ref_eval_path = Path(ref_eval_path) if ref_eval_path else reference_eval_path(
        task_name, models_name, ref_run_id, ref_num_samples, ref_max_new_tokens, compose_k)
    prompts_path = Path(prompts_path) if prompts_path else method.formatted_path(data_name, "rl_val")
    output_path = Path(output_path) if output_path else method.formatted_path(
        data_name, "rl_val", annotated_val_desc(ref_run_id, ref_max_new_tokens, threshold, compose_k))

    if not json_exists(ref_eval_path):
        compose_arg = f" --compose-k {compose_k}" if compose_k else ""
        prompts_hint = (
            f"  (needs data/{data_name}/problems_with_format/rl_val__{reference}__k{compose_k}.parquet; if missing:\n"
            f"   python -m pipeline create_prompts --task {task_name} --data-name {data_name} "
            f"--method {reference}{compose_arg} --split rl_val)\n"
        ) if compose_k else ""
        raise FileNotFoundError(
            f"No reference evaluation at {ref_eval_path}. Run:\n"
            + prompts_hint +
            f"  python -m pipeline evaluate --task {task_name} --data-name {data_name} "
            f"--method {reference}{compose_arg} --run-id {ref_run_id} --model rl --split rl_val "
            f"--num-samples {ref_num_samples} --temperature 1.0 --top-p 1.0 "
            f"--max-new-tokens {ref_max_new_tokens}"
            + ("" if ref_max_new_tokens == default_ref_max_new_tokens(compose_k) else f" --output {ref_eval_path}")
        )
    prompt_shards = load_parquet_shards(prompts_path)
    if len(prompt_shards) != 1:
        raise ValueError(f"annotate_val expects a single rl_val parquet, found {len(prompt_shards)} shards")
    eval_files = [ref_eval_path] if ref_eval_path.exists() else _json_shards(ref_eval_path)
    provenance = {
        "ref_run_id": ref_run_id,
        "ref_eval": _relative(ref_eval_path),
        "ref_eval_sha256": _sha256(eval_files),
        "base_prompts": _relative(prompts_path),
        "base_sha256": _sha256(prompt_shards),
        "threshold": threshold,
        "method": method.name,
        "data_name": data_name,
    }
    if compose_k:
        provenance["compose_k"] = compose_k
    if output_path.exists() and not force:
        existing = pq.read_schema(output_path).metadata or {}
        if METADATA_KEY in existing:
            recorded = json.loads(existing[METADATA_KEY])
            if all(recorded.get(key) == value for key, value in provenance.items()):
                print(f"Hint targets up to date: {output_path}")
                return output_path
        print(f"Rebuilding {output_path}: reference eval, base prompts or threshold changed")

    results = load_json(ref_eval_path)
    config = results.get("config", {})
    if config.get("num_samples") != ref_num_samples:
        raise ValueError(f"{ref_eval_path} has num_samples={config.get('num_samples')}, expected {ref_num_samples}")
    if config.get("max_new_tokens") != ref_max_new_tokens:
        raise ValueError(
            f"{ref_eval_path} has max_new_tokens={config.get('max_new_tokens')}, expected {ref_max_new_tokens}")
    targets = build_hint_targets(results, threshold)

    table = pq.read_table(prompt_shards[0])
    present = [column for column in REF_COLUMNS if column in table.column_names]
    if present:
        raise ValueError(f"{prompts_path} already has hint target columns {present}; pass the base rl_val file")
    keys = _problem_keys(table)
    missing = sorted(set(keys) - set(targets))
    extra = sorted(set(targets) - set(keys))
    if missing or extra:
        raise ValueError(
            f"Problem sets differ: {len(missing)} prompt problems lack reference results "
            f"(e.g. {missing[:5]}), {len(extra)} reference problems are not in the prompts (e.g. {extra[:5]})")
    rows = [targets[key] for key in keys]
    if compose_k:
        _check_composed_groups(table, keys, results, compose_k)
    columns = {
        "ref_run_id": pa.array([ref_run_id] * len(rows), pa.string()),
        "ref_problem_id": pa.array(keys, pa.int64()),
        "ref_optimal_k": pa.array([t.optimal_k for t in rows], pa.int64()),
        "ref_fallback": pa.array([t.fallback for t in rows], pa.bool_()),
        "ref_max_k": pa.array([t.max_k for t in rows], pa.int64()),
        "ref_p_correct": pa.array([json.dumps(list(t.p_correct)) for t in rows], pa.string()),
    }
    if "hint_level" in table.column_names:
        levels = [int(level) for level in table.column("hint_level").to_pylist()]
        for key, level, target in zip(keys, levels, rows):
            if level > target.max_k:
                raise ValueError(f"Source {key}: prompt hint level {level} exceeds reference max {target.max_k}")
        columns["ref_should_abstain"] = pa.array(
            [level < target.optimal_k for level, target in zip(levels, rows)], pa.bool_())
    for name, column in columns.items():
        table = table.append_column(name, column)

    per_problem = list(targets.values())
    local_model = Method.load(reference, task_name).rl_model_path(models_name, ref_run_id)
    provenance.update({
        "ref_model": results.get("model"),
        "ref_model_target": os.readlink(local_model) if local_model.is_symlink() else None,
        "ref_config": config,
        "ref_timestamp": results.get("timestamp"),
        "n_problems": len(per_problem),
        "optimal_k_counts": dict(sorted(Counter(t.optimal_k for t in per_problem).items())),
        "fallback_count": sum(t.fallback for t in per_problem),
        "created": datetime.now().isoformat(),
    })
    metadata = {**(table.schema.metadata or {}), METADATA_KEY: json.dumps(provenance).encode()}
    table = table.replace_schema_metadata(metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    pq.write_table(table, temporary)
    os.replace(temporary, output_path)

    counts = provenance["optimal_k_counts"]
    mean_k = sum(t.optimal_k for t in per_problem) / len(per_problem)
    print(f"Reference {ref_run_id}: {len(per_problem)} problems, optimal k counts {counts}, "
          f"mean {mean_k:.2f}, fallback {provenance['fallback_count']} (threshold {threshold})")
    print(f"Wrote {len(keys)} rows to {output_path}")
    return output_path


HINT_PARETO_FILE = "hint_pareto.json"
HINT_ACC_LABEL = "best_hint_acc"


def relink_best_hint_acc(run_root: Path, eps: float = DEFAULT_PARETO_EPS,
                         lam: float = DEFAULT_PARETO_LAMBDA) -> dict:
    """Point `<run>/best_hint_acc` at the Pareto member chosen with (eps, lam) and record the choice."""
    run_root = Path(run_root)
    info_path = run_root / HINT_PARETO_FILE
    if not info_path.exists():
        raise FileNotFoundError(f"No {HINT_PARETO_FILE} in {run_root}; train with --save-hint-pareto")
    info = json.loads(info_path.read_text())
    member, floor_met = select_hint_acc(info["front"], info.get("floor_acc"), eps, lam)
    target = run_root / member["path"]
    if not target.exists():
        raise FileNotFoundError(f"Selected Pareto checkpoint {target} is missing")
    link = run_root / HINT_ACC_LABEL
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"{link} is a directory, not the expected symlink")
    link.symlink_to(member["path"], target_is_directory=True)
    info["selected"] = {
        "step": member["step"], "path": member["path"], "eps": eps, "lam": lam,
        "score": hint_acc_score(member, eps, lam), "floor_met": floor_met,
    }
    temporary = info_path.with_name(f".{info_path.name}.tmp")
    temporary.write_text(json.dumps(info, indent=1))
    os.replace(temporary, info_path)
    print(f"Hint Pareto front ({len(info['front'])} checkpoints, floor acc {info.get('floor_acc')}):")
    for m in info["front"]:
        mark = "*" if m is member else " "
        print(f" {mark} step {m['step']:>5}: acc={m['acc']:.4f} distance={m['distance']:.4f} "
              f"mean_hints={m['mean_hints']:.3f} score={hint_acc_score(m, eps, lam):.4f}")
    if not floor_met:
        print("Warning: no Pareto checkpoint reaches the first validation's accuracy; ignoring the floor")
    print(f"{HINT_ACC_LABEL}/ -> {member['path']} (eps={eps}, lam={lam})")
    return member


def select_hint_acc_run(task_name: str, method_name: str, run_id: str, data_name: str | None = None,
                        models_name: str | None = None, eps: float = DEFAULT_PARETO_EPS,
                        lam: float = DEFAULT_PARETO_LAMBDA) -> dict:
    """Re-pick best_hint_acc for a finished RL run (`models/<models>/<method>_rl/<run>/`)."""
    data_name = resolve_data_name(task_name, data_name)
    models_name = resolve_models_name(data_name, models_name)
    return relink_best_hint_acc(Method.load(method_name, task_name).rl_run_dir(models_name, run_id), eps, lam)
