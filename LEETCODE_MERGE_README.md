# LeetCode integration handoff

## Goal and branch layout

Selectively integrate LeetCode support without losing the composed methods,
Methods E/F, SQL support, or existing generation and training interfaces.

- Integration branch: `feat/leetcode-integration`.
- Starting point: `feat/abc_methods` at `221d891`.
- Source branch: `feat/leetcode_task`, tracking `upstream/feat/leetcode_task`.
- Source snapshot inspected for this plan: `78dddd2`.
- Push this integration branch to **origin**, not upstream.

The integration starts from the composed branch, not from the LeetCode branch.
The source branch does not contain the recent composed implementation. Do not
replace shared files wholesale or assume a source commit is safe to cherry-pick:
many mix task support with unrelated generation/training refactors.

## Already integrated

- `pipeline/tasks/leetcode/`: task, code extraction/canonicalization, hint
  rendering, statement repair, test-generation helpers, and executable verifier.
- LeetCode baseline, baseline_o2, A, B, C, and AC configs/templates.
- Task registration and additive `create_primitives --sources` support.
- Default-compatible task hooks for batched correctness, RL side services, and
  choosing the reward manager. Only LeetCode selects the batch reward manager.
- LeetCode RL reward adapter, including Method B's hint penalties.
- A/C verification-data construction and chain adaptations. Original primitives
  supply coding prompt fields; existing rollout labeling remains intact.
- Explicit composed batch grading. This is essential: allowing
  `ComposedTask.__getattr__` to delegate this method to the base task would
  accidentally grade composed records as single problems.
- Existing external verifier sockets are respected; internally launched RL
  services restore CPU affinity and clean up their temporary directory.
- Focused integration/regression tests and `docs/leetcode_verifier.md`.
- Task-independent training/validation accuracy grouped by supplied prompt
  hint level and task variant (details in step 3 below).

The task-side runtime/testing helpers are present, but the dataset-building
scripts and `evaluate_runtime` command are not yet integrated.

## Invariants for every remaining step

- Keep `baseline_composed`, `method_ac_composed`, and `method_b_composed`,
  including grouping, stitched SFT data, answer tags, hint subsets, subpart
  requests, reward aggregation, and per-subpart metadata.
- Keep E/F configs, prefix-success heads/losses, head-only training, checkpoint
  handling, policy replay, diagnostics, and existing metric definitions.
- Preserve math/countdown/SQL behavior, extra RL gen/ver splits, sharded JSON
  and parquet handling, and math verification timeouts.
- Keep sync and async generation, `--async`, generation `--batch-size`,
  `--multi-turn`, and the existing resume/answer-budget interfaces unless a
  separate behavior change is explicitly approved.
- Do not overwrite prepared datasets, launch jobs, call external model services,
  or rebuild datasets as a side effect of importing their tooling.
- Keep unrelated untracked files out of commits. Never use blanket staging here.
- For any later upstream publication, exclude `launch_scripts/` and `misc_nbs/`
  using the repository's dual-remote push workflow.

## Remaining work, in recommended order

### 5. Small training fixes

Port the Hugging Face model-ID fix in `pipeline/commands/training.py`: only
resolve an actor model as a local path when that path exists. Test both a model
ID such as `Qwen/Qwen2.5-3B` and an actual relative checkpoint path.

Port explicit logger finalization from `verl/verl/utils/tracking.py` and the
end of `RayPPOTrainer.fit`. Preserve the integration branch's E/F logging,
charts, and checkpoint logic. Test final logging without starting a real run.

### 1. Dataset builders

Review and port:

- `scripts/build_leetcode_full.py`, `build_leetcode_o2.py`, and
  `build_leetcode_o3.py`, plus `build_leetcode_o3_fewshot.json`.
- `scripts/build_runtime_tests.py`, `fix_leetcode_o2_exponents.py`, and
  `fix_leetcode_o2_tests.py`.
- `pipeline/core/codex.py` where those scripts require it.

Check imports, dataset paths, cache formats, split/index stability, sharded I/O,
and optional dependencies. Some builders depend on external model calls and
cached responses. Importing the scripts does not establish that the datasets
are reproducible; validate on small local fixtures without paid calls.

### 2. Runtime evaluation

Port `evaluate_runtime` from `pipeline/commands/inference.py`, its export in
`pipeline/commands/__init__.py`, and CLI wiring in `pipeline/__main__.py`.
Reuse the already imported LeetCode runtime helpers. Test verdict filtering,
gold comparisons, and output paths with small code fixtures.

### 3. Additional metrics (integrated)

Training emits `accuracy/0_hints`, `accuracy/1_hint`, etc., plus task-variant
groups such as `accuracy/hard/1_hint` and `accuracy/composed_k2/2_hints`.
Validation uses the corresponding `val-accuracy/...` paths. Variant labels
are lowercased; they represent difficulty only when the task defines them so.

These are per-rollout correctness rates, aggregated across all validation
batches before dividing. Grouping requires complete `hint_level` and `variant`
metadata; missing metadata does not imply zero prompt hints. Empty groups are
omitted. Existing overall accuracy, requested-hint metrics, zero-hint
denominators, composed correctness, and E/F policy metrics remain unchanged.

The configured training loggers, including W&B, receive these scalar keys.
This does not change held-out `pipeline evaluate` reports or checkpoint
selection. Regression tests cover repeated/reordered rollouts, unequal
validation batches, missing metadata, and generic composed labels.

### 4. Resumable generation/evaluation

Adapt the source branch's chunked saving and resume logic rather than copying
its inference module. Preserve composed grouping, hint scheduling, retries,
sample selection, source indices, and subpart correctness/pass-rate metadata.
Test interrupted/resumed runs against uninterrupted runs, configuration
mismatches, and duplicate or missing records. Keep both generation backends.

### 6. Optional training features: separate integrations

First consider optional FSDP SFT (`train_sft --fsdp`), including best/last model
export behavior and distributed save semantics.

Treat answer forcing as a separate, higher-risk change. It spans generator
budgets, forced-answer scaffolds, SFT token masks, RL response tensor widths,
and rollout/reward metadata. Preserve composed subpart requests and E/F
response-token accounting. Do not import the source's CLI removals implicitly.
GPU/distributed validation is needed beyond the CPU integration tests.

### 7. Optional experiment tooling

Review `scripts/analysis/` and the source branch's Slurm/math/countdown/mamba2
scripts individually. Check hardcoded paths, model names, dependencies, and
cluster assumptions. Copying these is not equivalent to validating the jobs.

## Validation and known limitations

Use the project environment with the test dependencies installed and the
vendored verl importable. The integration and grouped-metrics follow-up passed
this focused suite:

```bash
PYTHONPATH="$PWD/verl" python -m pytest -q \
  tests/test_grouped_metrics.py tests/test_leetcode.py tests/test_composed.py \
  tests/test_method_e.py tests/test_method_a.py \
  -k 'not test_forced_generation_names_subpart and not test_forced_request_waits_for_scheduled_subpart and not test_launcher_uses_manually_selected_runner'
```

Result: **75 passed**, plus 92 passing subtests. The service test runs real,
confined Python submissions through one worker, checking function-call and
stdin/stdout problems, shared RL scoring, and Method B hint penalties.

The three exclusions are not fixes made by this integration:

- Two composed generation tests require an importable vLLM package, which was
  unavailable in the validation environment.
- `test_launcher_uses_manually_selected_runner` already failed before this work:
  its expected unquoted command disagrees with the launcher's quoted command.

Run the excluded cases in a suitable environment; do not silently fix unrelated
launcher behavior to make them pass. Full GPU training was not exercised.

Additional checks used:

```bash
python -m ruff check verl/recipe/leetcode
python -m ruff format --check verl/recipe/leetcode
python -m ruff check --select F pipeline/tasks/leetcode tests/test_leetcode.py
python -m compileall -q pipeline/tasks/leetcode
python -m pipeline list_tasks
python -m pipeline list_methods --task math
python -m pipeline list_methods --task leetcode
git diff --check
```

At the first integration commit (`57c9018`), the generator, existing method
configs/templates, composed reward, and all existing `verl/verl/` internals
remained identical to `221d891`. The grouped-metrics follow-up changes
`metric_utils.py` and `ray_trainer.py` for additive reporting only. Later steps
intentionally touching these components must get focused regression tests
rather than discarding that baseline's behavior.
