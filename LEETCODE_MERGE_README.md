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
- LeetCode no_hint_reference (formerly baseline), baseline_o2, A, sys_2_continue (B), C, and hint_reference (AC) configs/templates.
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
- Model-ID/local-checkpoint disambiguation and explicit logger finalization,
  preserving E/F charts and metrics (details in step 5 below).
- Optional LeetCode dataset builders, repairs, and runtime-test construction
  (details in step 1 below), kept outside shared generation and training.
- Optional `evaluate_runtime` CLI/API for LeetCode reference-runtime comparisons
  (details in step 2 below).
- Chunked, validated generation/evaluation resume for both backends and all
  tasks, preserving composed/hint/retry behavior (details in step 4 below).

The task-side runtime/testing helpers, dataset scripts, and runtime-evaluation
command are present.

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

### 5. Small training fixes (integrated)

Actor model IDs such as `Qwen/Qwen3-4B` are left unchanged; relative local
checkpoint paths are resolved only when they exist. Date-prefixed run naming
and output paths are unchanged.

`Tracking.finish()` explicitly finalizes supported loggers on normal training
completion, validation-only exit, and dataloader exhaustion. Cleanup is
idempotent, with the destructor retained as a fallback. E/F charts, policy
headlines, diagnostics history, and checkpoint logic are preserved.

Tests capture the RL launch command without starting training, check real
W&B chart payloads for both E and F, and exercise the real trainer loop with
fake workers to verify that finalization follows the last log.

### 1. Dataset builders (integrated; optional)

Imported:

- `scripts/build_leetcode_full.py`, `build_leetcode_o2.py`, and
  `build_leetcode_o3.py`, plus `build_leetcode_o3_fewshot.json`.
- `scripts/build_runtime_tests.py`, `fix_leetcode_o2_exponents.py`, and
  `fix_leetcode_o2_tests.py`.
- `pipeline/core/codex.py` where those scripts require it.

These are standalone data-preparation tools, not a prerequisite when prepared
datasets already exist. Run them from the repository root with
`python -m scripts.<module> --help`. The local `scripts` package prevents
collisions with the vendored verl package of the same name.

- `build_leetcode_full`: `--src`/`--dst` are dataset roots. Copies existing
  partitions unchanged, appends new IDs only to primitives/eval, and excludes
  stale formatted eval prompts. `--cache` selects LLM test replies.
- `build_leetcode_o2` and `build_leetcode_o3`: `--src` is a problems directory;
  `--dst` is a new dataset root. Preserve IDs and split membership while
  making solutions standalone and adding complexity/hint annotations.
  o2 accepts `--cache`; o3 accepts `--complexity-cache`, `--ladder-cache`,
  and `--fewshot`.
- `build_runtime_tests`: `--src` is primitives JSON (including shards);
  `--out` selects runtime tests, with check/gold JSONL caches beside it.
  `--cache` selects the model-reply cache root.
- The two `fix_leetcode_o2_*` scripts modify the explicitly selected
  `--src` problems directory in place. Their historical repair tables use
  original pilot indices; do not apply them to arbitrarily reindexed corpora.
  Exponent repairs preflight every partition before writing; correctness
  repairs refuse empty gold tests and close workers on failure.

All model-backed builders default to cached replies only. Missing replies
require explicit `--allow-codex` (o2/o3/runtime) or `--allow-model-calls`
(full). Codex CLI installation/authentication is optional and needed only
when requesting new Codex replies. Cached replies are validated too.
Use separate caches/output paths for different corpora: replies use problem
indices, and runtime fingerprints do not include primitive contents.
The full builder may fetch its upstream problem corpus even with cached replies.

Offline fixtures cover sharded input, ID/split stability, standalone gold,
o3 hint rendering, overwrite refusal, safe imports/help, repair preflight and
worker cleanup, and custom runtime caches. No real datasets were rebuilt
and no external model calls were made. Full-corpus reproducibility and runtime
benchmark quality still depend on source data, cached replies, and hardware.

### 2. Runtime evaluation (integrated; optional)

`pipeline evaluate_runtime` and `commands.evaluate_runtime` reuse the existing
LeetCode runtime helper without changing ordinary `evaluate` or training.
See `docs/leetcode_verifier.md` for invocation and benchmark prerequisites.

Single- and multi-sample evaluation files are supported. Only correct samples
with extractable answer code are benchmarked. Primitive lookup uses
`source_index` when present; reports retain `prompt_index`, sample position,
and supplied hint-level metadata so repeated fixed-hint prompts stay distinct.
Timing calls use `entry`, not correctness-only `test_entry` wrappers.
Composed and stdin/stdout problems are explicitly unsupported by this command.

The existing confined timing driver requires **CPython 3.12** on Linux; the
command refuses other interpreters before starting workers, rather than
misreporting infrastructure failures as slow submissions. Reference timings
must come from the same benchmark hardware. Results default to a separate
`<eval_stem>_runtime.json`, with an optional output override.

Tests cover filtering, reference comparisons, sharded primitives, hint/sample
identity, output paths, CLI dispatch, and unsupported inputs. A real confined
gold-vs-gold comparison passed with one worker in an isolated CPython 3.12
environment. Only temporary fixtures were benchmarked; no real evaluations,
datasets, model services, or training jobs were run.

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

### 4. Resumable generation/evaluation (integrated)

Both `generate` and `evaluate` now accept `--checkpoint-every N` (default 100).
Rerun the same command with the same output to reuse completed decoding:

```bash
python -m pipeline generate --task countdown --model MODEL \
  --method no_hint_reference --split sft_train --async --checkpoint-every 100
python -m pipeline evaluate --task countdown --model rl \
  --method no_hint_reference --run-id RUN_ID --async --checkpoint-every 100
```

Checkpoints live beside the output in `.<output_filename>.partial/`, ignored
by Git. Manifest and raw-generation chunks are written via atomic replacement,
then checked for request identity, integrity, row count, and sample count on
resume. Missing chunks are regenerated; corrupt ones fail rather than being
silently skipped. Duplicate prompt IDs and duplicate/unknown legacy output IDs
are rejected. JSON shards and rendered parquet prompts remain supported.

The shared checkpoint layer wraps existing backend calls, not grading or
selection. Async calls save every N expanded request rows (multi-sample
multi-turn prompts are expanded before chunking). Sync generation retains
its existing batches; sync evaluation chunks align to whole batches. Grading
and report construction can replay from raw caches after an interruption,
without loading a model or decoding completed chunks again. At most the
in-flight, not-yet-saved chunk must be decoded again.

Generation keeps an immutable initial-output snapshot so a restart reconstructs
the original pending set, forced-hint assignments, and retry seeds, rather than
reranking or resampling only the unfinished suffix. Explicit incorrect/truncated
retry modes and oversampling rounds have separate checkpoint stages. Filtered
`random_correct` samples remain cached even when omitted from the final dataset.
Async request offsets preserve per-request seeds and forcing RNG positions;
mixed forced/unforced chunks retain the original text-based hint path. Answer
budgets, hint subsets, subpart force order, source metadata, sample selection,
pass rates, and the final output schemas are preserved.

Configuration/prompt/probe changes are rejected before model construction.
Use a new `--output` or explicitly remove that output's checkpoint directory
to start a genuinely new configuration. Legacy existing generation outputs
can seed the initial completed set, but their original settings cannot be
retroactively verified. `--checkpoint-every 0` opts out and retains legacy
generation resumption; evaluation then regenerates normally. A checkpoint
directory belongs to one job at a time; concurrent writers are not supported.
Cached generations remain on disk after completion for reuse/regrading.

CPU tests compare interrupted/resumed runs with uninterrupted runs across
both backends, single/multi-turn and multi-sample modes, all four task routes,
composed forcing and subpart metrics, ranked schedules, retries/oversampling,
and filtered samples. They also cover missing/corrupt checkpoints, atomic-write
failure, changed settings/input, and actual async-generator seed/forcing
behavior with a fake engine. Real GPU/vLLM generation was not exercised.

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

### 8. Self-abstention methods and the RL method registry (integrated, from `dev/leetcode_task_dev`)

This step ports ayf7's self-abstention work and makes the RL method registry
(`verl/recipe/methods/`, entry point `recipe.methods.utils.main`) the RL path for every
in-scope method. A method config selects it with `rl_method: NAME`, and
`train_rl --rl-method NAME` overrides that. Configs without `rl_method` (method_e/f,
hint, hint_encourage) still run `RayPPOTrainer.fit()` through `verl.trainer.main_ppo`.

How a registry run's parameters are chosen, lowest to highest precedence:

1. The method function's defaults. These are train_rl's generic defaults (400 steps,
   batch 64/64, n 8, 2048/2048).
2. The method config's RL settings (`reward_function`, `multi_turn`→`allow_hint`,
   `max_turns`, `max_hints`, `nested_request`), and any of its `reward_kwargs` that the
   method function declares.
3. The config's `rl_params`. hint_reference and sys_2_continue have none on any task;
   sys_2_continue's response is (`think_budget` 2048 + `hint_budget` 2048) × K, with
   `max_model_len` raised to prompt + response when needed. Answer forcing (`answer_budget`/`forced_penalty`) is off
   in every method config and method default, so a truncated rollout scores 0 on
   every task.
4. method_b_composed sets `max_hints=K` (and `max_turns`) from K.
5. Explicit train_rl flags (`--learning-rate`→`lr`, `--kl-coef`→`kl_loss_coef`, batch
   sizes, steps, n, lengths). A flag the method doesn't take is an error.

For math/countdown/sql, the effective verl config of no_hint_reference/hint_reference/sys_2_continue/method_c
and their composed variants was checked against the old PPO-path command. The only
differences are extra reward kwargs that those scorers ignore.

Abstention is task-agnostic:

- `verl/recipe/shared/abstain_reward.py` wraps any task's scorer. It scores
  `<abstain>` at the allowed position (`abstain_score`, default 0.5) and a
  misplaced one as 0.
- LeetCode keeps its batch `compute_score_abstain`.

Method × task support (`RL` = `train_rl`, `C` = `*_composed` variant):

| Method | math | countdown | sql | leetcode | RL path |
|---|---|---|---|---|---|
| no_hint_reference / hint_reference / sys_2_continue | RL, C | RL, C | RL | RL | registry |
| method_c (verifier RL) | RL | RL | — | RL | registry |
| method_a_self / method_b_abs / method_c_self / system_2_rollback (formerly abstain_grpo) | RL, C | RL, C | RL | RL | registry |
| method_e / method_f | RL, C | RL, C | RL | RL (configs added here) | PPO trainer |
| method_a (predictor) / method_c_composed | C | C | — | — | SFT / verification data |
| hint / hint_encourage | RL | RL | hint only | — | PPO trainer (no composed variant) |

Deferred: composed self-abstention, method_a and method_c with the registry. A composed
abstain should be per subpart (`<abstain>i</abstain>`, like method_b_composed's
`<request>i</request>`), which needs prompt, rollout and reward changes. The composed
self configs above use one whole-response `<abstain>` until then.

- Composed self methods chain rewards: abstain → `composed_reward` → the task scorer.
- They also set `rollout.composed_k`, and the hint loop's decide-after-think
  and forced answers handle `<answer_K>`.
- `create_prompts` writes whole hint chains (consecutive rows per problem).
  `train_rl` derives `data.group_size` from them, and `GroupedRandomSampler`
  keeps each group together.

Usage:

```bash
python -m pipeline create_prompts --task countdown --method method_c_self_composed --split rl_train --compose-k 2
python -m pipeline train_rl --task countdown --method method_c_self_composed --compose-k 2 ...
python -m pipeline train_rl --task math --method method_c_self --rl-method method_c_self ...  # override registry name
python -m pipeline evaluate ... --no-abstain             # bans <abstain>, writes *_noabstain
python -m pipeline generate ... --sample-strategy all --num-samples 8   # keep every sample
python -m pipeline create_prompts ... --all-hint-levels  # every level per problem (__all_levels)
python scripts/build_abstain_sft.py ...                  # abstain SFT data; train_sft masks all but <abstain>
python scripts/analysis/abstain_eval.py --task math ...
```

Not supported, or intentionally not ported:

- `code_output` has no hint_reference/RL templates.
- LeetCode has no composed variants.
- `hint`/`hint_encourage` have no composed configs.
- Dev's generator change that stops every sample at `</think>` when
  `answer_budget>0` was not ported. It changes generation for every task and
  only fixes the teacher model's formatting.
- With step 8, the suite plus `tests/test_abstention.py` gives 135 passed; `test_hint_loop.py` 53 passed.
- Registry runs and the vLLM rollout paths were tested with fake engines
  (`tests/test_abstention.py`, `verl/tests/workers/rollout/test_hint_loop.py`),
  not on GPUs.

## Validation and known limitations

Use the project environment with the test dependencies installed and the
vendored verl importable. The integration, grouped metrics, small training
fixes, optional dataset tooling, runtime evaluation, and resumability passed
this focused suite:

```bash
PYTHONPATH="$PWD/verl" python -m pytest -q \
  tests/test_generation_resume.py \
  tests/test_leetcode_runtime.py tests/test_leetcode_builders.py \
  tests/test_training_reliability.py tests/test_grouped_metrics.py \
  tests/test_leetcode.py tests/test_composed.py \
  tests/test_method_e.py tests/test_method_a.py \
  -k 'not test_forced_generation_names_subpart and not test_forced_request_waits_for_scheduled_subpart and not test_launcher_uses_manually_selected_runner'
```

Result under the primary Python 3.14 environment (before step 8): **106 passed**, plus 127 passing
subtests, with one Python-3.12-only test skipped. All seven runtime-evaluation
tests, including that real confined benchmark, also passed separately under
CPython 3.12 using:

```bash
python3.12 -m unittest discover -s tests -p test_leetcode_runtime.py -v
```

The service test runs real,
confined Python submissions through one worker, checking function-call and
stdin/stdout problems, shared RL scoring, and Method B hint penalties.

The three exclusions are not fixes made by this integration:

- Two composed generation tests require an importable vLLM package, which was
  unavailable in the validation environment.
- `test_launcher_uses_manually_selected_runner` already failed before this work:
  its expected unquoted command disagrees with the launcher's quoted command.

Run the excluded cases in a suitable environment; do not silently fix unrelated
launcher behavior to make them pass. Full GPU training was not exercised.
The separate legacy `tests/test_prefix_success.py` module could not be
collected without FlashAttention; the CPU training-reliability tests exercise
real W&B chart objects with mocked logging backends.

Additional checks used:

```bash
python -m ruff check verl/recipe/leetcode
python -m ruff format --check verl/recipe/leetcode
python -m ruff check --select F pipeline/tasks/leetcode tests/test_leetcode.py
python -m ruff check tests/test_leetcode_runtime.py
python -m ruff format --check tests/test_leetcode_runtime.py
python -m ruff check pipeline/core/generation_checkpoint.py tests/test_generation_resume.py
python -m ruff format --check pipeline/core/generation_checkpoint.py tests/test_generation_resume.py
python -m ruff check pipeline/core/codex.py scripts/__init__.py \
  scripts/build_leetcode_{full,o2,o3}.py scripts/build_runtime_tests.py \
  scripts/fix_leetcode_o2_{exponents,tests}.py tests/test_leetcode_builders.py
python -m ruff format --check pipeline/core/codex.py scripts/__init__.py \
  scripts/build_leetcode_{full,o2,o3}.py scripts/build_runtime_tests.py \
  scripts/fix_leetcode_o2_{exponents,tests}.py tests/test_leetcode_builders.py
python -m compileall -q pipeline/tasks/leetcode
python -m pipeline list_tasks
python -m pipeline list_methods --task math
python -m pipeline list_methods --task leetcode
git diff --check
```

At the first integration commit (`57c9018`), the generator, existing method
configs/templates, composed reward, and all existing `verl/verl/` internals
remained identical to `221d891`. The grouped-metrics follow-up changes
`metric_utils.py` and `ray_trainer.py` for additive reporting only. The small
training fixes also update `pipeline/commands/training.py`, `tracking.py`,
and the trainer's normal-exit cleanup without changing training algorithms.
The dataset-tooling step adds optional scripts and their helper only; it does
not change generation/training interfaces or task behavior for other datasets.
Runtime evaluation adds its own functions, export, and CLI wiring; the existing
generation/evaluation implementations and runtime timing algorithm were unchanged
at that step. Resumability adds shared raw-generation checkpoints, additive CLI
options, generation's initial-state/retry-stage handling, and narrowly scoped
request-position/forcing-context fields in the generator. Training algorithms
and charts are unchanged. Shared-file lint diagnostics were checked against HEAD;
no new diagnostics were introduced.
Later steps intentionally touching these components must get focused
regression tests rather than discarding that baseline's behavior.
