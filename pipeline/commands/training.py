"""
Training commands - SFT, RL, and checkpoint conversion.
"""

import os
import re
import sys
import shutil
from pathlib import Path

from pipeline.core.io import load_json
from pipeline.core.method import REPO_ROOT, Method, resolve_data_name, resolve_models_name
from pipeline.core.utils import ForceAnswer
from pipeline.core.utils import model_short_name as _get_model_short_name
from pipeline.tasks import get_task


def _model_project_tag(model_path: str) -> str:
    """Extract model family for wandb project names, stripping experiment suffixes.

    Examples:
        "Qwen/Qwen3-4B"           -> "qwen3-4b"
        ".../sft/qwen3-4b-up4x/model" -> "qwen3-4b"
        ".../sft/qwen2.5-1.5b/model"  -> "qwen2.5-1.5b"
        ".../rl/default/model"         -> "default"
    """
    name = _get_model_short_name(model_path)
    # Truncate after model size indicator (e.g., "qwen3-4b-up4x" -> "qwen3-4b")
    match = re.match(r'(.*?\d+\.?\d*b)', name, re.IGNORECASE)
    return match.group(1) if match else name


def train_sft(
    task_name: str,
    base_model: str,
    method_name: str | None = None,
    run_id: str | None = None,
    dataset_path: Path | None = None,
    eval_dataset_path: Path | None = None,
    output_path: Path | None = None,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 1e-5,
    warmup_ratio: float = 0.1,
    max_length: int = 4096,
    bf16: bool = True,
    report_to: str = "wandb",
    project_name: str | None = None,
    experiment_name: str | None = None,
    include_wrong_valid_format: bool = False,
    upsample_hint: int = 1,
    max_correct: int | None = None,
    completion_only_loss: bool = False,
    strip_think_tokens: bool = False,
    fsdp: str | None = None,
    data_name: str | None = None,
    models_name: str | None = None,
    evals_per_epoch: int = 1,
) -> Path:
    """
    Train an SFT model on generated dataset.

    Filters to correct examples, formats as prompt/completion pairs, and
    trains using TRL's SFTTrainer.

    When a validation set is available (see eval_dataset_path), checkpoints
    every 1/evals_per_epoch epoch and keeps two: best/ (lowest eval_loss) and last/ (final
    epoch), with model/ symlinked to best/ -- mirroring train_rl's
    best/last/model layout. Without a validation set there is no signal to
    pick a "best" epoch by, so only the final weights are saved, directly
    at model/ (no best/last split).

    Args:
        task_name: Name of task
        base_model: Base model to fine-tune
        method_name: Method name for auto-derived paths
        run_id: Run identifier for organizing outputs (default: "default")
        dataset_path: Path to generated dataset (default: data/{data_name}/sft_datasets/sft_train__{method}.json)
        eval_dataset_path: Path to held-out dataset for validation loss (default:
            data/{data_name}/sft_datasets/sft_val__{method}.json if it exists;
            validation is skipped if neither this nor a method-derived default is found)
        output_path: Where to save trained model (default: models/{models_name}/{method}_sft/{run_id}/model,
            a symlink to best/ when a validation set is used)
        data_name: Data directory name (default: task_name)
        models_name: Models directory name (default: data_name)
        epochs: Number of training epochs
        batch_size: Per-device batch size
        gradient_accumulation_steps: Gradient accumulation steps
        learning_rate: Learning rate
        warmup_ratio: Warmup ratio
        max_length: Maximum sequence length
        bf16: Use bfloat16 training
        report_to: Reporting integration ("none", "wandb", etc.)
        project_name: Wandb project name (default: {task}-sft)
        experiment_name: Custom experiment name (default: {method}-{run_id}-{YYYYMMDD})
        include_wrong_valid_format: Include wrong answers with valid format (task-specific, default: False)
        evals_per_epoch: Validation (and checkpoint) passes per epoch, when a validation set is used.
        fsdp: HF Trainer FSDP spec (e.g. "shard_grad_op auto_wrap"); launch with torchrun.
            The best epoch is still tracked and kept on disk, but not reloaded into memory
            at the end: the trainer's FSDP reload expects a native FSDP checkpoint, while
            FULL_STATE_DICT saves write HF safetensors.

    Returns:
        Path to trained model
    """
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig
    from transformers import AutoTokenizer

    data_name = resolve_data_name(task_name, data_name)
    models_name = resolve_models_name(data_name, models_name)

    # Load method config if specified
    method = None
    if method_name is not None:
        method = Method.load(method_name, task_name)

    # Default dataset path - look for the method's generated sft_train dataset
    if dataset_path is None:
        if method is None:
            raise ValueError(
                "Either --method or --dataset must be specified. "
                "Use --method to auto-derive paths, or --dataset for explicit paths."
            )
        # Never pick sft_val -- it is the held-out validation split, so
        # training on it would be training on the validation set.
        candidate = method.dataset_path(data_name, "sft_train")
        if candidate.exists():
            dataset_path = candidate
        else:
            raise FileNotFoundError(
                f"No SFT dataset for method '{method.name}' in "
                f"{method.datasets_dir(data_name)} (looked for "
                f"{method.artifact_stem('sft_train')}.json). "
                f"Run 'python -m pipeline generate --task {task_name} --method {method_name}' first."
            )

    # Default eval (validation-loss) dataset path: sft_val, if a generated
    # dataset exists for it. Optional -- unlike the train dataset, its absence
    # is not an error; we just skip validation.
    if eval_dataset_path is None and method is not None:
        candidate = method.dataset_path(data_name, "sft_val")
        if candidate.exists():
            eval_dataset_path = candidate

    # Default output path
    if output_path is None:
        if method is None:
            raise ValueError(
                "Either --method or --output must be specified. "
                "Use --method to auto-derive paths, or --output for explicit paths."
            )
        method.ensure_sft_run_dir(models_name, run_id)
        output_path = method.sft_model_path(models_name, run_id)

    # Generate project name if not provided: {task}-sft-{model_short_name}
    if project_name is None:
        project_name = f"{task_name}-sft-{_model_project_tag(base_model)}"

    # Generate experiment name if not provided
    # Format: {method}-{run_id}
    # e.g., "simple-default"
    if experiment_name is None:
        method_str = method_name if method_name else "default"
        run_id_str = run_id if run_id else "default"
        experiment_name = f"{method_str}-{run_id_str}"

    run_id_display = run_id or "default"
    print(f"=== SFT Training Configuration ===")
    print(f"Task: {task_name}")
    print(f"Method: {method_name or 'default'}")
    print(f"Run ID: {run_id_display}")
    print(f"Base Model: {base_model}")
    print(f"Dataset: {dataset_path}")
    print(f"Eval Dataset: {eval_dataset_path or '(none -- validation loss disabled)'}")
    print(f"Output: {output_path}")
    print(f"Project: {project_name}")
    print(f"Experiment: {experiment_name}")
    print(f"Report to: {report_to}")
    print(f"==================================")

    # Load and filter dataset
    print(f"Loading dataset from {dataset_path}")
    data = load_json(dataset_path)

    # Get task for potential custom filtering
    task = get_task(task_name)

    # Use task-specific filter if available, otherwise keep only correct
    if hasattr(task, 'filter_for_sft'):
        filtered_examples = task.filter_for_sft(
            data,
            include_wrong_valid_format=include_wrong_valid_format,
            **({"nested_request": True}
               if method is not None and method.nested_request else {}),
        )
        # Count categories for logging
        num_correct = sum(1 for ex in filtered_examples if ex.get("correct", False))
        num_abstained = sum(1 for ex in filtered_examples if ex.get("abstained", False))
        num_wrong_valid = len(filtered_examples) - num_correct - num_abstained
        print(f"Loaded {len(data)} examples, keeping {len(filtered_examples)} "
              f"({num_correct} correct, {num_abstained} abstained, {num_wrong_valid} wrong-valid-format)")
    else:
        # No custom filter: include_wrong_valid_format is task-specific, so a
        # task without one has no way to judge a wrong answer's format.
        filtered_examples = [ex for ex in data if ex.get("correct", False)]
        print(f"Loaded {len(data)} examples, {len(filtered_examples)} correct ({100*len(filtered_examples)/len(data):.1f}%)")

    if not filtered_examples:
        raise ValueError("No valid examples found in dataset!")

    # Downsample correct examples if requested
    if max_correct is not None:
        import random
        correct = [ex for ex in filtered_examples if ex.get("correct", False)]
        non_correct = [ex for ex in filtered_examples if not ex.get("correct", False)]
        if len(correct) > max_correct:
            rng = random.Random(42)
            correct = rng.sample(correct, max_correct)
            filtered_examples = correct + non_correct
            rng.shuffle(filtered_examples)
            print(f"Downsampled correct to {max_correct} → {len(filtered_examples)} total ({max_correct} correct, {len(non_correct)} non-correct)")

    # Upsample hint-containing examples
    if upsample_hint > 1:
        hint_examples = [ex for ex in filtered_examples if "<request>" in ex.get("generation", "")]
        if hint_examples:
            extra_copies = hint_examples * (upsample_hint - 1)
            filtered_examples = filtered_examples + extra_copies
            print(f"Upsampled {len(hint_examples)} hint examples {upsample_hint}x → "
                  f"{len(hint_examples) * upsample_hint} copies (total: {len(filtered_examples)})")
        else:
            print(f"--upsample-hint={upsample_hint} specified but no hint examples found")

    # Load tokenizer
    print(f"Loading tokenizer for {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    if strip_think_tokens:
        # Qwen3 ships <think>/</think> as added tokens, so each is ONE id
        # (151667/151668). Qwen2.5 has no such entries and encodes the same
        # strings as ordinary text (6 ids for the pair). They are not marked
        # `special`, so nothing is being silently dropped -- the problem is
        # purely representational: the two base models would see structurally
        # different inputs for identical data, and their SFT runs would not be
        # comparable. Removing the entries makes Qwen3 tokenize the reasoning
        # tags exactly the way Qwen2.5 does.
        #
        # The entries live in tokenizer.json AND tokenizer_config.json; dropping
        # them from only one lets the reload put them back.
        import json as _json
        import tempfile as _tempfile
        _d = _tempfile.mkdtemp(prefix="tok_nothink_")
        tokenizer.save_pretrained(_d)
        _removed = 0
        _tj = os.path.join(_d, "tokenizer.json")
        if os.path.exists(_tj):
            _j = _json.load(open(_tj))
            _before = len(_j.get("added_tokens", []))
            _j["added_tokens"] = [a for a in _j.get("added_tokens", [])
                                  if a.get("content") not in ("<think>", "</think>")]
            _removed = _before - len(_j["added_tokens"])
            _json.dump(_j, open(_tj, "w"))
        _cf = os.path.join(_d, "tokenizer_config.json")
        if os.path.exists(_cf):
            _c = _json.load(open(_cf))
            _c["added_tokens_decoder"] = {
                k: v for k, v in _c.get("added_tokens_decoder", {}).items()
                if v.get("content") not in ("<think>", "</think>")}
            _json.dump(_c, open(_cf, "w"))
        if _removed:
            tokenizer = AutoTokenizer.from_pretrained(_d)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
        print(f"  strip-think-tokens: removed {_removed} added-token entr"
              f"{'y' if _removed == 1 else 'ies'}; "
              f"'<think>' now encodes to "
              f"{len(tokenizer.encode('<think>', add_special_tokens=False))} token(s)")

    # Check if we need response masking
    mask_response_tokens = method.mask_response_tokens if method else False

    # Ensure pad token is set
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Forced-answer records (generate --force-answer) carry a scaffold the
    # model never wrote, and abstained records carry a failed attempt before
    # <abstain>. Masking either needs a per-token loss mask, so these runs
    # pre-tokenize and always hand TRL completion_only_loss=True; the prompt's
    # mask bits then carry the --completion-only-loss choice instead.
    mask_forced_scaffold = any(ex.get("forced_answer") for ex in filtered_examples)
    mask_abstained = any(ex.get("abstained") for ex in filtered_examples)
    pretokenize = mask_forced_scaffold or mask_abstained
    if pretokenize and mask_response_tokens:
        raise ValueError("forced_answer / abstained records with mask_response_tokens are not supported")

    def prompt_and_completion(ex: dict) -> tuple[str, str]:
        """Chat-templated prompt text, and the completion: the trailing
        assistant prefix in the prompt (if any) followed by the generation."""
        messages = ex["prompt"]
        if messages and messages[-1]["role"] == "assistant":
            conversation = messages[:-1]
            assistant_prefix = messages[-1]["content"]
        else:
            conversation = messages
            assistant_prefix = ""
        prompt = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt, assistant_prefix + ex["generation"]

    # Format data for SFT
    def format_examples(examples: list[dict]) -> list[dict]:
        formatted = []
        if pretokenize:
            from pipeline.core.utils import tokenize_with_abstain_mask, tokenize_with_forced_scaffold_mask

            prompt_bit = 0 if completion_only_loss else 1
            for ex in examples:
                prompt, completion = prompt_and_completion(ex)
                prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
                # Abstained first: only its <abstain> is trained, and one cut from a forced
                # attempt no longer holds the forced-answer scaffold.
                if ex.get("abstained"):
                    completion_tokens, mask = tokenize_with_abstain_mask(completion, tokenizer)
                elif ex.get("forced_answer"):
                    completion_tokens, mask = tokenize_with_forced_scaffold_mask(
                        completion, tokenizer
                    )
                else:
                    completion_tokens = tokenizer.encode(completion, add_special_tokens=False)
                    mask = [1] * len(completion_tokens)

                # TRL appends EOS only to untokenized completions; match that.
                formatted.append({
                    "input_ids": prompt_tokens + completion_tokens + [tokenizer.eos_token_id],
                    "completion_mask": [prompt_bit] * len(prompt_tokens) + mask + [1],
                })
        elif mask_response_tokens:
            # Pre-tokenize with response masking for clean boundaries
            from pipeline.core.utils import tokenize_with_response_mask

            for ex in examples:
                # Apply chat template to prompt messages (excluding assistant prefix)
                prompt, completion = prompt_and_completion(ex)

                # Tokenize prompt (all masked, completion_mask=0)
                prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

                # Tokenize completion with response masking
                completion_tokens, response_mask = tokenize_with_response_mask(
                    completion, tokenizer
                )

                # Combine: prompt (mask=0) + completion (mask from response_mask)
                input_ids = prompt_tokens + completion_tokens
                completion_mask = [0] * len(prompt_tokens) + response_mask

                formatted.append({
                    "input_ids": input_ids,
                    "completion_mask": completion_mask,
                })
        else:
            # Standard prompt/completion format (SFTTrainer handles tokenization)
            for ex in examples:
                prompt, completion = prompt_and_completion(ex)

                formatted.append({
                    "prompt": prompt,
                    "completion": completion,
                })
        return formatted

    print("Formatting for SFT...")
    if mask_forced_scaffold:
        n_forced = sum(1 for ex in filtered_examples if ex.get("forced_answer"))
        print(f"  Masking the forced-answer scaffold in {n_forced} examples")
    if mask_abstained:
        n_abstained = sum(1 for ex in filtered_examples if ex.get("abstained"))
        print(f"  Training only <abstain> in {n_abstained} abstained examples")
    if mask_response_tokens:
        print("  Using segmented tokenization for response masking")
        print("  Masking \\n<response>...</response>\\n spans")

    train_dataset = Dataset.from_list(format_examples(filtered_examples))
    print(f"Train: {len(train_dataset)}")

    # Load, filter (correctness only -- no downsample/upsample, this is a
    # fixed held-out set for measuring validation loss, not a training
    # signal to rebalance), and format the eval set, if one was found/given.
    eval_dataset = None
    if eval_dataset_path is not None:
        print(f"Loading eval dataset from {eval_dataset_path}")
        eval_data = load_json(eval_dataset_path)
        if hasattr(task, 'filter_for_sft'):
            filtered_eval_examples = task.filter_for_sft(
                eval_data,
                include_wrong_valid_format=include_wrong_valid_format,
                **({"nested_request": True}
                   if method is not None and method.nested_request else {}),
            )
        else:
            filtered_eval_examples = [ex for ex in eval_data if ex.get("correct", False)]
        if filtered_eval_examples:
            eval_dataset = Dataset.from_list(format_examples(filtered_eval_examples))
            print(f"Eval: {len(eval_dataset)}")
        else:
            print("  No valid examples found in eval dataset -- skipping validation.")

    # Data collator - standard collator handles completion_mask
    data_collator = None

    # run_root holds best/, last/, and the model/ symlink, mirroring
    # train_rl's checkpoint layout. Raw trainer checkpoints land directly in
    # run_root too (as checkpoint-N/) and are cleaned up once best/last are
    # extracted.
    run_root = output_path.parent
    has_eval = eval_dataset is not None

    # Training config. With a validation set, checkpoint evals_per_epoch times per epoch and
    # keep the best (lowest eval_loss) one alongside the last -- otherwise
    # there is no signal to pick a "best" epoch by, so only the final
    # weights are saved (previous behavior).
    if not has_eval:
        eval_strategy, eval_steps = "no", None
    elif evals_per_epoch == 1:
        eval_strategy, eval_steps = "epoch", None
    else:
        eval_strategy, eval_steps = "steps", 1 / (epochs * evals_per_epoch)
    training_args = SFTConfig(
        output_dir=str(run_root),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        max_length=max_length,
        # TRL infers this from the dataset columns: the pre-tokenized
        # mask_response_tokens path emits input_ids/completion_mask rather than
        # prompt/completion, so it lands on False and the completion_mask is
        # never applied. Passed explicitly so the choice is visible. Full
        # sequence is the default because every RL parent was trained that
        # way, and the masked ablation (qwen3-4b-up4x-tok) scored lower.
        completion_only_loss=True if pretokenize else completion_only_loss,
        logging_steps=10,
        # A float step count is a fraction of all training steps.
        save_strategy=eval_strategy,
        eval_strategy=eval_strategy,
        save_steps=eval_steps,
        eval_steps=eval_steps,
        save_total_limit=2 if has_eval else None,
        load_best_model_at_end=has_eval and not fsdp,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
        bf16=bf16,
        fsdp=fsdp or "",
        # The full FSDP optimizer state is 8 bytes/param gathered to rank 0
        # every epoch; SFT runs are never resumed, so keep weights only.
        save_only_model=bool(fsdp),
        report_to=report_to,
        run_name=experiment_name,
    )

    # Initialize wandb if enabled. Under torchrun (multi-GPU) only rank 0
    # logs; the trainer's own wandb callback follows the same rule.
    if report_to == "wandb" and int(os.environ.get("RANK", "0")) == 0:
        import wandb
        wandb.init(project=project_name, name=experiment_name, reinit=True)

    # Train
    print(f"Starting training: {base_model} -> {output_path}")
    trainer = SFTTrainer(
        model=base_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # Checkpoint writes are finished on every rank once train() returns. The
    # file moves below are rank 0's; the one trainer.save_model other ranks can
    # reach (no validation set) is collective under FSDP, so they call it too.
    is_main = trainer.is_world_process_zero()

    def _clear(path: Path) -> None:
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)

    if not has_eval:
        # No validation signal -- nothing to pick a "best" epoch by, so
        # just save the final weights as before.
        trainer.save_model(str(output_path))
        if is_main:
            tokenizer.save_pretrained(str(output_path))
            print(f"Saved model to {output_path}")
        return output_path
    if not is_main:
        return output_path

    # Every epoch's weights already live on disk under run_root/checkpoint-N
    # (the trainer's own rotation keeps at most save_total_limit of these,
    # with load_best_model_at_end exempting the best one -- so this is never
    # "all" epochs, just the 1-2 that matter). Move those directories straight
    # into best/last rather than re-saving or copying full weights a second
    # time, so disk usage never doubles.
    checkpoint_dirs = sorted(
        (d for d in run_root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")),
        key=lambda d: int(d.name.split("-")[-1]),
    )
    best_ckpt_path = (
        Path(trainer.state.best_model_checkpoint).resolve()
        if trainer.state.best_model_checkpoint else None
    )
    last_ckpt_dir = checkpoint_dirs[-1] if checkpoint_dirs else None
    best_ckpt_dir = next(
        (d for d in checkpoint_dirs if best_ckpt_path is not None and d.resolve() == best_ckpt_path),
        None,
    )

    if best_ckpt_dir is None and fsdp:
        # The in-memory weights are the last epoch (no reload under FSDP), so
        # re-saving them as best/ would mislabel them.
        raise RuntimeError(f"best checkpoint {best_ckpt_path} is not on disk under {run_root}")

    best_dest = run_root / "best"
    last_dest = run_root / "last"
    _clear(best_dest)
    _clear(last_dest)

    if best_ckpt_dir is not None:
        shutil.move(str(best_ckpt_dir), str(best_dest))
        tokenizer.save_pretrained(str(best_dest))  # cheap -- just ensures tokenizer files are present
        print(f"Saved best model (eval_loss) to {best_dest}")
    else:
        # Rotation pruned the recorded best checkpoint (or there's none to
        # find, e.g. a single epoch) -- load_best_model_at_end already
        # reloaded those weights into trainer.model, so fall back to saving
        # from memory.
        trainer.save_model(str(best_dest))
        tokenizer.save_pretrained(str(best_dest))
        print(f"Saved best model (eval_loss) to {best_dest} (re-saved; raw checkpoint unavailable)")

    if last_ckpt_dir is not None and last_ckpt_dir == best_ckpt_dir:
        # Same epoch -- symlink instead of duplicating the weights on disk.
        last_dest.symlink_to("best", target_is_directory=True)
        print(f"last/ is the same checkpoint as best/ ({last_ckpt_dir.name}); symlinked")
    elif last_ckpt_dir is not None:
        shutil.move(str(last_ckpt_dir), str(last_dest))
        tokenizer.save_pretrained(str(last_dest))
        print(f"Saved last model (final epoch) to {last_dest}")
    else:
        # Shouldn't happen with save_strategy="epoch", but fall back to the
        # best model rather than erroring.
        last_dest.symlink_to("best", target_is_directory=True)

    # Clean up any raw checkpoint dirs still on disk (there should be none
    # left beyond what was just moved into best/last, but be defensive).
    for d in checkpoint_dirs:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    # model/ -> best/, mirroring train_rl: the canonical path points at the
    # checkpoint the run should be judged on.
    _clear(output_path)
    output_path.symlink_to("best", target_is_directory=True)
    print(f"Saved model to {run_root} (best/, last/, model/ -> best/)")

    return output_path


def _wandb_run_id(run_dir: Path | None) -> str | None:
    """Return a stable wandb run id for this run directory, minting one if absent.

    verl calls wandb.init() once per process, so a run that gets preempted,
    resumed after an allocation expires, or relaunched by hand shows up in wandb
    as several disconnected runs. Pinning the id to the run directory makes every
    launch of the same run_id append to one curve. --overwrite clears the run
    directory and therefore the id, which is the intended behaviour: a discarded
    run should not keep writing to the old wandb run.
    """
    if run_dir is None:
        return None
    id_file = run_dir / "wandb_run_id"
    if id_file.exists():
        return id_file.read_text().strip() or None
    # wandb moved generate_id out of wandb.util (gone by 0.29; the lockfile pins
    # 0.24.1, where it still exists). Try the current location first, fall back
    # to the old one, and finally to a local id -- the value only has to be a
    # stable unique string, so an outage in either API must not kill training.
    run_id = None
    try:
        from wandb.sdk.lib.runid import generate_id as _gen
        run_id = _gen()
    except Exception:
        try:
            import wandb.util
            run_id = wandb.util.generate_id()
        except Exception:
            import secrets
            run_id = secrets.token_hex(4)
    id_file.write_text(run_id + "\n")
    return run_id


def _guard_existing_run(
    run_dir: Path | None,
    checkpoints_dir: Path | None,
    output_path: Path | None,
    rollouts_dir: Path | None,
    *,
    overwrite: bool,
    continue_run: bool,
) -> None:
    """Refuse to start a fresh run on top of an existing one.

    Two ways a rerun silently destroys work. A finished run has had its
    checkpoints cleaned up but still holds model/ and rollouts/, so verl finds
    nothing to resume, trains from scratch, and the final conversion overwrites
    the old model/. An interrupted run still has checkpoints, so resume_mode=auto
    picks it up mid-flight under whatever hyperparameters this invocation passed.
    Neither is ever what a fresh run wants, so both require saying so explicitly.
    """
    import re
    import shutil

    ckpts = []
    if checkpoints_dir is not None and checkpoints_dir.is_dir():
        ckpts = sorted(
            (d for d in checkpoints_dir.iterdir()
             if d.is_dir() and re.fullmatch(r"global_step_\d+", d.name)),
            key=lambda d: int(d.name.rsplit("_", 1)[1]),
        )

    model_dirs = [
        d for d in (
            output_path,
            (run_dir / "best") if run_dir is not None else None,
            (run_dir / "last") if run_dir is not None else None,
        )
        if d is not None
    ]

    found = []
    for path in model_dirs:
        if path.is_symlink() or (path.is_dir() and any(path.iterdir())):
            found.append(f"model        {path}")
    if ckpts:
        found.append(f"{len(ckpts)} checkpoint(s)  {checkpoints_dir} (latest {ckpts[-1].name})")
    if rollouts_dir is not None and rollouts_dir.is_dir() and any(rollouts_dir.iterdir()):
        found.append(f"rollouts     {rollouts_dir}")

    if continue_run:
        if not ckpts:
            raise FileNotFoundError(
                f"--continue-run passed but no checkpoints to resume in {checkpoints_dir}.\n"
                f"  A completed run has its checkpoints cleaned up; only --overwrite "
                f"or a new --run-id can proceed."
            )
        print(f"Continuing existing run from {ckpts[-1].name}")
        return

    if not found:
        return

    if overwrite:
        print(f"--overwrite: clearing existing run at {run_dir}")
        for path in [checkpoints_dir, rollouts_dir, *model_dirs]:
            if path is None:
                continue
            if path.is_symlink():
                path.unlink()
                print(f"  removed {path}")
            elif path.is_dir():
                shutil.rmtree(path)
                print(f"  removed {path}")
        return

    listing = "\n".join(f"    {item}" for item in found)
    raise FileExistsError(
        f"run directory already holds results: {run_dir}\n{listing}\n"
        f"  Training here would overwrite them. Pick a new --run-id, or pass\n"
        f"  --overwrite to discard them, or --continue-run to resume in place."
    )


# Response-tensor room for the tokens a forced answer adds besides the answer
# itself: the "\n</think>\n\n<answer>" scaffold and the closing </answer>.
FORCED_ANSWER_MARGIN = 32
# train_rl arguments a registered RL method sets itself (verl/recipe/methods/).
RL_METHOD_OWNED = ("train_batch_size", "val_batch_size", "learning_rate", "total_steps", "kl_coef",
                   "n_samples", "max_prompt_length", "max_response_length", "force_answer")


def train_rl(
    task_name: str,
    method_name: str | None = None,
    run_id: str | None = None,
    base_model: str | None = None,
    train_prompts_path: Path | None = None,
    val_prompts_path: Path | None = None,
    sft_model_path: Path | None = None,
    output_path: Path | None = None,
    reward_function_path: Path | None = None,
    train_batch_size: int = 64,
    val_batch_size: int = 64,
    learning_rate: float = 1e-6,
    total_steps: int = 400,
    kl_coef: float = 0.001,
    n_samples: int = 8,
    save_freq: int | None = None,
    test_freq: int | None = None,
    max_prompt_length: int = 2048,
    max_response_length: int | None = None,
    force_answer: ForceAnswer | None = None,
    max_model_len: int = 8192,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.5,
    project_name: str | None = None,
    experiment_name: str | None = None,
    wandb: bool = True,
    cleanup_checkpoints: bool = True,
    keep_state: bool = False,
    reward_kwargs_overrides: dict | None = None,
    extra_overrides: list[str] | None = None,
    shuffle_seed: int | None = None,
    overwrite: bool = False,
    continue_run: bool = False,
    save_best: bool = False,
    best_metric: str = "auto",
    max_ckpt_to_keep: int | None = None,
    data_name: str | None = None,
    models_name: str | None = None,
    rl_method_name: str | None = None,
) -> Path:
    """
    Train RL model using verl (GRPO algorithm).

    Args:
        task_name: Name of task
        method_name: Method name for auto-derived paths and reward config
        run_id: Run identifier for organizing outputs (default: "default")
        base_model: Base model for cold-start RL (mutually exclusive with sft_model_path)
        train_prompts_path: Path to RL train prompts parquet file
        val_prompts_path: Path to RL validation prompts parquet file
        sft_model_path: Path to SFT model to start from (mutually exclusive with base_model)
        output_path: Where to save RL model
        reward_function_path: Path to reward function (default: task's reward function)
        train_batch_size: Training batch size
        val_batch_size: Validation batch size
        learning_rate: Learning rate
        total_steps: Total training steps
        kl_coef: KL divergence coefficient
        n_samples: Number of samples per prompt
        save_freq: Checkpoint save frequency
        test_freq: Validation/logging frequency (default: same as save_freq)
        max_prompt_length: Maximum prompt length in tokens
        max_response_length: Width of the response tensor (default 2048). Without
            forcing it is also the decode budget. With forcing it defaults to
            think + answer + scaffold margin, and a larger value leaves room for
            injected hint text.
        force_answer: Separate think and answer budgets for rollouts, as in
            generate. A rollout out of think_tokens mid-thought gets </think>
            closed for it and answer_tokens to answer in.
        max_model_len: Maximum model context length (default: prompt + response length).
            Set higher than prompt + response for multi-turn hint mode.
        tensor_parallel_size: Tensor parallel size
        gpu_memory_utilization: GPU memory utilization for vLLM
        project_name: Wandb project name (default: {task}-rl)
        experiment_name: Custom experiment name (default: {method}-{run_id}-{YYYYMMDD})
        wandb: Enable wandb logging
        cleanup_checkpoints: Delete checkpoints after training (default: True)
        keep_state: Keep the last optimizer state checkpoint after training (default: False)
        data_name: Data directory name (default: task_name)
        models_name: Models directory name (default: data_name)
        rl_method_name: Registered RL method to run instead of the method config's rl_method

    Returns:
        Path to trained model
    """
    import subprocess
    import os

    from pipeline.tasks import get_task

    data_name = resolve_data_name(task_name, data_name)
    models_name = resolve_models_name(data_name, models_name)

    repo_root = REPO_ROOT

    # Load method config if specified
    method = None
    if method_name is not None:
        method = Method.load(method_name, task_name)
    rl_method = rl_method_name or (method.rl_method if method is not None else None)
    if rl_method:
        # A registered method's function holds these; a flag would silently lose to it.
        import inspect

        defaults = {k: p.default for k, p in inspect.signature(train_rl).parameters.items()}
        given = {k: v for k, v in locals().items() if k in RL_METHOD_OWNED and v != defaults[k]}
        if reward_kwargs_overrides:
            given["reward_kwargs_overrides"] = reward_kwargs_overrides
        if given:
            raise ValueError(f"method {method.name} runs RL method {rl_method!r}, whose function sets "
                             f"{sorted(given)}; change them in verl/recipe/methods/{rl_method}.py "
                             f"or with --override +method.params.<name>=<value>")

    # Validate mutual exclusion
    if base_model is not None and sft_model_path is not None:
        raise ValueError("Cannot specify both --base-model and --sft-model")

    # Frequencies. With --save-best the periodic save is off by default: the only
    # checkpoints worth keeping are the ones validation picked, and an explicit
    # --save-freq still wins. test_freq must not inherit a disabled save_freq or
    # validation would switch itself off along with it.
    if save_freq is None:
        save_freq = -1 if save_best else 25
    if test_freq is None:
        test_freq = save_freq if save_freq > 0 else 25
    if save_best and test_freq <= 0:
        raise ValueError("--save-best needs validation enabled; --test-freq must be > 0")

    # verl prunes checkpoints by recency. Best-saves only ever happen at
    # increasing steps and the final save is later still, so the two most recent
    # survivors are exactly the best and the last -- but only if room for two.
    if max_ckpt_to_keep is None:
        max_ckpt_to_keep = 2 if save_best else 1
    elif save_best and max_ckpt_to_keep < 2:
        print("Note: --save-best needs room for the best and the final checkpoint; using --max-ckpt-to-keep 2")
        max_ckpt_to_keep = 2

    # Default paths from method
    if method is not None:
        if train_prompts_path is None:
            train_prompts_path = method.formatted_path(data_name, "rl_train")
        if val_prompts_path is None:
            candidate = method.formatted_path(data_name, "rl_val")
            if candidate.exists():
                val_prompts_path = candidate

    # Determine the actor model (base_model or sft_model_path)
    if base_model is not None:
        actor_model = base_model
    elif sft_model_path is not None:
        actor_model = str(sft_model_path)
    elif method is not None and run_id:
        actor_model = str(method.sft_model_path(models_name, run_id))
    else:
        raise ValueError("Either --base-model or --sft-model is required (or use --method and --run-id)")

    # Derive run directory structure from method
    run_dir = None
    checkpoints_dir = None
    rollouts_dir = None
    if method is not None and output_path is None:
        method.ensure_rl_run_dir(models_name, run_id)
        run_dir = method.rl_run_dir(models_name, run_id)
        checkpoints_dir = method.rl_checkpoints_dir(models_name, run_id)
        rollouts_dir = method.rl_rollouts_dir(models_name, run_id)
        output_path = method.rl_model_path(models_name, run_id)
    elif output_path is not None:
        # Custom output path - derive subdirectories from it
        run_dir = output_path.parent if output_path.name == "model" else output_path
        checkpoints_dir = run_dir / "checkpoints"
        rollouts_dir = run_dir / "rollouts"
        output_path = run_dir / "model"

    _guard_existing_run(
        run_dir, checkpoints_dir, output_path, rollouts_dir,
        overwrite=overwrite, continue_run=continue_run,
    )

    # Validate required paths
    if train_prompts_path is None:
        raise ValueError("--train-prompts is required (or use --method)")
    # val_prompts_path is optional — training will skip validation if not provided
    if output_path is None or checkpoints_dir is None or rollouts_dir is None:
        raise ValueError("--output is required (or use --method)")

    # Convert all paths to absolute paths for Ray workers (they run in different working directories)
    train_prompts_path = Path(train_prompts_path).resolve()
    if val_prompts_path is not None:
        val_prompts_path = Path(val_prompts_path).resolve()
    checkpoints_dir = Path(checkpoints_dir).resolve()
    rollouts_dir = Path(rollouts_dir).resolve()
    output_path = Path(output_path).resolve()

    # A prompts file that does not exist used to be handed straight to verl,
    # which then failed much later with an opaque error. Only explicitly-passed
    # paths can be missing here: the auto-derived val path above is assigned
    # solely when it exists.
    for flag, prompts_path in (
        ("--train-prompts", train_prompts_path),
        ("--val-prompts", val_prompts_path),
    ):
        if prompts_path is None or prompts_path.exists():
            continue
        split = prompts_path.stem
        supported = get_task(task_name).supported_splits()
        if split not in supported:
            detail = (
                f"task '{task_name}' does not define the '{split}' split "
                f"(it has: {', '.join(supported)})"
            )
        else:
            detail = (
                f"run: python -m pipeline create_prompts --task {task_name} "
                f"--method {method.name if method else '<method>'} --split {split}"
            )
        raise FileNotFoundError(f"{flag} not found: {prompts_path}\n  {detail}")
    if not actor_model.startswith("/") and Path(actor_model).exists():
        # Relative local path; anything else is a HuggingFace ID like "Qwen/Qwen2.5-1.5B"
        actor_model = str(Path(actor_model).resolve())

    # Get reward function name and other config from method
    reward_function_name = "compute_score"
    reward_kwargs = {}
    template_content = None
    allow_hint = False
    interaction_name = None
    max_turns = 6
    max_hints = None
    if method is not None:
        reward_function_name = method.reward_function
        reward_kwargs = {**method.reward_kwargs}
        # reward_kwargs is the only channel into the reward function, so a
        # method flag the scorer needs has to travel on it. nested_request
        # selects the inline-request grammar; without it the scorer validates
        # against v1's and marks every rollout malformed.
        if method.nested_request:
            reward_kwargs["nested_request"] = True
        allow_hint = method.allow_hint
        interaction_name = f"{task_name}_{method.name}" if method.multi_turn else None
        max_turns = method.max_turns
        max_hints = method.max_hints
        template_content = method.load_template(task_name, "rl")
        # verl leaves a field the rows lack as literal text in the prompt.
        if "{runtime}" in template_content:
            import pyarrow.parquet as pq

            if "runtime" not in pq.ParquetFile(train_prompts_path).schema_arrow.field("primitive").type.names:
                raise ValueError(f"{train_prompts_path} has no `runtime` field; render it from a dataset with complexity labels")

    # Apply CLI overrides to reward kwargs
    if reward_kwargs_overrides:
        reward_kwargs.update(reward_kwargs_overrides)

    # Default reward function path
    if reward_function_path is None:
        recipe = get_task(task_name).name  # dataset variants share their task's recipe
        reward_function_path = repo_root / f"verl/recipe/{recipe}/reward_function.py"
        if not reward_function_path.exists():
            raise FileNotFoundError(
                f"Reward function not found at verl/recipe/{recipe}/. "
                f"Please provide --reward-function."
            )

    # Create output directories
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    rollouts_dir.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate project name if not provided: {task}-rl-{model_short_name}
    if project_name is None:
        project_name = f"{task_name}-rl-{_model_project_tag(actor_model)}"

    # Generate experiment name if not provided
    # Format: {method}-{run_id}
    if experiment_name is None:
        method_str = method_name if method_name else "default"
        run_id_str = run_id if run_id else "default"
        experiment_name = f"{method_str}-{run_id_str}"

    # Get task's system message and assistant prefix for runtime template application.
    # A method that abstains before thinking has no prefix: its first token is the decision.
    task = get_task(task_name)
    system_message = getattr(task, "system_message", None)
    assistant_prefix = getattr(task, "assistant_prefix", None)
    if method is not None and method.abstain == "before_think":
        assistant_prefix = ""

    # Logger config
    logger_config = "['wandb','console']" if wandb else "['console']"

    print(f"=== RL Training Configuration ===")
    print(f"Task: {task_name}")
    print(f"Method: {method_name or 'default'}")
    print(f"Run ID: {run_id or 'default'}")
    print(f"Actor Model: {actor_model}")
    print(f"Train Prompts: {train_prompts_path}")
    print(f"Val Prompts: {val_prompts_path or 'None (no validation)'}")
    if rl_method:
        print(f"RL Method: verl/recipe/methods/{rl_method}.py (sets batch sizes, lr, steps, lengths, reward)")
    else:
        print(f"Reward Function: {reward_function_path}:{reward_function_name}")
        print(f"Reward Kwargs: {reward_kwargs}")
    print(f"Multi-Turn: {allow_hint}")
    if interaction_name:
        print(f"Interaction: {interaction_name}")
    print(f"Max Turns: {max_turns}")
    print(f"Run Directory: {run_dir}")
    print(f"Checkpoints: {checkpoints_dir}")
    print(f"Rollouts: {rollouts_dir}")
    print(f"Output Model: {output_path}")
    print(f"Project: {project_name}")
    print(f"Experiment: {experiment_name}")
    if not rl_method:
        print(f"Batch Size: {train_batch_size}")
        print(f"Learning Rate: {learning_rate}")
        print(f"Total Steps: {total_steps}")
    print(f"Wandb: {wandb}")
    if template_content:
        print(f"Template: {method.template_variant}/rl.txt")
    print(f"=================================")

    # Build verl command
    # Answer forcing, as in generate/evaluate: think_tokens caps the reasoning,
    # and a rollout cut off mid-think gets answer_tokens more behind a scaffold.
    # The response tensor must hold all of it.
    if force_answer is None:
        response_tensor_length = max_response_length or 2048
    else:
        forced_length = force_answer.think_tokens + force_answer.answer_tokens + FORCED_ANSWER_MARGIN
        if max_response_length is not None and max_response_length < forced_length:
            raise ValueError(
                f"--max-response-length {max_response_length} cannot hold a forced "
                f"rollout: think {force_answer.think_tokens} + answer "
                f"{force_answer.answer_tokens} + margin {FORCED_ANSWER_MARGIN} = {forced_length}")
        response_tensor_length = max_response_length or forced_length
        print(f"Answer forcing: {force_answer.think_tokens}-token think budget + "
              f"{force_answer.answer_tokens}-token answer budget, "
              f"response tensor {response_tensor_length}")

    # The settings an RL method owns: a registered method's function supplies them.
    method_settings = [
        f"data.train_batch_size={train_batch_size}",
        f"data.val_batch_size={val_batch_size}",
        f"data.max_prompt_length={max_prompt_length}",
        f"data.max_response_length={response_tensor_length}",
        f"custom_reward_function.name={reward_function_name}",
        f"actor_rollout_ref.actor.optim.lr={learning_rate}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={train_batch_size}",
        f"actor_rollout_ref.rollout.n={n_samples}",
        f"algorithm.kl_ctrl.kl_coef={kl_coef}",
        f"trainer.total_training_steps={total_steps}",
    ]
    if force_answer is not None:
        method_settings.append(f"actor_rollout_ref.rollout.think_budget={force_answer.think_tokens}")
        method_settings.append(f"actor_rollout_ref.rollout.answer_budget={force_answer.answer_tokens}")
    method_settings += [f"+custom_reward_function.reward_kwargs.{k}={v}" for k, v in reward_kwargs.items()]

    cmd = [
        sys.executable, "-m", "recipe.methods.utils.main" if rl_method else "verl.trainer.main_ppo",
        f"hydra.run.dir={checkpoints_dir}",
        "algorithm.adv_estimator=grpo",
        f"data.train_files={train_prompts_path}",
        f"data.val_files={val_prompts_path or train_prompts_path}",
        f"custom_reward_function.path={reward_function_path}",
        f"actor_rollout_ref.model.path={actor_model}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size=8",
        f"actor_rollout_ref.rollout.max_model_len={max_model_len}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size=4",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tensor_parallel_size}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={gpu_memory_utilization}",
        "actor_rollout_ref.ref.log_prob_micro_batch_size=4",
        f"trainer.logger={logger_config}",
        "trainer.default_hdfs_dir=null",
        f"trainer.default_local_dir={checkpoints_dir}",
        f"trainer.n_gpus_per_node={tensor_parallel_size}",
        "trainer.nnodes=1",
        f"trainer.save_freq={save_freq}",
        f"trainer.test_freq={test_freq}",
        f"trainer.resume_mode={'auto' if continue_run else 'disable'}",
        f"trainer.max_actor_ckpt_to_keep={max_ckpt_to_keep}",
        f"trainer.project_name={project_name}",
        f"trainer.experiment_name={experiment_name}",
        f"trainer.rollout_data_dir={rollouts_dir}",
    ]
    cmd += [f"+method.name={rl_method}"] if rl_method else method_settings

    # Resume into this run's own wandb run rather than forking a new one. Read
    # by the vendored verl tracking.Tracking; harmless when wandb is off.
    wandb_run_id = _wandb_run_id(run_dir) if wandb else None
    if wandb_run_id:
        cmd.append(f"+trainer.wandb_run_id={wandb_run_id}")

    # Checkpoint selection (vendored verl extensions). save_last guarantees the
    # final step is on disk regardless of the periodic save cadence.
    cmd.append("+trainer.save_last=True")
    if save_best:
        cmd.append("+trainer.save_best=True")
        cmd.append(f"+trainer.best_ckpt_metric={best_metric}")

    # Shuffle seed for training data ordering
    if shuffle_seed is not None:
        cmd.append(f"+data.seed={shuffle_seed}")

    # Add runtime template config if method is specified
    if template_content is not None:
        # Pass the text verbatim. cmd is an argv list (no shell) and Hydra keeps
        # real newlines inside quoted values, so only double quotes need
        # escaping. Never encode newlines as "\\n": Hydra does not decode them,
        # and the model would see a literal backslash-n.
        # Use + prefix to add new config keys (they don't exist in base config)
        escaped_template = template_content.replace('"', '\\"')
        cmd.append(f'+data.runtime_template="{escaped_template}"')
        if system_message:
            escaped_system = system_message.replace('"', '\\"')
            cmd.append(f'+data.runtime_system_message="{escaped_system}"')
        if assistant_prefix is not None:
            escaped_prefix = assistant_prefix.replace('"', '\\"')
            cmd.append(f'+data.runtime_assistant_prefix="{escaped_prefix}"')
    if method is not None and method.abstain is not None:
        cmd.append(f"+actor_rollout_ref.rollout.abstain={method.abstain}")

    # vLLM rollout (verl's default backend and default sync mode; the SGLang
    # backend and the async rollout modes were never used by any recorded run).
    # Hint-loop settings: a registered method's function sets its own.
    if not rl_method:
        if allow_hint:
            cmd.append("allow_hint=True")
        if max_hints is not None:
            cmd.append(f"+actor_rollout_ref.rollout.max_hints={max_hints}")
        # Loop bound: the model gets extra turns after the hints run out.
        cmd.append(f"+actor_rollout_ref.rollout.max_turns={max_turns}")
        # Inline <request></request>: the rollout keeps the think block open across
        # hint exchanges instead of closing and reopening it around each one.
        if method is not None and method.nested_request:
            cmd.append("+actor_rollout_ref.rollout.nested_request=True")

    if task.rl_reward_manager is not None:
        cmd.append(f"reward_model.reward_manager={task.rl_reward_manager}")

    # Raw hydra overrides go last so they win over everything derived above.
    if extra_overrides:
        cmd.extend(extra_overrides)

    # Set environment variables
    env = os.environ.copy()
    env["HYDRA_FULL_ERROR"] = "1"
    env["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
    # This checkout's verl and recipes, not whichever one the editable install points at.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(repo_root / "verl"), env.get("PYTHONPATH")) if p)

    print(f"Running verl training...")
    print(f"Command: {' '.join(cmd[:5])}...")

    # Run training
    with task.rl_runtime(env):
        result = subprocess.run(cmd, env=env, cwd=str(repo_root))

    if result.returncode != 0:
        raise RuntimeError(f"RL training failed with return code {result.returncode}")

    print(f"RL training complete. Checkpoints saved to {checkpoints_dir}")

    # Convert checkpoints to HuggingFace format. last/ is whatever the run
    # ended on and is always written; best/ appears when --save-best recorded
    # a winning step.
    import re
    checkpoint_dirs = [
        d for d in checkpoints_dir.iterdir()
        if d.is_dir() and re.match(r"global_step_\d+", d.name)
    ]

    hf_model_path = output_path
    if checkpoint_dirs:
        def get_step(d):
            match = re.search(r"global_step_(\d+)", d.name)
            return int(match.group(1)) if match else 0

        import json
        import shutil

        best_step = None
        best_record = checkpoints_dir / "best_checkpoint.json"
        if best_record.exists():
            try:
                best_step = int(json.loads(best_record.read_text())["step"])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(f"Warning: could not read {best_record}: {exc}")

        last_ckpt = max(checkpoint_dirs, key=get_step)
        best_ckpt = None
        if best_step is not None:
            best_ckpt = next((d for d in checkpoint_dirs if get_step(d) == best_step), None)
            if best_ckpt is None:
                print(
                    f"Warning: best checkpoint global_step_{best_step} was recorded but is "
                    f"no longer on disk; writing last/ only"
                )
            else:
                print(f"Best checkpoint by validation: {best_ckpt.name}")

        run_root = output_path.parent
        converted: dict[str, Path] = {}

        def _clear(path):
            if path.is_symlink():
                path.unlink()
            elif path.exists():
                shutil.rmtree(path)

        def _convert(label, ckpt):
            actor_path = ckpt / "actor"
            if not actor_path.exists():
                print(f"Warning: actor directory not found in {ckpt}; skipping {label}/")
                return
            dest = run_root / label
            _clear(dest)
            print(f"\nConverting {label} checkpoint: {ckpt.name}")
            converted[label] = Path(convert_checkpoint(actor_path, output_path=dest))
            print(f"HuggingFace model saved to: {converted[label]}")

        if best_ckpt is not None:
            _convert("best", best_ckpt)

        if best_ckpt is not None and best_ckpt == last_ckpt and "best" in converted:
            # The final step also won; symlink instead of duplicating the
            # converted weights on disk.
            dest = run_root / "last"
            _clear(dest)
            dest.symlink_to("best", target_is_directory=True)
            converted["last"] = dest
            print(f"last/ is the same checkpoint as best/ ({last_ckpt.name}); symlinked")
        else:
            _convert("last", last_ckpt)

        # model/ is what method.rl_model_path resolves to, so point it at the
        # checkpoint the run should be judged on and leave the other beside it.
        primary = "best" if "best" in converted else ("last" if "last" in converted else None)
        if primary is not None:
            _clear(output_path)
            output_path.symlink_to(primary, target_is_directory=True)
            hf_model_path = output_path
            print(f"model/ -> {primary}/")

    # Cleanup checkpoints if requested (rollouts are preserved for analysis)
    if cleanup_checkpoints and not keep_state:
        import shutil
        print("Cleaning up checkpoints...")
        if checkpoints_dir.exists():
            shutil.rmtree(checkpoints_dir)
            print(f"  Removed: {checkpoints_dir}")
        print("Cleanup complete.")
    elif cleanup_checkpoints and keep_state:
        # Keep only the last checkpoint (with optimizer state), remove the rest
        import shutil
        import re as _re
        if checkpoints_dir.exists():
            ckpt_dirs = [
                d for d in checkpoints_dir.iterdir()
                if d.is_dir() and _re.match(r"global_step_\d+", d.name)
            ]
            if len(ckpt_dirs) > 1:
                def _get_step(d):
                    m = _re.search(r"global_step_(\d+)", d.name)
                    return int(m.group(1)) if m else 0
                ckpt_dirs.sort(key=_get_step)
                for d in ckpt_dirs[:-1]:
                    shutil.rmtree(d)
                    print(f"  Removed old checkpoint: {d.name}")
            if ckpt_dirs:
                print(f"  Kept last checkpoint: {ckpt_dirs[-1].name}")

    return hf_model_path




def convert_checkpoint(
    checkpoint_path: Path,
    output_path: Path | None = None,
    backend: str = "fsdp",
) -> Path:
    """
    Convert FSDP/Megatron checkpoint to HuggingFace format.

    Args:
        checkpoint_path: Path to checkpoint (e.g., .../global_step_100/actor)
        output_path: Where to save HF model (default: models/rl/<model>_step<N>)
        backend: Checkpoint backend ("fsdp" or "megatron")

    Returns:
        Path to converted HuggingFace model
    """
    import subprocess
    import re
    import json

    # Find the huggingface config directory
    hf_config_path = checkpoint_path / "huggingface"
    if not hf_config_path.exists():
        raise FileNotFoundError(
            f"HuggingFace config not found at {hf_config_path}. "
            f"Expected structure: {checkpoint_path}/huggingface/config.json"
        )

    # Default output path: models/rl/<model>_step<N>
    if output_path is None:
        # Extract step number from path (e.g., global_step_100)
        step_match = re.search(r"global_step_(\d+)", str(checkpoint_path))
        step_num = step_match.group(1) if step_match else "unknown"

        # Get model type from config
        config_file = hf_config_path / "config.json"
        with open(config_file) as f:
            config = json.load(f)
        model_type = config.get("model_type", "model")

        # Find models/rl directory by walking up from checkpoint
        # Structure: models/rl/<run_name>/global_step_X/actor
        rl_dir = checkpoint_path.parent.parent.parent
        if rl_dir.name != "rl":
            # Fallback: just use parent of checkpoint
            rl_dir = checkpoint_path.parent.parent

        output_path = rl_dir / f"{model_type}_rl_step{step_num}"

    # Get repo root for verl scripts
    repo_root = Path.cwd()
    merger_script = repo_root / "verl/scripts/legacy_model_merger.py"
    if not merger_script.exists():
        raise FileNotFoundError(f"Model merger script not found at {merger_script}")

    print(f"=== Converting Checkpoint ===")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Backend: {backend}")
    print(f"Output: {output_path}")
    print(f"=============================")

    # Build command
    cmd = [
        sys.executable, str(merger_script),
        "merge",
        "--backend", backend,
        "--local_dir", str(checkpoint_path),
        "--hf_model_path", str(hf_config_path),
        "--target_dir", str(output_path),
    ]

    # Run conversion
    result = subprocess.run(cmd, cwd=str(repo_root))

    if result.returncode != 0:
        raise RuntimeError(f"Checkpoint conversion failed with return code {result.returncode}")

    print(f"Conversion complete. HuggingFace model saved to {output_path}")
    return output_path
