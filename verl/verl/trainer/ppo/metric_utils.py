# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Metrics related to the PPO trainer.
"""

from collections import defaultdict
from functools import partial
from typing import Any, Callable, Dict, List

import numpy as np
import torch

from verl import DataProto
from verl.utils.import_utils import deprecated


@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: Dict[str, List[Any]]) -> Dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def _compute_response_info(batch: DataProto) -> Dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.

    This is an internal helper function that extracts masks and lengths for prompts and responses.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.

    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def accuracy_by_hint_level(correct, hint_level, variant, prefix: str) -> Dict[str, float]:
    """Per-rollout accuracy by supplied hint level and task-defined variant."""
    correct_arr = np.asarray(correct, dtype=bool)
    levels = np.asarray(hint_level)
    variants = np.asarray([str(value).lower() for value in variant])
    if correct_arr.ndim != 1 or levels.shape != correct_arr.shape or variants.shape != correct_arr.shape:
        raise ValueError("correct, hint_level and variant must be matching one-dimensional arrays")
    if any(
        isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)) or level < 0
        for level in levels
    ):
        raise ValueError("Prompt hint_level values must be non-negative integers")

    metrics = {}
    groups = [(prefix, np.ones(len(correct_arr), dtype=bool))]
    groups.extend((f"{prefix}/{name}", variants == name) for name in sorted(set(variants)))
    for name, group in groups:
        if not group.any():
            continue
        metrics[f"{name}/overall"] = float(correct_arr[group].mean())
        for level in sorted(set(levels[group])):
            mask = group & (levels == level)
            label = "1_hint" if level == 1 else f"{level}_hints"
            metrics[f"{name}/{label}"] = float(correct_arr[mask].mean())
    return metrics


def compute_hint_metrics(num_hints, correct=None) -> Dict[str, Any]:
    """Summarize hint usage and precision, omitting precision for empty buckets."""
    hints = np.asarray(num_hints, dtype=np.int64)
    if hints.ndim != 1:
        raise ValueError("num_hints must be one-dimensional")
    correct_arr = None if correct is None else np.asarray(correct, dtype=bool)
    if correct_arr is not None and correct_arr.shape != hints.shape:
        raise ValueError("correct and num_hints must have matching shapes")
    if len(hints) == 0:
        return {}

    metrics = {
        "rollout/num_hints/mean": float(hints.mean()),
        "rollout/num_hints/max": int(hints.max()),
        "rollout/num_hints/min": int(hints.min()),
    }
    buckets = [(str(i), hints == i) for i in range(6)]
    buckets.append(("6plus", hints >= 6))
    for label, mask in buckets:
        count = int(mask.sum())
        metrics[f"rollout/num_hints/count_{label}"] = count
        metrics[f"rollout/num_hints/pct_{label}"] = count / len(hints)
        if correct_arr is not None and count > 0:
            metrics[f"precision/hints_{label}"] = float(correct_arr[mask].mean())
    return metrics


def hint_metrics_reward_info(batch: DataProto, reward_extra_info: dict, source: str = "rollout") -> dict:
    """Select reporting hint counts without changing the already-computed rewards."""
    if source == "rollout":
        return reward_extra_info
    if source != "prompt":
        raise ValueError(f"Unknown hint_metrics_source: {source}")
    levels = batch.non_tensor_batch.get("hint_level")
    if levels is None or np.asarray(levels).shape != (len(batch),):
        raise ValueError("Prompt hint metrics require one hint_level per rollout")
    if any(
        isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)) or level < 0
        for level in levels
    ):
        raise ValueError("Prompt hint_level values must be non-negative integers")
    return {**reward_extra_info, "num_hints": np.asarray(levels, dtype=np.int64).tolist()}


def compute_validation_hint_metrics(
    reward_extra_infos: Dict[str, list], fixed_hint_levels: bool = False
) -> Dict[str, Any]:
    """Aggregate validation hint metrics across the entire validation dataset."""
    hints = reward_extra_infos.get("num_hints")
    if hints is None:
        return {}
    correct = reward_extra_infos.get("correct")
    metrics = {f"val/{key}": value for key, value in compute_hint_metrics(hints, correct).items()}
    if correct is not None and len(hints) > 0:
        zero_hint = np.asarray(hints) == 0
        correct_arr = np.asarray(correct, dtype=bool)
        if fixed_hint_levels:
            if zero_hint.any():
                metrics["val/accuracy/hint_0"] = float(correct_arr[zero_hint].mean())
        else:
            # Interactive methods report zero-hint success as a fraction of all rollouts.
            metrics["val/accuracy/hint_0"] = float((correct_arr & zero_hint).mean())
    return metrics


HINT_TARGET_PREFIX = "val/hint_target"


def _hint_histogram(values, size: int) -> np.ndarray:
    return np.bincount(np.asarray(values, dtype=np.int64), minlength=size)[:size] / len(values)


def hint_target_metrics(problem_ids, target_k, correct, num_hints=None, hint_level=None, abstained=None,
                        hinted_subparts=None, requested_subpart=None):
    """Compare validation hint use with per-problem reference targets (`ref_optimal_k`).

    Fixed-hint-level prompts (hint_level given) are chained per problem and sample as at test time:
    the j-th sample of a problem starts at level 0 and moves to the next level only on a valid
    abstention; its hint count is the level it stops at (abstaining at the last level counts as
    incorrect). Interactive prompts use each rollout's num_hints directly.
    Subpart-request prompts (hinted_subparts and requested_subpart given, sys_1_joint_composed) are
    chained the same way over solved sets: from no subpart solved, a valid abstention moves to the
    prompt that also solves the requested subpart; the hint count is the number solved.

    Returns (metrics, summary) where summary holds acc, distance (Wasserstein-1 between the model's
    hint-count histogram over all samples and the target histogram over problems, in hints) and
    mean_hints.
    """
    problem_ids = np.asarray(problem_ids, dtype=np.int64)
    target_k = np.asarray(target_k, dtype=np.int64)
    correct = np.asarray(correct, dtype=bool)
    if not (problem_ids.shape == target_k.shape == correct.shape) or problem_ids.ndim != 1 or len(problem_ids) == 0:
        raise ValueError("hint target records must be non-empty one-dimensional arrays of equal length")
    targets = {}
    for problem, k in zip(problem_ids.tolist(), target_k.tolist()):
        if targets.setdefault(problem, k) != k:
            raise ValueError(f"Problem {problem} has conflicting ref_optimal_k values")

    final_hints, final_correct, final_problem = [], [], []
    if hinted_subparts is not None:
        if abstained is None or requested_subpart is None:
            raise ValueError("abstained and requested_subpart are required to chain solved subparts")
        _chain_subsets(problem_ids, correct, hinted_subparts, abstained, requested_subpart,
                       final_hints, final_correct, final_problem)
    elif hint_level is None:
        if num_hints is None:
            raise ValueError("num_hints is required without hint_level")
        final_hints = np.asarray(num_hints, dtype=np.int64).tolist()
        if len(final_hints) != len(problem_ids):
            raise ValueError("num_hints must match the number of records")
        final_correct = correct.tolist()
        final_problem = problem_ids.tolist()
    else:
        if abstained is None:
            raise ValueError("abstained is required to chain fixed hint levels")
        levels = np.asarray(hint_level, dtype=np.int64)
        abstained = np.asarray(abstained, dtype=float) > 0.5
        if not (levels.shape == abstained.shape == problem_ids.shape):
            raise ValueError("hint_level and abstained must match the number of records")
        cells = defaultdict(list)
        for problem, level, ok, abstain in zip(problem_ids.tolist(), levels.tolist(), correct.tolist(),
                                               abstained.tolist()):
            cells[(problem, level)].append((ok, abstain))
        problem_levels = defaultdict(set)
        for problem, level in cells:
            problem_levels[problem].add(level)
        for problem in sorted(problem_levels):
            present = sorted(problem_levels[problem])
            if present != list(range(len(present))):
                raise ValueError(f"Problem {problem} hint levels {present} are not contiguous from 0")
            n_samples = {len(cells[(problem, level)]) for level in present}
            if len(n_samples) != 1:
                raise ValueError(f"Problem {problem} has unequal samples per hint level: {sorted(n_samples)}")
            for sample in range(n_samples.pop()):
                for level in present:
                    ok, abstain = cells[(problem, level)][sample]
                    if not abstain or level == present[-1]:
                        final_hints.append(level)
                        final_correct.append(bool(ok) and not abstain)
                        final_problem.append(problem)
                        break

    hints = np.asarray(final_hints, dtype=np.int64)
    if hints.min() < 0:
        raise ValueError("Hint counts must be non-negative")
    hit = np.asarray(final_correct, dtype=bool)
    sample_target = np.asarray([targets[p] for p in final_problem], dtype=np.int64)
    target_values = np.asarray(list(targets.values()), dtype=np.int64)
    size = int(max(hints.max(), target_values.max())) + 1
    model_hist, target_hist = _hint_histogram(hints, size), _hint_histogram(target_values, size)
    distance = float(np.abs(np.cumsum(model_hist) - np.cumsum(target_hist)).sum())
    summary = {"acc": float(hit.mean()), "distance": distance, "mean_hints": float(hints.mean())}
    prefix = HINT_TARGET_PREFIX
    metrics = {
        f"{prefix}/acc": summary["acc"],
        f"{prefix}/distance": distance,
        f"{prefix}/mean_hints": summary["mean_hints"],
        f"{prefix}/target_mean_hints": float(target_values.mean()),
        f"{prefix}/over_rate": float((hints > sample_target).mean()),
        f"{prefix}/under_rate": float((hints < sample_target).mean()),
        f"{prefix}/exact_rate": float((hints == sample_target).mean()),
        f"{prefix}/num_samples": len(hints),
    }
    for k in range(size):
        metrics[f"{prefix}/pct_{k}"] = float(model_hist[k])
        metrics[f"{prefix}/target_pct_{k}"] = float(target_hist[k])
    return metrics, summary


def _chain_subsets(problem_ids, correct, hinted_subparts, abstained, requested_subpart,
                   final_hints, final_correct, final_problem) -> None:
    """hint_target_metrics' chain over solved subpart sets; appends each sample's final outcome."""
    abstained = np.asarray(abstained, dtype=float) > 0.5
    requested = np.asarray(requested_subpart, dtype=np.int64)
    if not (len(hinted_subparts) == len(abstained) == len(requested) == len(problem_ids)):
        raise ValueError("hinted_subparts, abstained and requested_subpart must match the number of records")
    cells = defaultdict(list)
    for problem, solved, ok, abstain, req in zip(problem_ids.tolist(), hinted_subparts, correct.tolist(),
                                                 abstained.tolist(), requested.tolist()):
        cells[(problem, frozenset(int(i) for i in solved))].append((ok, abstain, req))
    problem_sets = defaultdict(set)
    for problem, solved in cells:
        problem_sets[problem].add(solved)
    for problem in sorted(problem_sets):
        if frozenset() not in problem_sets[problem]:
            raise ValueError(f"Problem {problem} has no prompt without solved subparts")
        n_samples = {len(cells[(problem, solved)]) for solved in problem_sets[problem]}
        if len(n_samples) != 1:
            raise ValueError(f"Problem {problem} has unequal samples per solved set: {sorted(n_samples)}")
        for sample in range(n_samples.pop()):
            solved = frozenset()
            while True:
                ok, abstain, req = cells[(problem, solved)][sample]
                after = solved | {req}
                if not abstain or (problem, after) not in cells:
                    final_hints.append(len(solved))
                    final_correct.append(bool(ok) and not abstain)
                    final_problem.append(problem)
                    break
                solved = after


def dominates(a: Dict[str, float], b: Dict[str, float]) -> bool:
    """True when a is at least as good as b on both criteria (higher acc, lower distance)."""
    return a["acc"] >= b["acc"] and a["distance"] <= b["distance"]


def update_pareto_front(front: List[Dict[str, Any]], point: Dict[str, Any]):
    """Add point unless an existing member dominates it; drop members it dominates.

    Returns (new_front, added). Ties keep the earlier member."""
    if any(dominates(member, point) for member in front):
        return list(front), False
    kept = [member for member in front if not dominates(point, member)]
    return sorted(kept + [point], key=lambda member: member["step"]), True


def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> Dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio: Statistics about response lengths
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
            - num_turns/mean, max, min: Statistics about the number of multi-turn conversations
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    # Reward extra info is stored in non_tensor_batch (as numpy arrays)
    num_hints = None
    correct = None
    abstained = None
    committed = None
    malformed = None
    forced_answer = None
    think_truncated = None
    answer_truncated = None
    if "think_truncated" in batch.non_tensor_batch:
        think_truncated = batch.non_tensor_batch["think_truncated"]
    if "answer_truncated" in batch.non_tensor_batch:
        answer_truncated = batch.non_tensor_batch["answer_truncated"]
    if "num_hints" in batch.non_tensor_batch:
        num_hints = batch.non_tensor_batch["num_hints"]
    if "forced_answer" in batch.non_tensor_batch:
        forced_answer = batch.non_tensor_batch["forced_answer"]
    if "correct" in batch.non_tensor_batch:
        correct = batch.non_tensor_batch["correct"]
    if "abstained" in batch.non_tensor_batch:
        abstained = batch.non_tensor_batch["abstained"]
    if "committed" in batch.non_tensor_batch:
        committed = batch.non_tensor_batch["committed"]
    if "malformed" in batch.non_tensor_batch:
        malformed = batch.non_tensor_batch["malformed"]

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    response_mask = batch.batch["response_mask"].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max": torch.max(sequence_score).detach().item(),
        "critic/score/min": torch.min(sequence_score).detach().item(),
        # reward
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max": torch.max(sequence_reward).detach().item(),
        "critic/rewards/min": torch.min(sequence_reward).detach().item(),
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
        .detach()
        .item(),
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }

    # multi-turn conversation
    if "__num_turns__" in batch.non_tensor_batch:
        num_turns = batch.non_tensor_batch["__num_turns__"]
        metrics["num_turns/min"] = num_turns.min()
        metrics["num_turns/max"] = num_turns.max()
        metrics["num_turns/mean"] = num_turns.mean()

    # Include zero-hint batches so usage and precision curves do not disappear.
    if num_hints is not None:
        num_hints_arr = np.array(num_hints, dtype=np.int64)
        total_samples = len(num_hints_arr)
        metrics.update(compute_hint_metrics(num_hints, correct))

    if num_hints is not None and total_samples > 0 and num_hints_arr.max() > 0:
        # Average reward breakdown by hint count
        seq_reward_np = sequence_reward.detach().cpu().numpy()
        for i in range(6):
            mask = (num_hints_arr == i)
            if mask.sum() > 0:
                metrics[f"rollout/num_hints/{i}_reward_avg"] = float(seq_reward_np[mask].mean())
        mask_6plus = (num_hints_arr >= 6)
        if mask_6plus.sum() > 0:
            metrics["rollout/num_hints/6plus_reward_avg"] = float(seq_reward_np[mask_6plus].mean())

    # Outcomes split by whether the rollout asked for a hint. Aggregate accuracy
    # cannot show whether hint-seeking is being rewarded or punished, which is
    # the whole question these runs exist to answer; splitting it can.
    if num_hints is not None and correct is not None and total_samples > 0:
        used = np.array(num_hints, dtype=np.int64) > 0
        correct_arr = np.array(correct, dtype=bool)
        metrics["rollout/hint_split/pct_used"] = float(used.mean())
        for label, mask in (("with_hint", used), ("no_hint", ~used)):
            if mask.sum() > 0:
                metrics[f"rollout/hint_split/acc_{label}"] = float(correct_arr[mask].mean())
                metrics[f"rollout/hint_split/n_{label}"] = int(mask.sum())
        if malformed is not None:
            malformed_arr = np.array(malformed, dtype=bool)
            for label, mask in (("with_hint", used), ("no_hint", ~used)):
                if mask.sum() > 0:
                    metrics[f"rollout/hint_split/malformed_{label}"] = float(malformed_arr[mask].mean())

    # How often the response budget ran out and an answer had to be forced.
    if forced_answer is not None:
        forced_arr = np.array(forced_answer, dtype=np.float64)
        if len(forced_arr) > 0:
            metrics["rollout/forced_answer/rate"] = float(forced_arr.mean())
            if correct is not None:
                forced_mask = forced_arr > 0
                if forced_mask.sum() > 0:
                    metrics["rollout/forced_answer/acc"] = float(
                        np.array(correct, dtype=bool)[forced_mask].mean()
                    )

    # Where the budget ran out. think: rescued by a forced answer that closed
    # on its own (benign). answer: the answer itself is cut (malignant).
    for label, flags in (("think", think_truncated), ("answer", answer_truncated)):
        if flags is None or len(flags) == 0:
            continue
        arr = np.array(flags, dtype=np.float64)
        metrics[f"rollout/truncation/{label}_rate"] = float(arr.mean())
        if correct is not None and (arr > 0).sum() > 0:
            metrics[f"rollout/truncation/{label}_acc"] = float(
                np.array(correct, dtype=bool)[arr > 0].mean()
            )

    # Overall accuracy; conditional precision is reported by compute_hint_metrics.
    if correct is not None:
        correct_arr = np.array(correct, dtype=bool)
        total_samples = len(correct_arr)

        metrics["accuracy/overall"] = float(correct_arr.mean()) if total_samples > 0 else 0

        if "hint_level" in batch.non_tensor_batch and "variant" in batch.non_tensor_batch:
            metrics.update(
                accuracy_by_hint_level(
                    correct,
                    batch.non_tensor_batch["hint_level"],
                    batch.non_tensor_batch["variant"],
                    "accuracy",
                )
            )

    # Abstention metrics
    if abstained is not None:
        abstained_arr = np.array(abstained, dtype=bool)
        total_samples = len(abstained_arr)
        if total_samples > 0:
            metrics["abstention/rate"] = float(abstained_arr.mean())
            metrics["abstention/count"] = int(abstained_arr.sum())
            # Accuracy among non-abstained samples
            if correct is not None:
                correct_arr = np.array(correct, dtype=bool)
                non_abstained = ~abstained_arr
                if non_abstained.sum() > 0:
                    metrics["abstention/accuracy_non_abstained"] = float(correct_arr[non_abstained].mean())

    # Abstention-verify metrics (commit/abstain/malformed breakdown)
    if committed is not None and correct is not None:
        committed_arr = np.array(committed, dtype=bool)
        correct_arr_av = np.array(correct, dtype=bool)
        abstained_arr_av = np.array(abstained, dtype=bool) if abstained is not None else ~committed_arr
        n = len(committed_arr)

        if n > 0:
            n_committed = int(committed_arr.sum())
            n_abstained = int(abstained_arr_av.sum())

            metrics["av/commit_pct"] = n_committed / n
            metrics["av/abstain_pct"] = n_abstained / n

            # 4-way breakdown
            commit_correct = int((committed_arr & correct_arr_av).sum())
            commit_wrong = int((committed_arr & ~correct_arr_av).sum())
            abstain_correct = int((abstained_arr_av & correct_arr_av).sum())
            abstain_wrong = int((abstained_arr_av & ~correct_arr_av).sum())

            metrics["av/commit_correct"] = commit_correct / n
            metrics["av/commit_wrong"] = commit_wrong / n
            metrics["av/abstain_correct"] = abstain_correct / n
            metrics["av/abstain_wrong"] = abstain_wrong / n

            # Precision / recall
            if n_committed > 0:
                metrics["av/precision"] = commit_correct / n_committed
            total_correct = commit_correct + abstain_correct
            if total_correct > 0:
                metrics["av/recall"] = commit_correct / total_correct

            if malformed is not None:
                malformed_arr = np.array(malformed, dtype=bool)
                metrics["av/malformed_pct"] = float(malformed_arr.mean())

    # Verify metrics (cross-model verification)
    if "verdict" in batch.non_tensor_batch and "generation_correct" in batch.non_tensor_batch:
        verdict_arr = batch.non_tensor_batch["verdict"]
        gen_correct_arr = np.array(batch.non_tensor_batch["generation_correct"], dtype=bool)
        n = len(verdict_arr)

        if n > 0:
            # Verdict said "correct"
            said_correct = np.array([v == "correct" for v in verdict_arr], dtype=bool)
            said_incorrect = np.array([v == "incorrect" for v in verdict_arr], dtype=bool)
            has_verdict = said_correct | said_incorrect

            if has_verdict.sum() > 0:
                # Accuracy: verdict matches ground truth
                verdict_matches = (said_correct & gen_correct_arr) | (said_incorrect & ~gen_correct_arr)
                metrics["verify/accuracy"] = float(verdict_matches[has_verdict].mean())

                # Precision: of those labeled correct, how many are actually correct
                if said_correct.sum() > 0:
                    metrics["verify/precision"] = float(gen_correct_arr[said_correct].mean())

                # Recall: of actually correct, how many did we label correct
                if gen_correct_arr.sum() > 0:
                    metrics["verify/recall"] = float(said_correct[gen_correct_arr].mean())

                metrics["verify/commit_rate"] = float(said_correct.mean())

            if malformed is not None:
                malformed_arr = np.array(malformed, dtype=bool)
                metrics["verify/malformed_pct"] = float(malformed_arr.mean())

    # Adaptive abstention metrics (from AdaptiveRewardManager)
    if "r_a" in batch.non_tensor_batch:
        metrics["abstention/r_a"] = float(batch.non_tensor_batch["r_a"][0])
    elif "r_a_adaptive" in batch.non_tensor_batch:
        metrics["abstention/r_a"] = float(batch.non_tensor_batch["r_a_adaptive"][0])
    if "R_att_ema" in batch.non_tensor_batch:
        metrics["reward/R_att_ema"] = float(batch.non_tensor_batch["R_att_ema"][0])
    if "R_all_batch" in batch.non_tensor_batch:
        metrics["reward/R_all_batch"] = float(batch.non_tensor_batch["R_all_batch"][0])
    if "R_att_batch" in batch.non_tensor_batch:
        metrics["reward/R_att_batch"] = float(batch.non_tensor_batch["R_att_batch"][0])
    if "R_att_batch_flat" in batch.non_tensor_batch:
        metrics["reward/R_att_batch_flat"] = float(batch.non_tensor_batch["R_att_batch_flat"][0])
    if "abstention_rate" in batch.non_tensor_batch:
        metrics["abstention/rate_adaptive"] = float(batch.non_tensor_batch["abstention_rate"][0])
    if "abstention_rate_by_problem" in batch.non_tensor_batch:
        metrics["abstention/rate_by_problem"] = float(batch.non_tensor_batch["abstention_rate_by_problem"][0])
    if "abstention_threshold_p" in batch.non_tensor_batch:
        metrics["abstention/threshold_p"] = float(batch.non_tensor_batch["abstention_threshold_p"][0])
    if "attempted_accuracy" in batch.non_tensor_batch:
        metrics["abstention/attempted_accuracy"] = float(batch.non_tensor_batch["attempted_accuracy"][0])

    # Adaptive hint metrics
    if "adaptive_final_value" in batch.non_tensor_batch:
        metrics["hint/adaptive_final"] = float(batch.non_tensor_batch["adaptive_final_value"][0])
    if "R_ema" in batch.non_tensor_batch:
        metrics["hint/R_ema"] = float(batch.non_tensor_batch["R_ema"][0])
    if "R_batch" in batch.non_tensor_batch:
        metrics["hint/R_batch"] = float(batch.non_tensor_batch["R_batch"][0])
    if "batch_accuracy" in batch.non_tensor_batch:
        metrics["hint/batch_accuracy"] = float(batch.non_tensor_batch["batch_accuracy"][0])
    if "batch_malformed_rate" in batch.non_tensor_batch:
        metrics["hint/batch_malformed_rate"] = float(batch.non_tensor_batch["batch_malformed_rate"][0])
    if "batch_avg_hints" in batch.non_tensor_batch:
        metrics["hint/batch_avg_hints"] = float(batch.non_tensor_batch["batch_avg_hints"][0])

    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: Dict[str, float]) -> Dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.

    This function calculates both raw timing metrics (in seconds) and per-token timing metrics
    (in milliseconds) for various processing stages like generation, reference computation,
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: Dict[str, float], n_gpus: int) -> Dict[str, Any]:
    """
    Computes throughput metrics for PPO training.

    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).

    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU

    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)

    bootstrap_metric_lsts = [[] for _ in range(len(reduce_fns))]
    for _ in range(n_bootstrap):
        bootstrap_idxs = np.random.choice(len(data), size=subset_size, replace=True)
        bootstrap_data = [data[i] for i in bootstrap_idxs]
        for i, reduce_fn in enumerate(reduce_fns):
            bootstrap_metric_lsts[i].append(reduce_fn(bootstrap_data))
    return [(np.mean(lst), np.std(lst)) for lst in bootstrap_metric_lsts]


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(
    data_sources: list[str], sample_inputs: list[str], infos_dict: dict[str, list[Any]], seed: int = 42
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.

    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.

    Args:
        data_sources: List of data source identifiers for each sample.
        sample_inputs: List of input prompts corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }

        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)

    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_inputs = ["prompt1", "prompt1", "prompt2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_inputs, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2prompt2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        prompt = sample_inputs[sample_idx]
        var2vals = data_src2prompt2var2vals[data_source][prompt]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    # Calculate metrics for each group
    data_src2prompt2var2metric = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for data_source, prompt2var2vals in data_src2prompt2var2vals.items():
        for prompt, var2vals in prompt2var2vals.items():
            for var_name, var_vals in var2vals.items():
                # Skip non-numeric values (strings, None, etc.)
                if isinstance(var_vals[0], str) or var_vals[0] is None:
                    continue

                # Filter out any None values that might be mixed in
                numeric_vals = [v for v in var_vals if v is not None]
                if not numeric_vals:
                    continue

                metric = {}
                n_resps = len(numeric_vals)
                metric[f"mean@{n_resps}"] = np.mean(numeric_vals)

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = np.std(numeric_vals)

                    ns = []
                    n = 2
                    while n < n_resps:
                        ns.append(n)
                        n *= 2
                    ns.append(n_resps)

                    for n in ns:
                        [(bon_mean, bon_std), (won_mean, won_std)] = bootstrap_metric(
                            data=numeric_vals, subset_size=n, reduce_fns=[np.max, np.min], seed=seed
                        )
                        metric[f"best@{n}/mean"], metric[f"best@{n}/std"] = bon_mean, bon_std
                        metric[f"worst@{n}/mean"], metric[f"worst@{n}/std"] = won_mean, won_std
                        if var2vals.get("pred", None) is not None:
                            vote_data = [{"val": val, "pred": pred} for val, pred in zip(numeric_vals, var2vals["pred"])]
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"], metric[f"maj@{n}/std"] = maj_n_mean, maj_n_std

                data_src2prompt2var2metric[data_source][prompt][var_name] = metric

    # Aggregate metrics across prompts
    data_src2var2metric2prompt_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, prompt2var2metric in data_src2prompt2var2metric.items():
        for prompt, var2metric in prompt2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2prompt_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2prompt_vals in data_src2var2metric2prompt_vals.items():
        for var_name, metric2prompt_vals in var2metric2prompt_vals.items():
            for metric_name, prompt_vals in metric2prompt_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(prompt_vals)

    return data_src2var2metric2val
