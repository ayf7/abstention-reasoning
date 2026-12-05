"""The operations an RL method's loop is built from: verl's RayPPOTrainer, one call per stage.

A method file calls these in the order it wants; none of them decides what a method
does. Their bodies are the corresponding stages of RayPPOTrainer.fit.
"""
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    hint_metrics_reward_info,
)
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_response_mask
from verl.trainer.ppo.reward import compute_reward
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics

# Batch fields the rollout needs; the rest stay on the training batch.
_GEN_KEYS = ["input_ids", "attention_mask", "position_ids"]
_GEN_NON_TENSOR_KEYS = ["raw_prompt_ids"]
_GEN_NON_TENSOR_OPTIONAL = ["hint_exprs", "target", "numbers", "multi_modal_data", "raw_prompt",
                            "tools_kwargs", "interaction_kwargs", "agent_name"]


@dataclass
class Step:
    number: int
    epoch: int
    batch: DataProto
    is_last: bool
    metrics: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)

    @contextmanager
    def timer(self, name: str):
        with marked_timer(name, self.timing):
            yield


class MethodTrainer(RayPPOTrainer):
    """RayPPOTrainer whose fit() runs the registered method instead of the built-in PPO loop."""

    def __init__(self, *args, method_fn, method_params, **kwargs):
        super().__init__(*args, **kwargs)
        self.method_fn, self.method_params = method_fn, method_params

    def fit(self):
        self.method_fn(self, **self.method_params)

    # ---------- loop ----------

    def steps(self):
        """Steps from the last checkpoint to total_training_steps, one training batch each."""
        from verl.utils.tracking import Tracking

        self.logger = Tracking(project_name=self.config.trainer.project_name,
                               experiment_name=self.config.trainer.experiment_name,
                               default_backend=self.config.trainer.logger,
                               config=OmegaConf.to_container(self.config, resolve=True))
        self.global_steps = 0
        self._load_checkpoint()
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            print(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self.logger.finish()
                return
        progress = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        self.global_steps += 1
        self.max_steps_duration = 0
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                step = Step(self.global_steps, epoch, DataProto.from_single_dict(batch_dict),
                            is_last=self.global_steps >= self.total_training_steps)
                yield step
                progress.update(1)
                self.global_steps += 1
                if step.is_last:
                    progress.close()
                    self.logger.finish()
                    return
        progress.close()
        self.logger.finish()

    # ---------- stages ----------

    def generate(self, step: Step, n: int) -> DataProto:
        """n rollouts per prompt, joined to the prompts (repeated n times, grouped by `uid`)."""
        batch = step.batch
        keys = _GEN_NON_TENSOR_KEYS + [k for k in _GEN_NON_TENSOR_OPTIONAL if k in batch.non_tensor_batch]
        gen_batch = batch.pop(batch_keys=_GEN_KEYS, non_tensor_batch_keys=keys)
        with step.timer("gen"):
            out = self.actor_rollout_wg.generate_sequences(gen_batch)
            step.timing.update(out.meta_info.pop("timing"))
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
        batch = batch.repeat(repeat_times=n, interleave=True).union(out)
        if "response_mask" not in batch.batch:
            batch.batch["response_mask"] = compute_response_mask(batch)
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics=step.metrics)
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        return batch

    def reward(self, step: Step, batch: DataProto) -> tuple[torch.Tensor, dict]:
        """(token-level scores, extra per-sample info) from the reward function. With
        data.hint_metrics_source=prompt, num_hints is the prompt's hint level, as in fit()."""
        with step.timer("reward"):
            scores, extra = compute_reward(batch, self.reward_fn)
        source = OmegaConf.select(self.config, "data.hint_metrics_source", default="rollout")
        return scores, hint_metrics_reward_info(batch, extra, source)

    def old_log_prob(self, step: Step, batch: DataProto) -> DataProto:
        """The batch with the current policy's log probs, which the update's ratio is taken against."""
        with step.timer("old_log_prob"):
            out = self.actor_rollout_wg.compute_log_prob(batch)
            entropy = agg_loss(loss_mat=out.batch.pop("entropys"), loss_mask=batch.batch["response_mask"],
                               loss_agg_mode=self.config.actor_rollout_ref.actor.loss_agg_mode)
            step.metrics["actor/entropy"] = entropy.detach().item()
            batch = batch.union(out)
            if "rollout_log_probs" in batch.batch.keys():
                mask = batch.batch["attention_mask"][:, -batch.batch["responses"].size(1):].bool()
                diff = torch.masked_select(torch.abs(torch.exp(batch.batch["rollout_log_probs"]) - torch.exp(batch.batch["old_log_probs"])), mask)
                step.metrics.update({"training/rollout_probs_diff_max": diff.max().item(),
                                     "training/rollout_probs_diff_mean": diff.mean().item(),
                                     "training/rollout_probs_diff_std": diff.std().item()})
        return batch

    def ref_log_prob(self, step: Step, batch: DataProto) -> DataProto:
        """The batch with the reference policy's log probs, for the KL loss."""
        with step.timer("ref"):
            wg = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
            return batch.union(wg.compute_ref_log_prob(batch))

    def update_actor(self, step: Step, batch: DataProto, loss_mask: torch.Tensor | None = None) -> None:
        """One policy update. `loss_mask` limits the tokens the loss covers (default: the response
        mask); the batch keeps its response mask for logging. Skipped when the mask is empty."""
        response_mask = batch.batch["response_mask"]
        if loss_mask is not None:
            if not loss_mask.any():
                step.metrics["actor/skipped_update"] = 1
                return
            batch.batch["response_mask"] = loss_mask
        with step.timer("update_actor"):
            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
            out = self.actor_rollout_wg.update_actor(batch)
        batch.batch["response_mask"] = response_mask
        step.metrics.update(reduce_metrics(out.meta_info["metrics"]))

    # ---------- bookkeeping ----------

    def dump_rollouts(self, step: Step, batch: DataProto, extra: dict) -> None:
        """Write this step's rollouts to trainer.rollout_data_dir, if set."""
        path = self.config.trainer.get("rollout_data_dir", None)
        if not path:
            return
        with step.timer("dump_rollout_generations"):
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            self._dump_generations(inputs=self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True),
                                   outputs=self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True),
                                   scores=scores, reward_extra_infos_dict=extra, dump_path=path)
            s = np.array(scores)
            print(f"[Step {step.number}] Rollout scores: mean={s.mean():.3f}, std={s.std():.3f}, "
                  f"min={s.min():.3f}, max={s.max():.3f}, >0: {(s > 0).sum()}/{len(s)} ({100 * (s > 0).mean():.1f}%)")

    def validate_and_save(self, step: Step) -> None:
        """Validate every test_freq steps (keeping the best checkpoint) and save every save_freq steps."""
        t = self.config.trainer
        if self.val_reward_fn is not None and t.test_freq > 0 and (step.is_last or step.number % t.test_freq == 0):
            with step.timer("testing"):
                val_metrics = self._validate()
            step.metrics.update(val_metrics)
            self._maybe_save_best_checkpoint(val_metrics)
        expiring = should_save_ckpt_esi(max_steps_duration=self.max_steps_duration, redundant_time=t.esi_redundant_time)
        if t.save_freq > 0 and (step.is_last or step.number % t.save_freq == 0 or expiring):
            with step.timer("save_checkpoint"):
                self._save_checkpoint()
        if step.is_last and t.get("save_last", False) and getattr(self, "_last_saved_step", None) != step.number:
            with step.timer("save_checkpoint"):
                self._save_checkpoint()

    def log(self, step: Step, batch: DataProto) -> None:
        """Log the step's metrics with verl's data, timing and throughput metrics."""
        self.max_steps_duration = max(self.max_steps_duration, step.timing["step"])
        step.metrics.update({"training/global_step": step.number, "training/epoch": step.epoch})
        step.metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
        step.metrics.update(compute_timing_metrics(batch=batch, timing_raw=step.timing))
        step.metrics.update(compute_throughout_metrics(batch=batch, timing_raw=step.timing,
                                                       n_gpus=self.resource_pool_manager.get_n_gpus()))
        self.logger.log(data=step.metrics, step=step.number)
