"""sys_2_continue (formerly method_b): the model asks for hints mid-thought with <request></request> and keeps going.

The hint loop (verl/workers/rollout/hint_loop.py) injects the next hint after each request;
injected text is excluded from the loss (its document_mask is 0, which becomes the
response mask). Reward: correctness, minus hint_penalty per hint, minus exhausted_penalty
per request past the last hint; more than max_exhausted_requests of those scores 0.
Defaults are train_rl's; leetcode's rl_params cap it at 100 steps (validation accuracy has
plateaued by then and longer runs drift to 0 hints). Lengths: the
model writes at most think_budget tokens of its own (2048, as the other methods' response)
and the response also holds hint_budget tokens of injected hint text, so the response is
think_budget + hint_budget. Composed runs (K subparts) scale both by K.

max_hints is 6 while the leetcode prompt promises 4 hints: requests 5 and 6 get
"No more hints available." and count as exhausted (6 is also the rollout's default).
"""
import numpy as np
from omegaconf import OmegaConf

from verl.trainer.ppo import core_algos

from recipe.methods.utils.registry import register_rl_method


def _budgets(params, config) -> dict:
    """Per-subpart think/hint budgets -> the run's think_budget and response length (K subparts)."""
    k = max(1, int(OmegaConf.select(config, "actor_rollout_ref.rollout.subpart_requests", default=0) or 0),
            int(OmegaConf.select(config, "actor_rollout_ref.rollout.composed_k", default=0) or 0))
    think, response = params["think_budget"] * k, params["max_response_length"]
    if response is None:
        response = (params["think_budget"] + params["hint_budget"]) * k
    if think > response:
        raise ValueError(f"think_budget {think} (x{k} subparts) exceeds max_response_length {response}")
    return {"actor_rollout_ref.rollout.think_budget": think, "data.max_response_length": response}


@register_rl_method("sys_2_continue", reward_kwargs=("hint_penalty", "format_score", "exhausted_penalty",
                                                     "max_exhausted_requests", "nested_request"),
                    derive=_budgets)
def sys_2_continue(
    trainer,
    *,
    total_steps: int = 400,
    train_batch_size: int = 64,
    val_batch_size: int = 64,
    n_samples: int = 8,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2048,
    # None: (think_budget + hint_budget) * K. Set explicitly to override.
    max_response_length: int | None = None,
    think_budget: int = 2048,
    hint_budget: int = 2048,
    allow_hint: bool = True,
    max_hints: int = 6,
    max_turns: int = 6,
    nested_request: bool = True,
    reward_function: str = "compute_score_hint",
    hint_penalty: float = 0.1,
    format_score: float = 0.1,
    exhausted_penalty: float = 0.2,
    max_exhausted_requests: int = 2,
    norm_adv_by_std: bool = True,
):
    for step in trainer.steps():
        with step.timer("step"):
            batch = trainer.generate(step, n=n_samples)
            scores, extra = trainer.reward(step, batch)
            batch = trainer.old_log_prob(step, batch)
            batch = trainer.ref_log_prob(step, batch)
            with step.timer("adv"):
                batch.batch["token_level_scores"] = scores
                batch.batch["token_level_rewards"] = scores
                batch.non_tensor_batch.update({k: np.array(v) for k, v in extra.items()})
                batch.batch["advantages"], batch.batch["returns"] = core_algos.compute_grpo_outcome_advantage(
                    token_level_rewards=scores, response_mask=batch.batch["response_mask"],
                    index=batch.non_tensor_batch["uid"], norm_adv_by_std_in_grpo=norm_adv_by_std)
            trainer.update_actor(step, batch)
            trainer.dump_rollouts(step, batch, extra)
            trainer.validate_and_save(step)
        trainer.log(step, batch)
