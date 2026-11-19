"""method_b: the model asks for hints mid-thought with <request></request> and keeps going.

The hint loop (verl/workers/rollout/hint_loop.py) injects the next hint after each request;
injected text is excluded from the loss (its document_mask is 0, which becomes the
response mask). Reward: correctness, minus hint_penalty per hint, minus exhausted_penalty
per request past the last hint; more than max_exhausted_requests of those scores 0.
Defaults are leetcode_o2's method_b RL run (t4096_s16_150step).

max_hints is 6 while the leetcode prompt promises 4 hints: requests 5 and 6 get
"No more hints available." and count as exhausted. Kept so the run reproduces.
"""
import numpy as np

from verl.trainer.ppo import core_algos

from recipe.methods.utils.registry import register_rl_method


@register_rl_method("method_b", reward_kwargs=("hint_penalty", "format_score", "exhausted_penalty",
                                               "max_exhausted_requests", "nested_request"))
def method_b(
    trainer,
    *,
    total_steps: int = 150,
    train_batch_size: int = 32,
    val_batch_size: int = 128,
    n_samples: int = 16,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2048,
    max_response_length: int = 6144,
    think_budget: int | None = 4096,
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
