"""hint_reference (formerly method_ac): one attempt per prompt at the prompt's hint level, GRPO on test correctness.

Defaults are train_rl's, as for every task; the leetcode method config's rl_params
holds leetcode_o3's method_ac (now hint_reference) RL run (t4096_s8_1level_150step_force): rollouts think for
up to 4096 tokens, and one cut off mid-think gets 512 more to answer in, at a cost of
forced_penalty.
"""
import numpy as np

from verl.trainer.ppo import core_algos

from recipe.methods.utils.registry import register_rl_method


@register_rl_method("hint_reference", reward_kwargs=("forced_penalty",))
def hint_reference(
    trainer,
    *,
    total_steps: int = 400,
    train_batch_size: int = 64,
    val_batch_size: int = 64,
    n_samples: int = 8,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2048,
    max_response_length: int = 2048,
    think_budget: int | None = None,
    answer_budget: int = 0,
    max_turns: int = 6,  # generations per rollout; a stray request gets "No more hints" and goes on
    reward_function: str = "compute_score",
    forced_penalty: float = 0.0,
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
