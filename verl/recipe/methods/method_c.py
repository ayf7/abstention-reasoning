"""method_c: the verifier. Each prompt shows a solution; the model judges it, GRPO on the gold label.

Labelled rows are scored by compute_score's label branch (verl/recipe/leetcode/reward_function.py).
Defaults are leetcode_o3's method_c RL run (o3_vf_c_rl.sbatch, t4096_s8_1level_150step_force).
"""
import numpy as np

from verl.trainer.ppo import core_algos

from recipe.methods.utils.registry import register_rl_method


@register_rl_method("method_c")
def method_c(
    trainer,
    *,
    total_steps: int = 75,
    train_batch_size: int = 64,
    val_batch_size: int = 128,
    n_samples: int = 8,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 8192,
    max_response_length: int = 2048,
    reward_function: str = "compute_score",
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
