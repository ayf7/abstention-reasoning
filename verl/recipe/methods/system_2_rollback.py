"""system_2_rollback (formerly abstain_grpo): GRPO with abstaining scored as a fixed reward.

Every (problem, hint level) is its own prompt. A rollout that writes <abstain> where its
method config abstains (system_2_rollback mid-thought; the older abstain_grpo configs after
thinking) scores abstain_score; otherwise it is scored as hint_reference's rollouts are: 1.0 if
correct, format_score for a finished wrong attempt, 0.0 else. Answering is then worth
p + format_score * (1 - p) to abstaining's abstain_score, so the policy should answer when
P(correct) is above about 0.44 (0.5 and 0.1). system_2_rollback.yaml sets format_score to 0,
so answering beats abstaining exactly when P(correct) > abstain_score.
Rollouts are not forced to answer (answer_budget 0; forced_penalty only applies when it is set).
Batch and length defaults are leetcode_o3's method_ac (now hint_reference) RL run settings.
"""
import numpy as np

from verl.trainer.ppo import core_algos

from recipe.methods.utils.registry import register_rl_method


@register_rl_method("system_2_rollback", reward_kwargs=("abstain_position_allowed", "abstain_score",
                                                        "format_score", "forced_penalty"))
def system_2_rollback(
    trainer,
    *,
    total_steps: int = 150,
    train_batch_size: int = 32,
    val_batch_size: int = 750,
    n_samples: int = 16,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2560,
    max_response_length: int = 4640,
    think_budget: int | None = None,
    answer_budget: int = 0,  # >0 forces an answer on truncation; off by default
    reward_function: str = "compute_score_abstain",
    abstain_position_allowed: str | None = None,  # None: the rollout's abstain position (the method's)
    abstain_score: float = 0.5,
    format_score: float = 0.1,
    forced_penalty: float = 0.0,
    norm_adv_by_std: bool = True,
):
    position = trainer.config.actor_rollout_ref.rollout.get("abstain")
    if abstain_position_allowed != position:
        raise ValueError(f"abstain_position_allowed is {abstain_position_allowed!r}, the rollout abstains "
                         f"{position!r}; train_rl sets it from the method config")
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
                log(step, batch, extra)
            trainer.update_actor(step, batch)
            trainer.dump_rollouts(step, batch, extra)
            trainer.validate_and_save(step)
        trainer.log(step, batch)


def log(step, batch, extra) -> None:
    abstained, correct = np.array(extra["abstained"]), np.array(extra["correct"])
    level = np.array([int(x) for x in batch.non_tensor_batch["hint_level"]])
    m = step.metrics
    m["abstain/rate"] = float(abstained.mean())
    m["abstain/misplaced"] = float(np.mean(extra["misplaced_abstain"]))
    for L in np.unique(level):
        g = level == L
        m[f"abstain/rate_L{L}"] = float(abstained[g].mean())
        if (~abstained[g].astype(bool)).any():
            m[f"abstain/pass_answered_L{L}"] = float(correct[g & ~abstained.astype(bool)].mean())
