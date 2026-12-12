"""Joint decision/solving GRPO with fixed-reward abstention before thinking."""

from recipe.methods.sys_2_rollback import sys_2_rollback
from recipe.methods.utils.registry import register_rl_method


@register_rl_method(
    "sys_1_joint", reward_kwargs=("abstain_position_allowed", "abstain_score", "format_score", "forced_penalty")
)
def sys_1_joint(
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
    answer_budget: int = 0,
    reward_function: str = "compute_score_abstain",
    abstain_position_allowed: str | None = None,
    abstain_score: float = 0.5,
    format_score: float = 0.1,
    forced_penalty: float = 0.0,
    norm_adv_by_std: bool = True,
):
    return sys_2_rollback(
        trainer,
        total_steps=total_steps,
        train_batch_size=train_batch_size,
        val_batch_size=val_batch_size,
        n_samples=n_samples,
        lr=lr,
        kl_loss_coef=kl_loss_coef,
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
        think_budget=think_budget,
        answer_budget=answer_budget,
        reward_function=reward_function,
        abstain_position_allowed=abstain_position_allowed,
        abstain_score=abstain_score,
        format_score=format_score,
        forced_penalty=forced_penalty,
        norm_adv_by_std=norm_adv_by_std,
    )
