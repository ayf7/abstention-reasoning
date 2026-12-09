"""method_c_self: after thinking, the model writes <answer> or <abstain>.

Commit is worth exactly what the answer would have scored: the rollout loop opens
<answer> after an abstaining rollout's </think> and the tests run on that branch. The
thinking of an abstaining rollout is trained on that branch's result, as if it had
committed, so writing a worse solution never pays through abstaining. See
utils/abstain.py for the shared objective.
"""
import numpy as np

from recipe.methods.utils import abstain
from recipe.methods.utils.registry import register_rl_method


@register_rl_method("method_c_self")
def method_c_self(
    trainer,
    *,
    total_steps: int = 100,
    train_batch_size: int = 48,  # 8 problems x 6 hint levels
    group_size: int = 6,  # rows per problem, kept together in a batch
    val_batch_size: int = 750,
    n_samples: int = 8,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2560,
    max_response_length: int = 4640,
    think_budget: int | None = None,
    answer_budget: int = 0,  # >0 forces an answer on truncation; off by default
    abstain_branches: int = 1,  # answers sampled for each abstaining rollout
    reward_function: str = "compute_score",
    solving_loss: bool = True,  # v2; False (v1) trains only the <abstain> tokens
    hint_budget: float | None = 2.0,  # target mean final hint level; None keeps hint_cost fixed
    hint_cost: float = 0.0,  # initial cost of one hint level
    hint_cost_lr: float = 0.05,
):
    abstain.check_position(trainer, "after_think")
    lam = hint_cost
    for step in trainer.steps():
        with step.timer("step"):
            batch = trainer.generate(step, n=n_samples)
            scores, extra = trainer.reward(step, batch)
            batch = trainer.old_log_prob(step, batch)
            batch = trainer.ref_log_prob(step, batch)
            with step.timer("adv"):
                parsed = abstain.parse(batch, trainer.tokenizer, "after_think")
                problem, level = abstain.groups(batch)
                abstained, correct = parsed["abstain_at"] >= 0, np.array(extra["correct"])
                branches = batch.non_tensor_batch["abstain_branches"]
                rows = [i for i in np.flatnonzero(abstained) for _ in branches[i]]
                passed = abstain.score(trainer, batch, rows, [t for i in np.flatnonzero(abstained) for t in branches[i]])
                q_commit = np.full(len(correct), np.nan)
                for i in np.flatnonzero(abstained):
                    if branches[i]:
                        q_commit[i] = passed[[j for j, r in enumerate(rows) if r == i]].mean()
                stats = abstain.chain(problem, level, abstained, correct, lam)
                decision = np.where(abstained, stats["q_abstain"] - q_commit, np.nan)
                solving = np.where(abstained, q_commit, correct)
                solving_end = np.where(abstained, parsed["think_end"], parsed["length"])
                adv, loss_mask = abstain.advantages(batch, parsed, problem, level, decision, solving,
                                                    solving_end, solving_loss)
                batch.batch["token_level_scores"] = batch.batch["token_level_rewards"] = scores
                batch.batch["advantages"] = batch.batch["returns"] = adv
                batch.non_tensor_batch.update({k: np.array(v) for k, v in extra.items()})
                abstain.log(step, stats, lam, parsed, decision)
                step.metrics["abstain/branch_pass"] = float(passed.mean()) if len(passed) else 0.0
                lam = abstain.update_cost(lam, stats["final_level"], hint_budget, hint_cost_lr)
            trainer.update_actor(step, batch, loss_mask)
            trainer.dump_rollouts(step, batch, extra)
            trainer.validate_and_save(step)
        trainer.log(step, batch)
