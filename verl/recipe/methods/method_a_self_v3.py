"""method_a_self v3: the before-thinking decision is supervised against Bellman thresholds.

Every training rollout is forced to commit (FORCED_COMMIT, "<think>\n", is injected, untrained), so each
(problem, level) cell has a pass rate from all n rollouts whatever the policy would have
chosen. Backward induction over the problem's levels with a fixed cost `hint_cost` per
level labels each cell: abstain when its pass rate is below V*(L+1) - lam (see
pipeline/core/abstention.py). The label's tag is trained with advantage tag_coef * |margin|:

- commit cells: the injected <think> of every rollout;
- abstain cells: one rollout is rewritten to `<abstain>`, its weight counted n times so a
  cell weighs the same either way.

Each batch takes one update, so the PPO ratio is 1 and a tag advantage w is exactly a
w-weighted log-likelihood term. Tags the policy already gives more than `tag_hinge`
probability are not trained. The other rollouts get GRPO on their solving tokens
(correct minus the cell mean). Validation decodes freely.
"""
import numpy as np
import torch

from pipeline.core.abstention import shrink, thresholds
from recipe.methods.utils import abstain
from recipe.methods.utils.registry import register_rl_method
from verl.workers.rollout.hint_loop import FORCED_COMMIT


@register_rl_method("method_a_self_v3")
def method_a_self_v3(
    trainer,
    *,
    total_steps: int = 100,
    train_batch_size: int = 36,  # 6 problems x 6 hint levels
    group_size: int = 6,  # rows per problem, kept together in a batch
    val_batch_size: int = 750,
    n_samples: int = 16,
    lr: float = 1e-6,
    kl_loss_coef: float = 0.001,
    max_prompt_length: int = 2560,
    max_response_length: int = 4640,
    think_budget: int | None = None,
    answer_budget: int = 0,  # >0 forces an answer on truncation; off by default
    reward_function: str = "compute_score",
    force_commit: bool = True,
    hint_cost: float = 0.11,  # lam, fixed
    prior_strength: float = 2.0,  # pseudo-samples pulling a cell's pass rate toward its level's mean
    tag_coef: float = 0.1,  # at 1.0 a 2-step smoke moved p(abstain) 0.15 -> 0.44 in one step
    tag_hinge: float = 0.9,
):
    abstain.check_position(trainer, "before_think")
    tok = trainer.tokenizer
    think_ids, abstain_ids = tok.encode(FORCED_COMMIT, add_special_tokens=False), tok.encode("<abstain>", add_special_tokens=False)
    for step in trainer.steps():
        with step.timer("step"):
            batch = trainer.generate(step, n=n_samples)
            scores, extra = trainer.reward(step, batch)
            with step.timer("adv"):
                problem, level = abstain.groups(batch)
                correct = np.array(extra["correct"], dtype=float)
                cells = {(p, L): np.flatnonzero((problem == p) & (level == L))
                         for p, L in set(zip(problem.tolist(), level.tolist()))}
                level_mean = {L: correct[level == L].mean() for L in np.unique(level)}

                # Cell pass rates: all rollouts for the label; halves for the double estimator.
                p_all, p_a, p_b = (np.zeros(len(level)) for _ in range(3))
                for (p, L), rows in cells.items():
                    halves = rows[:len(rows) // 2], rows[len(rows) // 2:]
                    for out, r in ((p_all, rows), (p_a, halves[0]), (p_b, halves[1])):
                        out[rows] = shrink(correct[r].sum(), len(r), level_mean[L], prior_strength)
                thr = thresholds(problem, level, p_a, p_b, hint_cost)
                label_abstain, margin = p_all < thr, np.abs(p_all - thr)

                # Tags: the injected <think> on commit cells, one rewritten row on abstain cells.
                spans, weight = [None] * len(level), np.zeros(len(level))
                rewritten = np.zeros(len(level), dtype=bool)
                for (p, L), rows in cells.items():
                    if label_abstain[rows[0]]:
                        i = rows[0]
                        abstain.set_response(batch, i, abstain_ids, [1] * len(abstain_ids), tok.pad_token_id)
                        spans[i], weight[i], rewritten[i] = (0, len(abstain_ids)), tag_coef * margin[i] * len(rows), True
                    else:
                        for i in rows:
                            spans[i], weight[i] = (0, len(think_ids)), tag_coef * margin[i]

            batch = trainer.old_log_prob(step, batch)
            batch = trainer.ref_log_prob(step, batch)
            with step.timer("adv"):
                mask = batch.batch["response_mask"].clone()
                adv = torch.zeros_like(mask, dtype=torch.float32)
                for rows in cells.values():
                    rows = rows[~rewritten[rows]]
                    if len(rows) > 1:
                        for i, a in zip(rows, correct[rows] - correct[rows].mean()):
                            adv[i] = float(a)
                adv *= mask  # solving tokens only: the injected <think> is still masked here
                label_lp = abstain.span_log_prob(batch, spans)
                step.metrics["abstain/p_label"] = float(np.nanmean(np.exp(label_lp)))
                trained = abstain.tag_advantages(batch, spans, weight, label_lp, tag_hinge, adv, mask)

                # p(abstain) the policy gives each cell, read off the forced rollouts' <think>.
                think_lp = abstain.span_log_prob(batch, [None if r else (0, len(think_ids)) for r in rewritten])
                p_abs = 1 - np.exp(think_lp)
                for rows in cells.values():
                    p_abs[rows] = np.nanmean(p_abs[rows])
                batch.batch["token_level_scores"] = batch.batch["token_level_rewards"] = scores
                batch.batch["advantages"] = batch.batch["returns"] = adv
                extra["rewritten"] = rewritten.tolist()
                batch.non_tensor_batch.update({k: np.array(v) for k, v in extra.items()})
                log(step, problem, level, p_all, label_abstain, margin, p_abs, trained, hint_cost)
            trainer.update_actor(step, batch, mask)
            trainer.dump_rollouts(step, batch, extra)
            trainer.validate_and_save(step)
        trainer.log(step, batch)


def log(step, problem, level, p_commit, label_abstain, margin, p_abs, trained, lam) -> None:
    m = step.metrics
    policy_acc, policy_level = abstain.chain_analytic(problem, level, p_abs, p_commit)
    label_acc, label_level = abstain.chain_analytic(problem, level, label_abstain.astype(float), p_commit)
    m.update({"abstain/hint_cost": lam, "abstain/margin": float(margin.mean()), "abstain/tags_trained": int(trained.sum()),
              "abstain/policy_chain_acc": policy_acc, "abstain/policy_final_level": policy_level,
              "abstain/label_chain_acc": label_acc, "abstain/label_final_level": label_level})
    for L in np.unique(level):
        g = level == L
        m[f"abstain/p_abs_L{L}"] = float(p_abs[g].mean())
        m[f"abstain/label_L{L}"] = float(label_abstain[g].mean())
