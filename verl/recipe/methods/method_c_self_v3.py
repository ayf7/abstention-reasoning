"""method_c_self v3: the after-thinking decision is supervised against Bellman thresholds.

The rollout samples `abstain_branches` answers from every rollout's thinking (opening
<answer> after its </think>), so each rollout has a commit value p (their pass rate)
whatever it wrote. A rollout that ran out of thinking budget has </think> closed for it
and then chooses too. Backward induction over the problem's levels with a fixed cost
`hint_cost` per level labels each rollout: abstain when p is below V*(L+1) - lam (see
pipeline/core/abstention.py). Each rollout is rewritten, if needed, to end with its label:

- label abstain: thinking + `<abstain>`; its thinking is trained on p, as if it had answered;
- label answer:  its own answer, or, if it abstained, its thinking + the first branch answer.

The label's tag gets advantage tag_coef * |margin| (one update per batch, so the PPO ratio
is 1 and that is a weighted log-likelihood term), unless the policy already gives it more
than `tag_hinge` probability. The other tokens get GRPO: the rollout's reward (its answer's
result, or p when it abstains) minus the cell mean. Validation decodes freely.
"""
import numpy as np
import torch

from pipeline.core.abstention import shrink, thresholds
from recipe.methods.utils import abstain
from recipe.methods.utils.registry import register_rl_method
from verl.workers.rollout.hint_loop import AFTER_THINK, locate, reopen


@register_rl_method("method_c_self_v3")
def method_c_self_v3(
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
    abstain_branches: int = 4,  # answers sampled from every rollout's thinking
    reward_function: str = "compute_score",
    hint_cost: float = 0.11,  # lam, fixed
    prior_strength: float = 1.0,  # pseudo-samples pulling a rollout's p toward its cell's mean
    tag_coef: float = 0.1,  # at 1.0 a 2-step smoke moved p(abstain) 0.15 -> 0.44 in one step
    tag_hinge: float = 0.9,
):
    abstain.check_position(trainer, "after_think")
    tok = trainer.tokenizer
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    for step in trainer.steps():
        with step.timer("step"):
            batch = trainer.generate(step, n=n_samples)
            scores, extra = trainer.reward(step, batch)
            with step.timer("adv"):
                parsed = abstain.parse(batch, tok, "after_think")
                problem, level = abstain.groups(batch)
                correct = np.array(extra["correct"], dtype=float)
                abstained = parsed["abstain_at"] >= 0
                cells = [np.flatnonzero((problem == p) & (level == L))
                         for p, L in set(zip(problem.tolist(), level.tolist()))]

                # Commit value per rollout from its branch answers; halves for the double estimator.
                branches = batch.non_tensor_batch["abstain_branches"]
                rows = [i for i in range(len(level)) for _ in branches[i]]
                passed = abstain.score(trainer, batch, rows, [t for b in branches for t in b])
                has = np.array([len(b) > 0 for b in branches])
                k_pass, k_a, k_b = (np.zeros(len(level)) for _ in range(3))
                at = 0
                for i, b in enumerate(branches):
                    r = passed[at:at + len(b)]
                    at += len(b)
                    if len(b):
                        k_pass[i], k_a[i], k_b[i] = r.sum(), r[:len(b) // 2].mean(), r[len(b) // 2:].mean()
                # No closed thinking, no branches: its own (failed) result is all there is.
                k_a[~has], k_b[~has] = correct[~has], correct[~has]
                q = np.where(has, 0.0, correct)
                for g in cells:
                    prior = np.mean(np.where(has[g], k_pass[g] / np.maximum(1, [len(branches[i]) for i in g]), correct[g]))
                    for i in g[has[g]]:
                        q[i] = shrink(k_pass[i], len(branches[i]), prior, prior_strength)
                thr = thresholds(problem, level, k_a, k_b, hint_cost)
                label_abstain, margin = (q < thr) & has, np.abs(q - thr)

                # Rewrite each rollout to end with its label; find the label's tag.
                resp = batch.batch["responses"]
                masks = batch.batch["response_mask"]
                reward, spans, solving_end = correct.copy(), [None] * len(level), parsed["length"].copy()
                for i in np.flatnonzero(has):
                    ids = resp[i, :parsed["length"][i]].tolist()
                    tag = "<abstain>" if label_abstain[i] else abstain.answer_open(trainer)
                    if label_abstain[i] != abstained[i]:
                        # New ending, tokenized from the token where </think> starts (see reopen).
                        if label_abstain[i]:
                            new, s = reopen(tok, ids, "</think>", AFTER_THINK + "<abstain>")
                        else:
                            s = locate(tok, ids, "</think>")[0]
                            new = ids[:s] + encode(branches[i][0][len(tok.decode(ids[:s])):])
                            reward[i] = passed[rows.index(i)]
                        if len(new) > resp.shape[-1]:
                            continue  # does not fit the response tensor: no tag, solving as sampled
                        old_mask = masks[i, :len(ids)].tolist()
                        ts = s + locate(tok, new[s:], tag)[0]
                        closing = min(old_mask[s:parsed["think_end"][i]] or [1])  # 0 if </think> was forced
                        abstain.set_response(batch, i, new, old_mask[:s] + [closing] * (ts - s) + [1] * (len(new) - ts),
                                             tok.pad_token_id)
                        ids = new
                    after = locate(tok, ids, "</think>")[1]  # the tag is the one after the thinking
                    found = locate(tok, ids[after:], tag)
                    found = (after + found[0], after + found[1]) if found else None
                    spans[i] = found
                    if found is None:
                        continue
                    if label_abstain[i]:
                        reward[i], solving_end[i] = q[i], found[0]
                    else:
                        solving_end[i] = len(ids)
                extra["rewritten"] = (has & (label_abstain != abstained)).tolist()

            batch = trainer.old_log_prob(step, batch)
            batch = trainer.ref_log_prob(step, batch)
            with step.timer("adv"):
                mask = batch.batch["response_mask"].clone()
                adv = torch.zeros_like(mask, dtype=torch.float32)
                for g in cells:
                    if len(g) > 1:
                        for i, a in zip(g, reward[g] - reward[g].mean()):
                            adv[i, :solving_end[i]] = float(a)
                adv *= mask
                for i, sp in enumerate(spans):
                    if sp:
                        adv[i, sp[0]:sp[1]] = 0.0
                        mask[i, sp[0]:sp[1]] = 0
                label_lp = abstain.span_log_prob(batch, spans)
                step.metrics["abstain/p_label"] = float(np.nanmean(np.exp(label_lp)))
                trained = abstain.tag_advantages(batch, spans, tag_coef * margin, label_lp, tag_hinge, adv, mask)
                batch.batch["token_level_scores"] = batch.batch["token_level_rewards"] = scores
                batch.batch["advantages"] = batch.batch["returns"] = adv
                batch.non_tensor_batch.update({k: np.array(v) for k, v in extra.items()})
                log(step, problem, level, q, abstained, label_abstain, margin, has, trained, passed, hint_cost)
            trainer.update_actor(step, batch, mask)
            trainer.dump_rollouts(step, batch, extra)
            trainer.validate_and_save(step)
        trainer.log(step, batch)


def log(step, problem, level, q, abstained, label_abstain, margin, has, trained, passed, lam) -> None:
    m = step.metrics
    label_acc, label_level = abstain.chain_analytic(problem, level, label_abstain.astype(float), q)
    m.update({"abstain/hint_cost": lam, "abstain/margin": float(margin[has].mean()) if has.any() else 0.0,
              "abstain/tags_trained": int(trained.sum()), "abstain/branch_pass": float(passed.mean()) if len(passed) else 0.0,
              "abstain/label_chain_acc": label_acc, "abstain/label_final_level": label_level,
              "abstain/agree": float((label_abstain == abstained)[has].mean()) if has.any() else 0.0})
    for L in np.unique(level):
        g = level == L
        m[f"abstain/rate_L{L}"] = float(abstained[g].mean())
        m[f"abstain/label_L{L}"] = float(label_abstain[g].mean())
        if abstained[g].any() and (~abstained[g]).any():
            m[f"abstain/q_abstained_L{L}"] = float(q[g & abstained].mean())
            m[f"abstain/q_answered_L{L}"] = float(q[g & ~abstained].mean())
