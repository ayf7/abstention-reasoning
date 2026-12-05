"""What the self-abstention methods (method_a_self, method_b_abs, method_c_self) share.

A batch holds whole problems: every hint level 0..top of each problem, data.group_size
consecutive rows. A rollout at level L either commits, and its answer is tested
(c in {0, 1}), or writes <abstain>, which hands the problem to level L+1. With a cost
`lam` per hint level, abstaining at L is worth

    Q_abstain(L) = V(L+1) - lam,    V(top+1) = 0  (abstaining at the top level gives up)

where V(L) is the policy's value at level L, estimated from the batch's level-L rollouts:

    V(L) = mean over rollouts of (c if committed else Q_abstain(L)).

The decision is a two-way choice, so its policy gradient is
grad pi(abstain) * (Q_abstain - Q_commit). Sampled, that is grad log pi(abstain) on the
rollouts that abstained, with advantage Q_abstain - Q_commit on the <abstain> tokens:
Q_commit, what committing from the same state scores, is a baseline that does not depend
on the action. Each method estimates its own Q_commit. Solving tokens get c minus their
group's mean c (GRPO without std normalization), so both terms are in units of pass
probability and need no weights. lam follows a hint budget as a Lagrange multiplier.
"""
from collections import defaultdict

import numpy as np
import torch

from verl.workers.rollout.hint_loop import locate

POSITIONS = ("before_think", "mid_think", "after_think")


def check_position(trainer, position: str) -> None:
    """The rollout must abstain where the method does (train_rl sets it from the method config)."""
    configured = trainer.config.actor_rollout_ref.rollout.get("abstain")
    if configured != position:
        raise ValueError(f"rollout abstain position is {configured!r}, the method needs {position!r}")


def answer_open(trainer) -> str:
    """The tag an answer opens with: <answer_1> for composed rollouts (K numbered answers)."""
    rollout = trainer.config.actor_rollout_ref.rollout
    composed = int(rollout.get("subpart_requests", 0) or 0) or int(rollout.get("composed_k", 0) or 0)
    return "<answer_1>" if composed else "<answer>"


def parse(batch, tokenizer, position: str) -> dict:
    """Per rollout: valid length, where its <abstain> tag starts (-1: did not abstain where
    `position` allows), and where its thinking ends (index after </think>, -1 if never closed)."""
    if position not in POSITIONS:
        raise ValueError(f"unknown abstain position {position!r}")
    prompt_len = batch.batch["prompts"].shape[-1]
    lengths = batch.batch["attention_mask"][:, prompt_len:].sum(-1).tolist()
    starts, think_ends, misplaced = [], [], 0
    for ids, n in zip(batch.batch["responses"].tolist(), lengths):
        ids = ids[:n]
        tag, close = locate(tokenizer, ids, "<abstain>"), locate(tokenizer, ids, "</think>")
        at = tag[0] if tag else -1
        if tag:
            allowed = {"before_think": not tokenizer.decode(ids[:tag[0]]).strip(),
                       "mid_think": close is None or tag[0] < close[0],
                       "after_think": close is not None and close[1] <= tag[0]}[position]
            if not allowed:
                at, misplaced = -1, misplaced + 1
        starts.append(at)
        think_ends.append(close[1] if close else -1)
    return {"length": np.array(lengths), "abstain_at": np.array(starts), "think_end": np.array(think_ends),
            "misplaced": misplaced}


def groups(batch) -> tuple[np.ndarray, np.ndarray]:
    """(problem, hint level) of each rollout, checking the batch holds whole problems."""
    problem = np.array([int(x) for x in batch.non_tensor_batch["source_index"]])
    level = np.array([int(x) for x in batch.non_tensor_batch["hint_level"]])
    top = level.max()
    for p in np.unique(problem):
        if set(level[problem == p]) != set(range(top + 1)):
            raise ValueError(f"problem {p} is missing hint levels; set data.group_size to the levels per problem")
    return problem, level


def score(trainer, batch, rows: list[int], texts: list[str]) -> np.ndarray:
    """1.0 where a full response text passes the tests of its row's problem."""
    if not texts:
        return np.zeros(0)
    fn = trainer.reward_fn
    nt = batch.non_tensor_batch
    key = getattr(fn, "reward_fn_key", "data_source")
    ground_truths = [nt["reward_model"][r]["ground_truth"] for r in rows]
    if hasattr(fn, "verify"):
        # Batch reward manager (e.g. LeetCode): one call for every text.
        out = fn.compute_score(data_sources=nt[key][rows], solution_strs=texts, ground_truths=ground_truths,
                               extra_infos=None, uids=None, **getattr(fn, "reward_kwargs", {}))
    else:
        # Per-sample reward manager (math, countdown, ..., composed): the scorer already
        # carries custom_reward_function.reward_kwargs.
        extras = nt.get("extra_info")
        out = [fn.compute_score(data_source=nt[key][r], solution_str=t, ground_truth=gt,
                                extra_info=dict(extras[r]) if extras is not None and extras[r] is not None else {})
               for r, t, gt in zip(rows, texts, ground_truths)]
    return np.array([float(s["correct"]) if isinstance(s, dict) else float(s > 0) for s in out], dtype=float)


def chain(problem, level, abstained, correct, lam: float) -> dict:
    """Q_abstain per rollout, and the chain each problem's policy runs from level 0.

    Returns q_abstain (per rollout), pass_rate (committed pass rate per rollout's group,
    nan when the whole group abstained), and batch means of chain accuracy, final hint
    level and per-level abstain rate.
    """
    top = level.max()
    q_abstain, pass_rate = np.zeros(len(level)), np.full(len(level), np.nan)
    acc, final, abstain_rate = [], [], defaultdict(list)
    for p in np.unique(problem):
        v_next, reach, a_p, l_p = 0.0, 1.0, 0.0, 0.0
        rates = {}
        for L in range(top, -1, -1):
            g = (problem == p) & (level == L)
            qa = v_next - lam
            q_abstain[g] = qa
            commit = g & ~abstained
            if commit.any():
                pass_rate[g] = correct[commit].mean()
            rates[L] = (abstained[g].mean(), correct[commit].mean() if commit.any() else 0.0)
            v_next = np.where(abstained[g], qa, correct[g]).mean()
        for L in range(top + 1):
            a, pc = rates[L]
            abstain_rate[L].append(a)
            a_p += reach * (1 - a) * pc
            l_p += reach * (1 - a) * L + (reach * a * L if L == top else 0.0)
            reach *= a
        acc.append(a_p)
        final.append(l_p)
    return {"q_abstain": q_abstain, "pass_rate": pass_rate, "chain_acc": float(np.mean(acc)),
            "final_level": float(np.mean(final)),
            "abstain_rate": {L: float(np.mean(v)) for L, v in sorted(abstain_rate.items())}}


def advantages(batch, parsed: dict, problem, level, decision: np.ndarray, solving: np.ndarray,
               solving_end: np.ndarray, solving_loss: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Token advantages and the loss mask.

    decision[i]: advantage on rollout i's <abstain> tokens (nan: none). solving[i]: its solving
    reward (nan: no solving gradient), centred on its (problem, level) group's mean and put on
    tokens [0, solving_end[i]). Without solving_loss only the <abstain> tokens are trained.
    """
    mask = batch.batch["response_mask"]
    adv = torch.zeros_like(mask, dtype=torch.float32)
    decision_mask = torch.zeros_like(mask)
    for i, a in enumerate(decision):
        if not np.isnan(a):
            s, n = parsed["abstain_at"][i], parsed["length"][i]
            adv[i, s:n] = float(a)
            decision_mask[i, s:n] = 1
    if solving_loss:
        for p, L in set(zip(problem.tolist(), level.tolist())):
            rows = np.flatnonzero((problem == p) & (level == L) & ~np.isnan(solving))
            if len(rows) < 2:
                continue
            centred = solving[rows] - solving[rows].mean()
            for i, a in zip(rows, centred):
                adv[i, :solving_end[i]] += float(a)
        return adv * mask, mask
    return adv * mask, decision_mask * mask


def update_cost(lam: float, final_level: float, budget: float | None, lr: float) -> float:
    """One dual ascent step on the hint budget: raise the cost when over budget."""
    if budget is None:
        return lam
    return max(0.0, lam + lr * (final_level - budget))


def log(step, stats: dict, lam: float, parsed: dict, decision: np.ndarray) -> None:
    m = step.metrics
    m.update({"abstain/hint_cost": lam, "abstain/chain_acc": stats["chain_acc"],
              "abstain/final_level": stats["final_level"], "abstain/misplaced": parsed["misplaced"],
              "abstain/decisions": int((~np.isnan(decision)).sum())})
    if (~np.isnan(decision)).any():
        m["abstain/decision_adv_mean"] = float(np.nanmean(decision))
    for L, a in stats["abstain_rate"].items():
        m[f"abstain/rate_L{L}"] = a


# ---------- v3: supervised decision against Bellman thresholds (pipeline/core/abstention.py) ----------
#
# v3 estimates what committing is worth independently of what the policy chose (A: every
# rollout is forced to commit; C: k answers are sampled from every rollout's thinking),
# labels each decision by backward induction over the hint chain with a fixed lam, and
# trains the label's tag with weight |margin| next to GRPO on the solving tokens.

def set_response(batch, i: int, ids: list[int], mask: list[int], pad_id: int) -> None:
    """Replace rollout i's response with `ids` (trained where `mask` is 1)."""
    width = batch.batch["responses"].shape[-1]
    if len(ids) > width:
        raise ValueError(f"rewritten response of {len(ids)} tokens exceeds the {width}-token response tensor")
    prompt_len = batch.batch["prompts"].shape[-1]
    resp = torch.full((width,), pad_id, dtype=batch.batch["responses"].dtype)
    resp[:len(ids)] = torch.tensor(ids)
    attn, train = torch.zeros(width, dtype=batch.batch["attention_mask"].dtype), torch.zeros_like(batch.batch["response_mask"][i])
    attn[:len(ids)] = 1
    train[:len(mask)] = torch.tensor(mask, dtype=train.dtype)
    batch.batch["responses"][i] = resp
    batch.batch["input_ids"][i, prompt_len:] = resp
    batch.batch["attention_mask"][i, prompt_len:] = attn
    batch.batch["response_mask"][i] = train
    if "document_mask" in batch.batch.keys():
        batch.batch["document_mask"][i, prompt_len:] = train


def span_log_prob(batch, spans: list[tuple[int, int] | None]) -> np.ndarray:
    """Per rollout, the summed old log prob of its response tokens [s, e) (nan: no span)."""
    lp = batch.batch["old_log_probs"]
    return np.array([lp[i, sp[0]:sp[1]].sum().item() if sp else np.nan for i, sp in enumerate(spans)])


def chain_analytic(problem, level, p_abs: np.ndarray, p_commit: np.ndarray) -> tuple[float, float]:
    """Mean (chain accuracy, final hint level) of a policy that, from a state drawn uniformly
    from the cell's rollouts, abstains with probability p_abs and otherwise passes with
    probability p_commit (both per rollout). The top level always commits."""
    top, acc, final = level.max(), [], []
    for p in np.unique(problem):
        reach, a_p, l_p = 1.0, 0.0, 0.0
        for L in range(top + 1):
            g = (problem == p) & (level == L)
            a = np.zeros(g.sum()) if L == top else p_abs[g]
            a_p += reach * float(np.mean((1 - a) * p_commit[g]))
            l_p += reach * (1 - float(a.mean())) * L
            reach *= float(a.mean())
        acc.append(a_p)
        final.append(l_p)
    return float(np.mean(acc)), float(np.mean(final))


def tag_advantages(batch, spans, weight: np.ndarray, label_log_prob: np.ndarray, hinge: float,
                   adv: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Put `weight` on each rollout's tag span (trained), unless the policy already puts
    more than `hinge` probability on it. Returns which rollouts were trained."""
    active = np.array([sp is not None and w > 0 and lp < np.log(hinge)
                       for sp, w, lp in zip(spans, weight, label_log_prob)])
    for i in np.flatnonzero(active):
        s, e = spans[i]
        adv[i, s:e] = float(weight[i])
        mask[i, s:e] = 1
    return active
