"""When abstaining pays, on the hint chain of the self-abstention methods (pure numpy).

A problem is tried at hint level 0, 1, ..., top. Committing at level L scores the attempt's
result; abstaining costs `lam` and moves to L + 1 (at the top it gives up, worth -lam).
The self-abstention RL recipes (verl/recipe/methods/*_v3.py) and the v3 SFT labels
(scripts/build_abstain_sft.py) both label decisions with this rule.
"""
import numpy as np


def shrink(passed, n, prior, strength: float):
    """Pass rate from `passed` of `n`, pulled toward `prior` by `strength` pseudo-samples."""
    return (passed + strength * prior) / (n + strength)


def thresholds(problem, level, q_decide, q_eval, lam: float) -> np.ndarray:
    """Per row, what abstaining is worth: V*(L+1) - lam, with V*(top+1) = 0.

    Rows are attempts, each with a (problem, level) and an estimate of what committing it
    is worth. V*(L) is the mean over the level's rows of acting optimally: commit (worth
    q_eval) when q_decide is at least the threshold, else abstain. Choosing on one estimate
    and valuing on another (a double estimator) keeps V* from being biased up by the max.
    """
    thr = np.zeros(len(level))
    for p in np.unique(problem):
        v_next = 0.0
        for L in range(level.max(), -1, -1):
            g = (problem == p) & (level == L)
            t = v_next - lam
            thr[g] = t
            v_next = float(np.where(q_decide[g] >= t, q_eval[g], t).mean())
    return thr
