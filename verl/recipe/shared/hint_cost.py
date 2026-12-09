"""Hint cost shared by recipes that load it by path (leetcode).

Same function as hint_cost in recipe/math/reward_function.py and
recipe/countdown/reward_function.py, which keep their own copies. Keep in step.
"""


def hint_cost(hints_used: int, hint_penalty: float, shape: str = "linear",
              alpha: float = 1.0, base: float = 0.0) -> float:
    """Fraction of the base score forfeited for using ``hints_used`` hints.

    ``linear``     charges alpha*hint_penalty per hint.
    ``quadratic``  charges alpha*hint_penalty*k for the k-th hint, so with the
                   default hint_penalty=0.1 the marginal costs run
                   -0.1a, -0.2a, -0.3a, -0.4a, -0.5a and the cumulative cost is
                   alpha*hint_penalty*k(k+1)/2.

    alpha is the sweep knob; it scales both shapes and defaults to 1.0, so a
    linear run with alpha unset scores exactly as it did before.

    base is a fixed cost added whenever at least one hint was used (not scaled
    by alpha), so the first hint is never nearly free. Defaults to 0.0.

    The cost is not clamped here; the caller clamps the final score at 0. With
    every problem carrying 5 hints, quadratic at hint_penalty=0.1 goes
    degenerate at alpha >= 0.6, where a *correct* full-ladder answer scores at
    or below the format_score paid for a *wrong* one.
    """
    if hints_used <= 0:
        return 0.0
    if shape == "linear":
        return base + alpha * hint_penalty * hints_used
    if shape == "quadratic":
        return base + alpha * hint_penalty * hints_used * (hints_used + 1) / 2
    raise ValueError(f"unknown hint_penalty_shape {shape!r}; expected linear or quadratic")
