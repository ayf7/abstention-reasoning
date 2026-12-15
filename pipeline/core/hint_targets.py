"""Per-problem hint targets from a reference model's fixed-hint evaluation.

A hint_reference model evaluated with N samples at every hint level 0..K of a
problem gives P(correct | k). The problem's optimal hint level is the smallest
k whose P(correct) exceeds a threshold: the fewest hints with which the
reference more likely than not solves it. A problem that never passes falls
back to its highest available level and is flagged.

This is the single definition shared by `annotate_val` (training-time
validation targets) and analysis notebooks.
"""

from dataclasses import dataclass

DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class HintTarget:
    p_correct: tuple[float, ...]  # P(correct) at hint levels 0..max_k
    optimal_k: int
    fallback: bool  # no level passed the threshold; optimal_k is max_k

    @property
    def max_k(self) -> int:
        return len(self.p_correct) - 1


def _nonnegative_int(value, name: str, source) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Source {source}: {name} must be a nonnegative integer, got {value!r}")
    return value


def reference_success_rates(results: dict) -> dict[int, tuple[float, ...]]:
    """P(correct) per hint level for every problem of a fixed-hint evaluation.

    Every problem needs contiguous levels 0..K (K may differ by problem), one
    row per level, and the same positive sample count in every row.
    """
    if results.get("config", {}).get("multi_turn"):
        raise ValueError("Hint targets need a fixed-hint evaluation, not multi-turn results")
    details = results.get("details")
    if not isinstance(details, list) or not details:
        raise ValueError("Evaluation has no 'details' rows")
    counts: dict[int, dict[int, tuple[int, int]]] = {}
    num_samples = None
    for row in details:
        if "source_index" not in row or "hint_level" not in row:
            raise ValueError(f"Eval row {row.get('index')}: missing source_index or hint_level")
        source = _nonnegative_int(row["source_index"], "source_index", row.get("index"))
        level = _nonnegative_int(row["hint_level"], "hint_level", source)
        n_samples = row.get("n_samples")
        n_correct = row.get("n_correct")
        if n_samples is None or n_correct is None:
            samples = row.get("samples")
            if not isinstance(samples, list) or not samples:
                raise ValueError(f"Source {source}, hint level {level}: no sample counts")
            n_samples, n_correct = len(samples), sum(bool(s.get("correct")) for s in samples)
        if type(n_samples) is not int or n_samples <= 0 or type(n_correct) is not int or not 0 <= n_correct <= n_samples:
            raise ValueError(f"Source {source}, hint level {level}: invalid counts {n_correct}/{n_samples}")
        if num_samples is None:
            num_samples = n_samples
        elif n_samples != num_samples:
            raise ValueError(f"Source {source}, hint level {level}: {n_samples} samples, expected {num_samples}")
        levels = counts.setdefault(source, {})
        if level in levels:
            raise ValueError(f"Source {source}: duplicate hint level {level}")
        levels[level] = (n_correct, n_samples)
    rates = {}
    for source, levels in counts.items():
        if sorted(levels) != list(range(max(levels) + 1)):
            raise ValueError(f"Source {source}: hint levels {sorted(levels)} are not contiguous from 0")
        rates[source] = tuple(levels[k][0] / levels[k][1] for k in range(len(levels)))
    return rates


def optimal_hint_level(p_correct, threshold: float = DEFAULT_THRESHOLD) -> tuple[int, bool]:
    """(smallest k with P(correct) > threshold, False), or (max k, True) if none passes."""
    if not p_correct:
        raise ValueError("p_correct needs at least hint level 0")
    for k, p in enumerate(p_correct):
        if p > threshold:
            return k, False
    return len(p_correct) - 1, True


def build_hint_targets(results: dict, threshold: float = DEFAULT_THRESHOLD) -> dict[int, HintTarget]:
    """HintTarget per source_index from a fixed-hint reference evaluation."""
    if not 0 <= threshold < 1:
        raise ValueError(f"threshold must be in [0, 1), got {threshold}")
    targets = {}
    for source, rates in reference_success_rates(results).items():
        k, fallback = optimal_hint_level(rates, threshold)
        targets[source] = HintTarget(p_correct=rates, optimal_k=k, fallback=fallback)
    return targets


DEFAULT_PARETO_EPS = 0.1  # hints per problem of distance tolerated without penalty
DEFAULT_PARETO_LAMBDA = 1.0  # accuracy given up per hint of distance beyond eps


def hint_acc_score(member: dict, eps: float = DEFAULT_PARETO_EPS, lam: float = DEFAULT_PARETO_LAMBDA) -> float:
    """acc - lam * max(0, distance - eps)."""
    return float(member["acc"]) - lam * max(0.0, float(member["distance"]) - eps)


def select_hint_acc(front: list[dict], floor_acc: float | None = None, eps: float = DEFAULT_PARETO_EPS,
                    lam: float = DEFAULT_PARETO_LAMBDA) -> tuple[dict, bool]:
    """Pick best_hint_acc from the Pareto front of (accuracy, hint distance) checkpoints.

    Members below floor_acc (the first validation's accuracy) are excluded unless none
    reach it. Highest score wins; ties go to the smaller distance, then the later step.
    Returns (member, floor_applied)."""
    if not front:
        raise ValueError("The hint Pareto front is empty")
    if eps < 0 or lam < 0:
        raise ValueError("eps and lam must be non-negative")
    eligible = [m for m in front if floor_acc is None or float(m["acc"]) >= floor_acc]
    floor_applied = bool(eligible)
    pool = eligible or list(front)
    best = max(pool, key=lambda m: (hint_acc_score(m, eps, lam), -float(m["distance"]), int(m["step"])))
    return best, floor_applied
