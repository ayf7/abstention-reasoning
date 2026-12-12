"""Per-level abstention metrics of self-abstention evals against a reference model that cannot abstain.

    python scripts/analysis/abstain_eval.py REFERENCE.json METHOD=EVAL.json[,FORCED.json] ... [--hint-cost LAM] [--task TASK]

Each EVAL.json is a multi-sample `evaluate` result on all hint levels. Per level:
- abstain:    share of samples that wrote <abstain>
- misplaced:  share that wrote it somewhere the method does not abstain
- pass:       share of samples that passed (an abstention never passes)
- pass|ans:   pass rate among samples that did not abstain
- ref pass:   the reference model's pass rate on the same (problem, level)
- ref|abs, ref|ans: the reference pass rate averaged over abstained / answered samples.
  Abstaining where the problem is hard puts ref|abs well below ref|ans.

Then the hint chain each problem runs from level 0 (abstaining moves to the next level; at
the top it gives up), in expectation over the samples: chain accuracy and mean final level.
It is compared with the reference committing at a fixed level k, and with mixing its k=0
and k=5 policies to reach the same mean level (the best level-only policy, as pass rate
is convex in the level).

With FORCED.json, the same model evaluated with every response forced to commit (method_a_self:
"<think>\n" as the assistant prefix), its own pass rate per (problem, level) is known, and so
is the decision it should have made: the v3 hint-chain label at cost LAM (pipeline/core/
abstention.py, as in training). Reported: how often the free run's decisions match the labels
(per level and margin-weighted), the chain that following the labels would reach, and the
model's own fixed-level curve and L0/L5 mixture, the fair bar for its chain accuracy.
"""

import argparse
from collections import defaultdict

import numpy as np

from pipeline.core.abstention import shrink, thresholds
from pipeline.core.io import load_json
from pipeline.core.method import Method

ABSTAIN = "<abstain>"


def position(generation: str, tag: str = ABSTAIN) -> str | None:
    """Where the first abstain tag (the method's abstain_tag, default <abstain>) sits, or None."""
    i = generation.find(tag)
    if i < 0:
        return None
    if not generation[:i].strip():
        return "before_think"
    return "after_think" if "</think>" in generation[:i] else "mid_think"


def pass_rates(path: str) -> dict[tuple, float]:
    return {(d["source_index"], d["hint_level"]): d["n_correct"] / d["n_samples"]
            for d in load_json(path)["details"]}


def report(method: str, path: str, ref: dict[tuple, float], task: str = "leetcode") -> None:
    config = Method.load(method, task)
    allowed, tag = config.abstain, config.abstain_tag
    rows = defaultdict(lambda: defaultdict(float))
    for d in load_json(path)["details"]:
        r, p = rows[d["hint_level"]], ref[d["source_index"], d["hint_level"]]
        for s in d["samples"]:
            pos = position(s["generation"], tag)
            key = "abs" if pos else "ans"
            r["n"] += 1
            r[key] += 1
            r[f"ref_{key}"] += p
            r["misplaced"] += pos not in (None, allowed)
            r["pass"] += s["correct"]
            r["pass_ans"] += s["correct"] and not pos
            r["ref"] += p
    print(f"\n{method} ({allowed})")
    print(f"{'level':>5} {'abstain':>8} {'misplaced':>9} {'pass':>6} {'pass|ans':>8} {'ref pass':>8} {'ref|abs':>7} {'ref|ans':>7}")
    for level in sorted(rows):
        r = rows[level]
        def div(a, b, r=r):
            return f"{r[a] / r[b]:.3f}" if r[b] else "-"
        print(f"{level:>5} {r['abs'] / r['n']:>8.3f} {r['misplaced'] / r['n']:>9.3f} {div('pass', 'n'):>6} "
              f"{div('pass_ans', 'ans'):>8} {div('ref', 'n'):>8} {div('ref_abs', 'abs'):>7} {div('ref_ans', 'ans'):>7}")


def chain(path: str, ref: dict[tuple, float], tag: str = ABSTAIN) -> None:
    cells = defaultdict(dict)  # problem -> level -> (abstain rate, pass rate over all samples)
    for d in load_json(path)["details"]:
        n = len(d["samples"])
        cells[d["source_index"]][d["hint_level"]] = (sum(position(s["generation"], tag) is not None for s in d["samples"]) / n,
                                                     sum(s["correct"] for s in d["samples"]) / n)
    top = max(max(levels) for levels in cells.values())
    acc, final = [], []
    for levels in cells.values():
        reach, a_p, l_p = 1.0, 0.0, 0.0
        for L in range(top + 1):
            a, p = levels[L]
            a_p += reach * p
            l_p += reach * ((1 - a) * L + (a * L if L == top else 0.0))
            reach *= a
        acc.append(a_p)
        final.append(l_p)
    acc, final = sum(acc) / len(acc), sum(final) / len(final)
    problems = list(cells)
    fixed = [sum(ref[p, k] for p in problems) / len(problems) for k in range(top + 1)]
    mix = fixed[0] + min(final, top) / top * (fixed[top] - fixed[0])
    print(f"chain: accuracy {acc:.3f} at mean final level {final:.2f}; k0/k{top} mixture at that level {mix:.3f}")
    print("reference at fixed level k: " + "  ".join(f"k{k} {v:.3f}" for k, v in enumerate(fixed)))


def decisions(path: str, forced: str, lam: float, strength: float = 2.0, tag: str = ABSTAIN) -> None:
    abstain = {(d["source_index"], d["hint_level"]): sum(position(s["generation"], tag) is not None for s in d["samples"])
               / len(d["samples"]) for d in load_json(path)["details"]}
    passed = {(d["source_index"], d["hint_level"]): np.array([s["correct"] for s in d["samples"]], dtype=float)
              for d in load_json(forced)["details"]}
    keys = sorted(passed)
    problem, level = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    level_mean = {L: np.mean([passed[k].mean() for k in keys if k[1] == L]) for L in np.unique(level)}
    rate = lambda p, L: shrink(p.sum(), len(p), level_mean[L], strength)
    p_all = np.array([rate(passed[k], k[1]) for k in keys])
    half = lambda k, i: passed[k][:len(passed[k]) // 2] if i == 0 else passed[k][len(passed[k]) // 2:]
    p_a, p_b = (np.array([rate(half(k, i), k[1]) for k in keys]) for i in (0, 1))
    thr = thresholds(problem, level, p_a, p_b, lam)
    label, margin = p_all < thr, np.abs(p_all - thr)
    a = np.array([abstain[k] for k in keys])
    agree = np.where(label, a, 1 - a)
    top = level.max()
    print(f"decisions vs hint-chain labels from the forced run (lam {lam}):")
    print("level  label_abstain  free_abstain  agreement")
    for L in range(top):
        g = level == L
        print(f"{L:>5}  {label[g].mean():>13.3f}  {a[g].mean():>12.3f}  {agree[g].mean():>9.3f}")
    g = level < top
    print(f"agreement {agree[g].mean():.3f}, margin-weighted {np.average(agree[g], weights=margin[g]):.3f}")
    raw = np.array([passed[k].mean() for k in keys])
    follow = {"labels": label.astype(float), "never abstain": np.zeros(len(keys))}
    for name, pa in follow.items():
        acc, lvl = [], []
        for p in np.unique(problem):
            reach, ap, lp = 1.0, 0.0, 0.0
            for L in range(top + 1):
                i = np.flatnonzero((problem == p) & (level == L))[0]
                ab = 0.0 if L == top else pa[i]
                ap += reach * (1 - ab) * raw[i]
                lp += reach * (1 - ab) * L
                reach *= ab
            acc.append(ap)
            lvl.append(lp)
        print(f"chain following {name}: accuracy {np.mean(acc):.3f} at mean final level {np.mean(lvl):.2f}")
    fixed = [raw[level == k].mean() for k in range(top + 1)]
    print("own (forced) at fixed level k: " + "  ".join(f"k{k} {v:.3f}" for k, v in enumerate(fixed)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference")
    ap.add_argument("runs", nargs="+", help="METHOD=EVAL.json, or METHOD=EVAL.json,FORCED.json")
    ap.add_argument("--hint-cost", type=float, default=0.11)
    ap.add_argument("--task", default="leetcode", help="task whose method configs to read")
    args = ap.parse_args()
    ref = pass_rates(args.reference)
    for arg in args.runs:
        method, paths = arg.split("=", 1)
        path, _, forced = paths.partition(",")
        tag = Method.load(method, args.task).abstain_tag
        report(method, path, ref, args.task)
        chain(path, ref, tag)
        if forced:
            decisions(path, forced, args.hint_cost, tag=tag)


if __name__ == "__main__":
    main()
