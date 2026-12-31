"""Reward function for the leetcode task (verl `batch` reward manager).

A response whose tag structure is malformed scores 0.0, as in the math and
countdown recipes: the standard grammar, or with nested_request the inline-request
grammar (verl/recipe/shared/nested_grammar.py). A truncated response (no </think>)
fails the grammar. A malformed response is not sent to the verifier.

Otherwise 1.0 iff the verifier service returns PASS (all tests correct and CPU time
within the gold-calibrated gate). A finished, wrong attempt earns format_score:
code in <answer>...</answer> that compiles, and a verdict of WRONG_ANSWER,
RUNTIME_ERROR, TIMEOUT or TOO_SLOW. Everything else is 0.0: no answer, code that
does not compile, and INFRA_ERROR. `malformed` is reported for a grammar failure
or a missing answer, as in math and countdown.

With rollout answer forcing, a rollout whose answer was forced loses
forced_penalty from whatever it scored (so a forced failure can go negative).

method_c's verifier rows carry a 0/1 label instead of tests: 1.0 for the
right label, format_score for the wrong one, 0.0 for no label.

sys_2_continue (compute_score_hint) asks for hints inline and is scored against the
nested grammar: a pass loses hint_cost of the hints used (linear or quadratic
hint_penalty_shape, hint_penalty_alpha, hint_penalty_base), and every request made
after the hints ran out costs exhausted_penalty (more than max_exhausted_requests
of them scores 0.0), as in the math recipe.

The self-abstention methods (compute_score_abstain) may write <abstain> instead of
answering: abstain_score where the method abstains, 0.0 elsewhere
(verl/recipe/shared/abstain_reward.py).

The whole step's responses go to the service in one call. The service
address comes from $VERIFIER_SOCKET, which `train_rl` sets after starting
the service.
"""

import importlib.util
import re
from pathlib import Path

from pipeline.tasks.leetcode.task import extract_code, is_label, predicted_label, verify_batch
from pipeline.tasks.leetcode.verifier.verifier import (
    INFRA_ERROR,
    MALFORMED,
    PASS,
    RUNTIME_ERROR,
    TIMEOUT,
    TOO_SLOW,
    WRONG_ANSWER,
)

ATTEMPT_VERDICTS = {WRONG_ANSWER, RUNTIME_ERROR, TIMEOUT, TOO_SLOW}
# Load-stage errors the sandbox reports by exception name when compile() fails.
SYNTAX_ERRORS = {"SyntaxError", "IndentationError", "TabError"}
# What the rollout loop answers once the hints are used up (verl/verl/workers/rollout/hint_loop.py).
NO_MORE_HINTS = "No more hints available."

# The inline-request grammar, shared with the SFT filter. Loaded by path: recipes are standalone files.
_GRAMMAR_SPEC = importlib.util.spec_from_file_location(
    "nested_grammar", Path(__file__).resolve().parents[1] / "shared" / "nested_grammar.py"
)
_grammar = importlib.util.module_from_spec(_GRAMMAR_SPEC)
_GRAMMAR_SPEC.loader.exec_module(_grammar)

_ABSTAIN_SPEC = importlib.util.spec_from_file_location(
    "abstain_reward", Path(__file__).resolve().parents[1] / "shared" / "abstain_reward.py"
)
_abstain = importlib.util.module_from_spec(_ABSTAIN_SPEC)
_ABSTAIN_SPEC.loader.exec_module(_abstain)

_HINT_COST_SPEC = importlib.util.spec_from_file_location(
    "hint_cost", Path(__file__).resolve().parents[1] / "shared" / "hint_cost.py"
)
_hint_cost = importlib.util.module_from_spec(_HINT_COST_SPEC)
_HINT_COST_SPEC.loader.exec_module(_hint_cost)


def compute_score(
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos=None,
    uids=None,
    format_score=0.1,
    forced=None,
    forced_penalty=0.0,
    nested_request=False,
    **kwargs,
):
    validator = _grammar.has_malformed_structure_nested if nested_request else _grammar.has_malformed_structure
    malformed = [validator(s) for s in solution_strs]
    if all(is_label(gt) for gt in ground_truths):
        return [_label_score(s, gt["correct"], format_score, bad)
                for s, gt, bad in zip(solution_strs, ground_truths, malformed)]
    results = verify_batch(list(ground_truths), [None if bad else extract_code(s)
                                                 for s, bad in zip(solution_strs, malformed)])
    scores = []
    forced = [0.0] * len(solution_strs) if forced is None else [float(f) for f in forced]
    for s, r, f in zip(solution_strs, results, forced):
        truncated = "</think>" not in s
        attempted = r["verdict"] in ATTEMPT_VERDICTS and r.get("error") not in SYNTAX_ERRORS
        correct = r["verdict"] == PASS
        scores.append(
            {
                "score": (1.0 if correct else (format_score if attempted else 0.0)) - forced_penalty * f,
                "correct": float(correct),
                "attempted": float(attempted),
                "forced": f,
                "truncated": float(truncated),
                "malformed": float(r["verdict"] == MALFORMED),
                "too_slow": float(r["verdict"] == TOO_SLOW),
                "infra_error": float(r["verdict"] == INFRA_ERROR),
            }
        )
    return scores


def compute_score_abstain(
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos=None,
    uids=None,
    abstain_position_allowed="after_think",
    abstain_score=0.5,
    format_score=0.1,
    forced=None,
    forced_penalty=0.0,
    abstain_tag=_abstain.ABSTAIN_TAG,
    **kwargs,
):
    """compute_score, plus abstain_score for a response that writes <abstain> (abstain_tag) where
    the method abstains (abstain_position_allowed). Abstaining is not charged forced_penalty: a rollout
    whose thinking ran out and then abstained (method_c_self) did not answer. An <abstain>
    anywhere else scores as the answer it is not: 0."""
    texts = [_abstain.base_response(s, abstain_position_allowed, abstain_tag) for s in solution_strs]
    scores = compute_score(
        data_sources,
        texts,
        ground_truths,
        extra_infos,
        uids,
        format_score=format_score,
        forced=forced,
        forced_penalty=forced_penalty,
    )
    for sc, s in zip(scores, solution_strs):
        _abstain.apply_abstain(sc, s, abstain_position_allowed, abstain_score, abstain_tag)
        sc["correct"] = float(sc["correct"])
    return scores


def compute_score_hint(
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos=None,
    uids=None,
    format_score=0.1,
    hint_penalty=0.1,
    hint_penalty_shape="linear",
    hint_penalty_alpha=1.0,
    hint_penalty_base=0.0,
    exhausted_penalty=0.0,
    max_exhausted_requests=None,
    **kwargs,
):
    """A pass scores 1 - hint_cost(hints used) (shape/alpha/base as in the math recipe),
    clamped at 0; anything else keeps its compute_score score. Then exhausted requests are
    charged as in math. num_hints counts every request served, exhausted ones included, as
    in the math and countdown recipes and in evaluation."""
    kwargs["nested_request"] = True
    scores = compute_score(data_sources, solution_strs, ground_truths, extra_infos, uids, format_score, **kwargs)
    for s, sc in zip(solution_strs, scores):
        responses = [r.strip() for r in re.findall(r"<response>(.*?)</response>", s, re.DOTALL)]
        exhausted = responses.count(NO_MORE_HINTS)
        used = len(responses) - exhausted
        cost = _hint_cost.hint_cost(used, hint_penalty, hint_penalty_shape, hint_penalty_alpha, hint_penalty_base)
        score = max(sc["score"] * (1 - cost), 0.0) if sc["correct"] else sc["score"]
        if max_exhausted_requests is not None and exhausted > max_exhausted_requests:
            score = 0.0
        sc.update(
            score=max(score - exhausted_penalty * exhausted, 0.0),
            score_wo_hint_penalty=sc["score"],
            num_hints=float(len(responses)),
            num_exhausted=float(exhausted),
        )
    return scores


def _label_score(solution_str, label, format_score, malformed):
    pred = None if malformed else predicted_label(solution_str)
    correct = pred == label
    return {
        "score": 1.0 if correct else (format_score if pred is not None else 0.0),
        "correct": float(correct),
        "attempted": float(pred is not None),
        "truncated": float("</think>" not in solution_str),
        "malformed": float(pred is None),
        "predicted_1": float(pred == 1),
    }
