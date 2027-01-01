"""Task-agnostic abstention reward: any per-sample scorer, plus a score for <abstain>.

The self-abstention methods (verl/recipe/methods/) may write <abstain> instead of
answering. Where that is allowed depends on the method (abstain_position_allowed):
before thinking, while thinking, or after </think>. An allowed <abstain> scores
abstain_score; one anywhere else scores 0; everything else is scored by the base
scorer, which may itself be a wrapper (e.g. composed_reward for composed methods).
The tag is <abstain> unless abstain_tag says otherwise (sys_2_rollback: <request></request>).

The base scorer is always called, even for abstained responses, so every result
carries the same keys (verl requires a fixed key set per batch); only the fields
below are overwritten.

    abstain_base_path / abstain_base_name   the scorer being wrapped
    remaining kwargs                        forwarded to it unchanged

Composed methods chain through composed_reward: abstain_base_path is then
composed_reward.py, whose own base is given by base_reward_path, and the scorer
name asked for here becomes its base_reward_name.

`compute_score_abstain` adds the abstain branch. Any other attribute of this module
(compute_score, compute_score_hint, ...) is the base file's function of that name
with the base kwargs stripped, so a registered RL method whose reward_function is
plain compute_score can run against this path too. train_rl routes per-sample
tasks here for registered methods; batch tasks (LeetCode) have their own
compute_score_abstain built on the same helpers.

Loaded by path (custom_reward_function.path), so it imports nothing from the
pipeline package.
"""

import importlib.util
import re
from pathlib import Path

ABSTAIN_TAG = "<abstain>"
# Composed abstention that names a subpart (sys_1_joint_composed): the response is only
# <request>i</request>, asking for subpart i's solution. This marker is the method's
# abstain_tag; the real tag carries a number. The subpart must exist and must not be
# solved in the prompt already (ground_truth num_subparts / hinted_subparts).
SUBPART_ABSTAIN_TAG = "<request>i</request>"
_SUBPART_ABSTAIN = re.compile(r"\s*<request>(\d+)</request>\s*")

# Which abstain_position values each method's abstain_position_allowed accepts.
# The response excludes the assistant prefix, which opens <think> for mid_think and
# after_think methods, so at_start counts as mid-think for those.
ALLOWED = {
    "before_think": {"at_start"},
    "mid_think": {"at_start", "mid_think"},
    "after_think": {"after_think"},
}

_BASE_CACHE: dict = {}


def abstain_position(response: str, tag: str = ABSTAIN_TAG) -> str | None:
    """Where the response's first `tag` sits: at_start, mid_think or after_think (None: none)."""
    i = response.find("<request>" if tag == SUBPART_ABSTAIN_TAG else tag)
    if i < 0:
        return None
    head = response[:i]
    if not head.strip():
        return "at_start"
    return "after_think" if "</think>" in head else "mid_think"


def base_response(response: str, position: str, tag: str) -> str:
    """The sys_1_joint response opens its own thinking; base scorers assume it is already open."""
    if position == "before_think" and tag in ("<request></request>", SUBPART_ABSTAIN_TAG):
        return response.lstrip().removeprefix("<think>")
    return response


def requested_subpart(response: str, num_subparts: int, hinted_subparts) -> int:
    """The subpart a whole-response <request>i</request> validly asks for, else 0."""
    match = _SUBPART_ABSTAIN.fullmatch(response)
    if match is None:
        return 0
    i = int(match.group(1))
    return i if 1 <= i <= int(num_subparts) and i not in {int(h) for h in hinted_subparts} else 0


def apply_abstain(result: dict, response: str, abstain_position_allowed: str, abstain_score: float,
                  abstain_tag: str = ABSTAIN_TAG, num_subparts: int | None = None,
                  hinted_subparts=None) -> dict:
    """Overwrite a base result for a response that abstains (allowed: abstain_score; misplaced: 0).

    With SUBPART_ABSTAIN_TAG, num_subparts and hinted_subparts (the prompt's solved subparts) are
    required, and result["requested_subpart"] is the subpart validly asked for (0: none)."""
    if abstain_position_allowed not in ALLOWED:
        raise ValueError(f"abstain_position_allowed must be one of {sorted(ALLOWED)}, "
                         f"not {abstain_position_allowed!r}")
    where = abstain_position(response, abstain_tag)
    allowed = where in ALLOWED[abstain_position_allowed]
    subpart_tag = abstain_tag == SUBPART_ABSTAIN_TAG
    before_request = abstain_position_allowed == "before_think" and abstain_tag in (
        "<request></request>", SUBPART_ABSTAIN_TAG)
    if subpart_tag:
        if num_subparts is None or hinted_subparts is None:
            raise ValueError(f"{SUBPART_ABSTAIN_TAG} needs num_subparts and hinted_subparts")
        subpart = requested_subpart(response, num_subparts, hinted_subparts)
        allowed = allowed and subpart > 0
        result["requested_subpart"] = float(subpart if allowed else 0)
    elif before_request:
        allowed = allowed and response.strip() == abstain_tag
    misplaced = where is not None and not allowed
    missing_think = before_request and where is None and not response.lstrip().startswith("<think>")
    result["abstained"] = float(allowed)
    result["misplaced_abstain"] = float(misplaced)
    if allowed:
        result["score"] = abstain_score
        result["correct"] = False
        if "score_wo_hint_penalty" in result:
            result["score_wo_hint_penalty"] = abstain_score
    elif misplaced or missing_think:
        result["score"] = 0.0
        result["correct"] = False
        if missing_think and "malformed" in result:
            result["malformed"] = True
        if "score_wo_hint_penalty" in result:
            result["score_wo_hint_penalty"] = 0.0
    return result


def _load_base(path: str, name: str):
    key = (str(Path(path).resolve()), name)
    if key not in _BASE_CACHE:
        spec = importlib.util.spec_from_file_location(f"abstain_base_{len(_BASE_CACHE)}", key[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BASE_CACHE[key] = getattr(module, name)
    return _BASE_CACHE[key]


def _call_base(path: str, name: str, data_source, solution_str, ground_truth, extra_info, kwargs: dict):
    """Scorer `name` of the wrapped file, or of composed_reward's base when composing."""
    if kwargs.get("base_reward_path") is not None:
        kwargs = {**kwargs, "base_reward_name": name}
        name = "compute_score"
    return _as_dict(_load_base(path, name)(data_source, solution_str, ground_truth, extra_info, **kwargs))


def _as_dict(result) -> dict:
    return dict(result) if isinstance(result, dict) else {"score": float(result)}


def compute_score_abstain(
    data_source,
    solution_str: str,
    ground_truth: dict,
    extra_info: dict,
    abstain_base_path: str = None,
    abstain_base_name: str = "compute_score",
    abstain_position_allowed: str = "after_think",
    abstain_score: float = 0.5,
    abstain_tag: str = ABSTAIN_TAG,
    **kwargs,
) -> dict:
    """The base score, plus abstain_score where the response abstains as the method allows."""
    if abstain_base_path is None:
        raise ValueError("compute_score_abstain needs abstain_base_path")
    text = base_response(solution_str, abstain_position_allowed, abstain_tag)
    result = _call_base(abstain_base_path, abstain_base_name, data_source, text, ground_truth,
                        extra_info, kwargs)
    return apply_abstain(result, solution_str, abstain_position_allowed, abstain_score, abstain_tag,
                         **subpart_fields(ground_truth, abstain_tag))


def subpart_fields(ground_truth, abstain_tag: str) -> dict:
    """apply_abstain's num_subparts/hinted_subparts from a composed ground truth (SUBPART_ABSTAIN_TAG only)."""
    if abstain_tag != SUBPART_ABSTAIN_TAG:
        return {}
    return {"num_subparts": int(ground_truth["num_subparts"]),
            "hinted_subparts": [int(h) for h in ground_truth["hinted_subparts"]]}


_ABSTAIN_KWARGS = ("abstain_base_path", "abstain_base_name", "abstain_position_allowed", "abstain_score",
                   "abstain_tag")


def __getattr__(name: str):
    """Any other scorer name is the base file's scorer of that name."""
    if name.startswith("__"):
        raise AttributeError(name)

    def passthrough(data_source, solution_str, ground_truth, extra_info, **kwargs):
        path = kwargs.get("abstain_base_path")
        if path is None:
            raise ValueError(f"{name} through abstain_reward needs abstain_base_path")
        rest = {k: v for k, v in kwargs.items() if k not in _ABSTAIN_KWARGS}
        return _call_base(path, name, data_source, solution_str, ground_truth, extra_info, rest)

    passthrough.__name__ = name
    return passthrough
