"""Canonical method names and the one place that knows their legacy names.

The four core methods were renamed on the `merged` branch:

    baseline      -> no_hint_reference   (answers q with no hints)
    method_ac     -> hint_reference      (answers q + a supplied hint level)
    method_b      -> sys_2_continue      (requests hints while it keeps generating)
    abstain_grpo  -> system_2_rollback   (fixed-reward abstention GRPO, mid-thought abstain)

Code, configs, templates and new artifacts use only the canonical names. Older
names survive in exactly two forms, both handled here:

* LEGACY_METHOD_ALIASES: an old `--method` value still resolves to the renamed
  config (with a note on stderr). `abstain_grpo` is not an alias: the
  `abstain_grpo.yaml` configs are the older after-think variant, a different
  method from `system_2_rollback`, and remain loadable under their own name.
* LEGACY_ARTIFACT_NAMES: data files and model run directories written before the
  rename carry the old name (`sft_train__baseline.json`, `models/<d>/method_ac_rl/`).
  Method path helpers fall back to them when the canonical artifact does not exist,
  so old artifacts are read in place and never renamed or overwritten by the rename.
  system_2_rollback's predecessor ran as `--method method_b_abs --rl-method
  abstain_grpo`, so its prompts, SFT data and checkpoints are method_b_abs's.

RL method names (rl_method, --rl-method, verl/recipe/methods/) were renamed the same
way, and there `abstain_grpo` is an alias: it was always the fixed-reward objective. The
verl registry repeats that map (registry.py LEGACY_NAMES) because verl does not import
pipeline.
"""

import sys

NO_HINT_REFERENCE = "no_hint_reference"
HINT_REFERENCE = "hint_reference"
SYS_2_CONTINUE = "sys_2_continue"
SYSTEM_2_ROLLBACK = "system_2_rollback"

LEGACY_METHOD_ALIASES = {
    "baseline": NO_HINT_REFERENCE,
    "method_ac": HINT_REFERENCE,
    "method_b": SYS_2_CONTINUE,
}

LEGACY_ARTIFACT_NAMES = {
    NO_HINT_REFERENCE: "baseline",
    HINT_REFERENCE: "method_ac",
    SYS_2_CONTINUE: "method_b",
    SYSTEM_2_ROLLBACK: "method_b_abs",
}

LEGACY_RL_METHOD_ALIASES = {**LEGACY_METHOD_ALIASES, "abstain_grpo": SYSTEM_2_ROLLBACK}


def canonical_method_name(name: str, *, warn: bool = True) -> str:
    """The canonical name for a `--method` value; unchanged unless it is a legacy alias."""
    canonical = LEGACY_METHOD_ALIASES.get(name)
    if canonical is None:
        return name
    if warn:
        print(f"Note: method '{name}' is now '{canonical}'; using {canonical}.", file=sys.stderr)
    return canonical


def canonical_rl_method_name(name: str, *, warn: bool = True) -> str:
    canonical = LEGACY_RL_METHOD_ALIASES.get(name)
    if canonical is None:
        return name
    if warn:
        print(f"Note: RL method '{name}' is now '{canonical}'; using {canonical}.", file=sys.stderr)
    return canonical


def legacy_artifact_name(name: str) -> str | None:
    """The pre-rename name a method's existing artifacts may carry, if any."""
    return LEGACY_ARTIFACT_NAMES.get(name)
