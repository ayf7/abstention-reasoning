"""Per-problem test files, so prompt records carry a reference instead of the tests.

A problem's tests and expected outputs are ~99% of its size, and `create_prompts`
repeats a problem once per hint level, so storing them inline made the formatted
data ~50 GB for leetcode_o3. Instead, `create_prompts` writes each problem's
verifier spec once to `data/<data_name>/tests/<index>.json` and puts
`{"tests_ref": {"data_name", "index", "sha"}}` in the record's ground truth;
`spec_of` loads the file back wherever a ground truth is verified (RL reward,
generate, evaluate). $LEETCODE_TESTS_PATH overrides the directory.

`sha` hashes the spec: a test file rebuilt from different primitives is
rewritten, and a record pointing at tests it was not built with fails loudly.
"""

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from pipeline.core import method

TESTS_ENV = "LEETCODE_TESTS_PATH"
# Everything the verifier reads; the record keeps the rest (task_id, variant, hint_exprs).
SPEC_FIELDS = ("mode", "checker", "setup", "entry", "test_entry", "gold", "tests", "expected")
_SHA = re.compile(r'\{"sha": "([0-9a-f]+)"')


def tests_dir(data_name: str) -> Path:
    override = os.environ.get(TESTS_ENV)
    return Path(override) if override else method.DATA_ROOT / data_name / "tests"


def store(ground_truth: dict, data_name: str, index: int) -> dict:
    """Write the ground truth's spec to tests/<index>.json unless it is already there,
    and return the ground truth with a reference in its place."""
    spec = {k: ground_truth[k] for k in SPEC_FIELDS if k in ground_truth}
    sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    path = tests_dir(data_name) / f"{index}.json"
    if _stored_sha(path) != sha:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic, so concurrent create_prompts runs and readers never see a partial file.
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"sha": sha, "task_id": ground_truth["task_id"], **spec}))
        os.replace(tmp, path)
    rest = {k: v for k, v in ground_truth.items() if k not in SPEC_FIELDS}
    return {**rest, "tests_ref": {"data_name": data_name, "index": int(index), "sha": sha}}


def resolve(ground_truth: dict) -> dict:
    """The ground truth with its referenced spec loaded back in (unchanged if it has none)."""
    ref = ground_truth.get("tests_ref")
    if ref is None:
        return ground_truth
    path = tests_dir(str(ref["data_name"])) / f"{int(ref['index'])}.json"
    return {**ground_truth, **_load(str(path), str(ref["sha"]))}


def _stored_sha(path: Path) -> str | None:
    try:
        with open(path) as f:
            m = _SHA.match(f.read(64))
    except FileNotFoundError:
        return None
    return m.group(1) if m else None


@lru_cache(maxsize=256)
def _load(path: str, sha: str) -> dict:
    try:
        with open(path) as f:
            spec = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"No tests at {path}; run create_prompts for this data "
                                f"(or set ${TESTS_ENV} to the tests directory)") from None
    if spec.pop("sha") != sha:
        raise ValueError(f"{path} holds different tests than this record was built with; "
                         "rerun create_prompts for this data")
    spec.pop("task_id")
    return spec
