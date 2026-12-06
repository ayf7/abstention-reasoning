"""Replace the tests in a dataset's partition files with references to its tests/ folder.

    python -m pipeline.tasks.leetcode.strip_tests data/leetcode_o3/problems

primitives.json keeps the full tests; see test_store.py.
"""

import argparse
from pathlib import Path

from pipeline.tasks.leetcode.test_store import strip_partitions

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Replace the tests in partition files with tests/ references")
    ap.add_argument("problems_dir", help="data/<data_name>/problems")
    ap.add_argument("--data-name", help="default: the problems_dir's parent directory name")
    a = ap.parse_args()
    strip_partitions(Path(a.problems_dir), a.data_name)
