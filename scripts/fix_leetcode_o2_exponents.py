"""Restore exponents lost from 16 leetcode_o2 statements. Each edit must match exactly once."""

import argparse
from pathlib import Path

from pipeline.core.io import load_json, save_json
from pipeline.core.method import DATA_ROOT
from pipeline.tasks.leetcode import runtime_tests as RT

D = DATA_ROOT / "leetcode_o2" / "problems"
FIX = {
    333: [
        (
            "-228 <= nums1[i], nums2[i], nums3[i], nums4[i] <= 228",
            "-2^28 <= nums1[i], nums2[i], nums3[i], nums4[i] <= 2^28",
        )
    ],
    399: [("value at most than 230.", "value at most than 2^30.")],
    467: [("in the range [1, 210].", "in the range [1, 2^10].")],
    499: [("1 <= nums[i] <\xa0216", "1 <= nums[i] <\xa02^16")],
    527: [("0 <= image[i][j], color < 216", "0 <= image[i][j], color < 2^16")],
    599: [("0 <= nums[i] < 216", "0 <= nums[i] < 2^16")],
    745: [("0 <= nums[i] < 216", "0 <= nums[i] < 2^16")],
    1150: [("in the range [1, 210].", "in the range [1, 2^10].")],
    1280: [("0 <= deliciousness[i] <= 220", "0 <= deliciousness[i] <= 2^20")],
    1325: [("1 <= responses.length <= 102", "1 <= responses.length <= 10^2")],
    1337: [("0 <= nums[i] < 210", "0 <= nums[i] < 2^10")],
    1841: [("in the range [1, 214].", "in the range [1, 2^14].")],
    1872: [("doesn't exceed\xa0253-1", "doesn't exceed\xa02^53-1")],
    2156: [("1 <= nums[i] <= 230", "1 <= nums[i] <= 2^30")],
    2234: [("1 <= nums[i] <= 220 - 1", "1 <= nums[i] <= 2^20 - 1")],
    2303: [("0 <= nums[i] < 230", "0 <= nums[i] < 2^30")],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src", type=Path, default=D, help="problems directory to repair in place"
    )
    ap.add_argument(
        "--runtime-tests", type=Path, help="optional runtime tests to revalidate"
    )
    args = ap.parse_args()
    partitions = {
        split: load_json(args.src / f"{split}.json")
        for split in (
            "primitives",
            "sft_train",
            "sft_val",
            "rl_train",
            "rl_val",
            "eval",
        )
    }
    problems = {p["index"]: p for p in partitions["primitives"]}
    seen = {}
    for split, rows in partitions.items():
        for p in rows:
            for old, new in FIX.get(p["index"], []):
                if p["problem"].count(old) != 1:
                    raise ValueError(
                        f"Problem {p['index']}: expected exactly one occurrence of {old!r}"
                    )
                p["problem"] = p["problem"].replace(old, new)
                seen.setdefault(p["index"], set()).add(split)
    for split, rows in partitions.items():
        if any(split in splits for splits in seen.values()):
            save_json(args.src / f"{split}.json", rows)
        print(
            split,
            "rows",
            len(rows),
            "edited",
            sum(split in splits for splits in seen.values()),
            flush=True,
        )
    if args.runtime_tests:
        tests = load_json(args.runtime_tests)
        for index in sorted(seen):
            test = tests[str(index)]
            try:
                RT.validate(problems[index], test)
            except ValueError as e:
                print("REACH", index, e)
            print(index, sorted(seen[index]), "limitations:", test["limitations"][:80])


if __name__ == "__main__":
    main()
