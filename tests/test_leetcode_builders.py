import copy
import importlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pipeline.core import codex
from pipeline.core.io import load_json, save_json
from pipeline.tasks.leetcode.task import LeetCodeTask

SPLITS = ("primitives", "sft_train", "sft_val", "rl_train", "rl_val", "eval")


def problem(index):
    gold = "class Solution:\n    def solve(self, nums: List[int]) -> int:\n        return sum(nums)\n"
    return {
        "index": index,
        "question_id": 1000 + index,
        "task_id": f"sum-values-{index}",
        "variant": "Easy",
        "source_split": "train",
        "problem": "Return the sum.\nConstraints:\n1 <= nums.length <= 10",
        "starter_code": "class Solution:\n    def solve(self, nums: List[int]) -> int:",
        "setup": "from typing import List\ninf = float('inf')\n",
        "entry": "Solution().solve",
        "gold": gold,
        "tests": ["nums=[1, 2]", "nums=[3]"],
        "expected": ["3", "3"],
        "hint_steps": [
            {"insight": "Add the values.", "code": ""},
            {"insight": "Use a running total.", "code": ""},
            {"insight": "", "code": gold.replace("return sum(nums)", "# TODO")},
            {"insight": "", "code": gold},
        ],
    }


def partition(root, rows):
    partitions = {
        "primitives": rows,
        "sft_train": rows[:1],
        "sft_val": [],
        "rl_train": rows[:1],
        "rl_val": [],
        "eval": rows[1:],
    }
    for split, records in partitions.items():
        save_json(root / f"{split}.json", records, max_shard_bytes=1)
    return partitions


def cache_reply(root, index, reply):
    save_json(root / f"{index}.json", {"reply": json.dumps(reply), "tokens": 0})


class LeetCodeBuilderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        model = patch.object(
            codex, "ask", side_effect=AssertionError("unexpected model call")
        )
        self.model = model.start()
        self.addCleanup(model.stop)

    def run_main(self, module, *args):
        with (
            patch.object(sys, "argv", [module.__name__, *map(str, args)]),
            redirect_stdout(io.StringIO()),
        ):
            module.main()

    def test_imports_and_help_do_not_open_data_or_start_processes(self):
        names = (
            "build_leetcode_full",
            "build_leetcode_o2",
            "build_leetcode_o3",
            "build_runtime_tests",
            "fix_leetcode_o2_exponents",
            "fix_leetcode_o2_tests",
        )
        with (
            patch(
                "builtins.open", side_effect=AssertionError("unexpected file access")
            ),
            patch.object(
                Path, "open", side_effect=AssertionError("unexpected file access")
            ),
            patch("subprocess.Popen", side_effect=AssertionError("unexpected process")),
        ):
            for name in names:
                with self.subTest(script=name):
                    module = importlib.reload(
                        importlib.import_module(f"scripts.{name}")
                    )
                    with self.assertRaises(SystemExit) as result:
                        self.run_main(module, "--help")
                    self.assertEqual(result.exception.code, 0)

    def test_codex_cache_requires_opt_in_and_revalidates_saved_replies(self):
        cache = self.root / "replies"

        def check(key, reply):
            if reply.get("answer") != 42:
                raise ValueError(f"{key}: invalid answer")

        with self.assertRaisesRegex(RuntimeError, "--allow-codex"):
            codex.ask_all({"7": "prompt"}, {}, cache, check)
        self.assertFalse(cache.exists())
        cache_reply(cache, "7", {"answer": 42})
        self.assertEqual(
            json.loads(codex.ask_all({"7": "prompt"}, {}, cache, check)["7"]),
            {"answer": 42},
        )
        cache_reply(cache, "7", {"answer": 0})
        with self.assertRaisesRegex(ValueError, "invalid answer"):
            codex.ask_all({"7": "prompt"}, {}, cache, check)
        self.model.assert_not_called()

    def test_cached_o2_and_o3_preserve_sharded_partitions_and_render_hints(self):
        src = self.root / "source" / "problems"
        original = partition(src, [problem(7), problem(8)])
        complexity = {
            "why_time": "Visit each value.",
            "why_memory": "Only a total.",
            "time": "O(n)",
            "memory": "O(1)",
            "variables": [{"symbol": "n", "quantity": "nums.length"}],
        }
        ladder = {
            "name": "SumValues",
            "input": ["nums: the values"],
            "output": "Their sum",
            "steps": [
                {
                    "d": 0,
                    "core": True,
                    "hi": "Return the total.",
                    "mid": "RETURN the sum of nums",
                    "lo": "RETURN SUM(nums)",
                }
            ],
        }
        complexity_cache = self.root / "complexity"
        ladder_cache = self.root / "ladder"
        fewshot = self.root / "fewshot.json"
        save_json(fewshot, [])
        for index in (7, 8):
            cache_reply(complexity_cache, index, complexity)
            cache_reply(ladder_cache, index, {"gradient": json.dumps(ladder)})
        for name in ("o2", "o3"):
            with self.subTest(dataset=name):
                module = importlib.import_module(f"scripts.build_leetcode_{name}")
                dst = self.root / name
                args = ["--src", src, "--dst", dst]
                args += (
                    ["--cache", complexity_cache]
                    if name == "o2"
                    else [
                        "--complexity-cache",
                        complexity_cache,
                        "--ladder-cache",
                        ladder_cache,
                        "--fewshot",
                        fewshot,
                    ]
                )
                self.run_main(module, *args)
                for split in SPLITS:
                    actual = load_json(dst / "problems" / f"{split}.json")
                    self.assertEqual(
                        [p["index"] for p in actual],
                        [p["index"] for p in original[split]],
                    )
                    self.assertEqual(load_json(src / f"{split}.json"), original[split])
                    for row in actual:
                        self.assertEqual(row["mode"], "module")
                        self.assertEqual(row["complexity"], complexity)
                        namespace = {}
                        exec(row["gold"], namespace)  # noqa: S102 - locally defined fixture only
                        self.assertEqual(namespace["Solution"]().solve([1, 2]), 3)
                        task = LeetCodeTask()
                        hints = task.get_hints(row)
                        self.assertEqual(len(hints), 4 if name == "o2" else 5)
                        self.assertIn("Add the values.", task.hint_sequence(hints, 2))
                        if name == "o3":
                            self.assertIn(
                                "ALGORITHM SumValues", task.hint_sequence(hints, 2)
                            )
                with self.assertRaisesRegex(SystemExit, "already exists"):
                    self.run_main(module, *args)
        self.model.assert_not_called()

    def test_full_builder_only_extends_eval_and_primitives_and_refuses_overwrite(self):
        module = importlib.import_module("scripts.build_leetcode_full")
        src, dst = self.root / "source", self.root / "full"
        original = partition(src / "problems", [problem(2), problem(9)])
        save_json(src / "problems_with_format" / "eval__baseline.json", [{"index": 9}])
        save_json(
            src / "problems_with_format" / "rl_train__baseline.json", [{"index": 2}]
        )
        extra = problem(99)
        extra["tests"] *= 4
        extra["expected"] *= 4
        cache = self.root / "llm"
        with (
            patch.object(LeetCodeTask, "_complete_rows", return_value=[extra]),
            patch.object(
                LeetCodeTask, "_label_with_gold", side_effect=lambda rows, _: rows
            ),
            patch.object(
                LeetCodeTask, "_select_gold", side_effect=lambda rows, _: rows
            ),
            patch.object(
                module.llm_tests,
                "generate",
                return_value=({10: (["nums=[]"], ["0"])}, Counter()),
            ) as llm,
            patch.object(
                module.limit_tests,
                "generate",
                return_value=({10: (["nums=[4]"], ["4"])}, {}, []),
            ),
            patch.object(module.limit_tests, "report"),
        ):
            args = ["--src", src, "--dst", dst, "--cache", cache]
            with self.assertRaises(SystemExit):
                self.run_main(module, *args)
            llm.assert_not_called()
            self.assertFalse(dst.exists())
            cache.mkdir()
            (cache / f"{extra['question_id']}.txt").write_text("cached fixture")
            self.run_main(module, *args)
            for split in SPLITS:
                actual = load_json(dst / "problems" / f"{split}.json")
                if split in ("primitives", "eval"):
                    self.assertEqual(actual[:-1], original[split])
                    self.assertEqual(actual[-1]["index"], 10)
                    self.assertEqual(len(actual[-1]["tests"]), 10)
                else:
                    self.assertEqual(actual, original[split])
                self.assertEqual(
                    load_json(src / "problems" / f"{split}.json"), original[split]
                )
            self.assertFalse(
                (dst / "problems_with_format" / "eval__baseline.json").exists()
            )
            self.assertTrue(
                (dst / "problems_with_format" / "rl_train__baseline.json").exists()
            )
            with self.assertRaisesRegex(SystemExit, "not empty"):
                self.run_main(module, *args)

    def test_exponent_repair_preflights_all_partitions_before_writing(self):
        module = importlib.import_module("scripts.fix_leetcode_o2_exponents")
        src = self.root / "problems"
        row = problem(333)
        old, new = module.FIX[333][0]
        row["problem"] = f"Constraints:\n{old}"
        original = partition(src, [row, problem(7)])
        broken = copy.deepcopy(original["sft_train"])
        broken[0]["problem"] = "Already different"
        save_json(src / "sft_train.json", broken)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.run_main(module, "--src", src)
        self.assertEqual(load_json(src / "primitives.json"), original["primitives"])
        save_json(src / "sft_train.json", original["sft_train"])
        self.run_main(module, "--src", src)
        for split in SPLITS:
            for actual, before in zip(
                load_json(src / f"{split}.json"), original[split]
            ):
                expected = {**before, "problem": before["problem"].replace(old, new)}
                self.assertEqual(actual, expected)

    def test_correctness_repair_updates_all_splits_and_closes_pool_on_failure(self):
        module = importlib.import_module("scripts.fix_leetcode_o2_tests")
        for succeeds in (False, True):
            with self.subTest(succeeds=succeeds):
                src = self.root / str(succeeds)
                row = problem(25)
                row["tests"], row["expected"] = ["nums=[2, 1]"], ["null"]
                row["gold"] = "class Solution:\n    def solve(self, nums): nums.sort()"
                original = partition(src, [row, problem(7)])
                with patch.object(module.service, "VerifierPool") as pool_class:
                    pool = pool_class.return_value
                    pool.gold_outputs.return_value = [
                        {"expected": "[1,2]" if succeeds else None}
                    ]
                    if succeeds:
                        self.run_main(module, "--src", src, "--workers", 1)
                        for split in SPLITS:
                            for actual in load_json(src / f"{split}.json"):
                                if actual["index"] == 25:
                                    self.assertEqual(actual["entry"], row["entry"])
                                    self.assertIn("_in_place", actual["test_entry"])
                                    self.assertEqual(actual["expected"], ["[1,2]"])
                    else:
                        with self.assertRaisesRegex(ValueError, "no usable"):
                            self.run_main(module, "--src", src, "--workers", 1)
                        for split in SPLITS:
                            self.assertEqual(
                                load_json(src / f"{split}.json"), original[split]
                            )
                    pool.close.assert_called_once()

    def test_runtime_builder_reuses_custom_reply_and_measurement_caches(self):
        module = importlib.import_module("scripts.build_runtime_tests")
        src, out, cache = (
            self.root / "primitives.json",
            self.root / "custom.json",
            self.root / "cache",
        )
        row = problem(7)
        row["complexity"] = {"time": "O(n)"}
        save_json(src, [row])
        reply = {
            "approaches": ["Repeated rescanning"],
            "constraints": [
                {"line": 1, "kind": "sweep", "quantities": ["nums.length"]}
            ],
            "series": [
                {
                    "name": "length",
                    "line": 1,
                    "quantity": "nums.length",
                    "targets": "Repeated rescanning",
                    "sizes": [1, 2, 5, 10],
                }
            ],
            "limit_cases": [{"name": "largest", "targets": "Repeated rescanning"}],
            "generator": "def make(rng, name, size):\n    return {'nums': [1] * (size or 10)}\n"
            "def legal(args):\n    return 1 <= len(args['nums']) <= 10\n",
            "limitations": "",
        }
        cache_reply(cache / f"runtime_tests__{codex.MODEL}", 7, reply)
        fingerprint = module._fingerprint("7", reply)
        gold = {"length": [{"size": 10, "ns": 1000}]}
        for kind, value in (("checks", []), ("gold", gold)):
            (self.root / f"custom_{kind}.jsonl").write_text(
                json.dumps({"id": fingerprint, "out": value}) + "\n"
            )
        with patch.object(
            module, "ProcessPoolExecutor", side_effect=AssertionError("uncached work")
        ):
            self.run_main(module, "--src", src, "--out", out, "--cache", cache)
        self.assertEqual(load_json(out), {"7": {**reply, "gold": gold, "failures": []}})
        self.assertEqual(load_json(src), [row])
        self.model.assert_not_called()
