import copy
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pipeline import commands
from pipeline.__main__ import main
from pipeline.core.io import load_json, save_json
from pipeline.tasks.leetcode.verifier import runtime

GOLD = "class Solution:\n    def solve(self, nums):\n        return sum(nums)\n"


class LeetCodeRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        data_patch = patch("pipeline.core.method.DATA_ROOT", self.root)
        data_patch.start()
        self.addCleanup(data_patch.stop)
        self.results = self.root / "eval.json"
        self.problems = [
            {
                "index": index,
                "mode": "module",
                "setup": "",
                "entry": "Solution().solve",
                "test_entry": "_only_for_correctness(Solution().solve)",
                "starter_code": "class Solution:\n    def solve(self, nums: list[int]) -> int:",
                "gold": GOLD,
            }
            for index in (7, 8)
        ]
        save_json(
            self.root / "leetcode_o2/problems/primitives.json",
            self.problems,
            max_shard_bytes=1,
        )
        self.points = [
            {
                "size": size,
                "ns": size * 1000,
                "ok": True,
                "timed": False,
                "res": str(size),
                "secs": 0.01,
            }
            for size in (10, 100, 1000)
        ]
        self.tests = {
            "series": [{"name": "grow", "sizes": [10, 100, 1000]}],
            "limit_cases": [],
            "generator": "unused in deterministic timing tests",
            "gold": {"series": {"grow": self.points}, "limit": {}},
        }
        save_json(
            self.root / "leetcode_o2/runtime_tests.json",
            {str(index): self.tests for index in (7, 8)},
        )

    def test_filters_samples_preserves_hint_identity_and_compares_gold(self):
        save_json(
            self.results,
            {
                "details": [
                    {
                        "index": 101,
                        "source_index": 7,
                        "hint_level": 0,
                        "samples": [
                            {"correct": False},
                            {"correct": True, "generation": "<answer>fast</answer>"},
                            {"correct": True, "generation": "no answer tags"},
                        ],
                    },
                    {
                        "index": 102,
                        "source_index": 7,
                        "hint_level": 2,
                        "samples": [
                            {
                                "correct": True,
                                "generation": "<answer>```python\nslow\n```</answer>",
                            },
                        ],
                    },
                    {
                        "index": 8,
                        "selected_hint_level": 3,
                        "correct": True,
                        "generation": "<answer>fast</answer>",
                    },
                    {"index": 999, "correct": False},
                ]
            },
        )

        def points(spec, code, generator, series, sizes, timeout):
            self.assertEqual(spec["entry"], "Solution().solve")
            self.assertEqual(spec["nodes"], {})
            self.assertEqual(sizes, [10, 100, 1000])
            self.assertEqual(generator, self.tests["generator"])
            return [
                {**p, "ns": p["ns"] * (p["size"] / 10 if code.strip() == "slow" else 1)}
                for p in self.points
            ]

        output = self.root / "reports" / "runtime.json"
        with (
            patch("sys.version_info", (3, 12, 0)),
            patch("concurrent.futures.ProcessPoolExecutor") as executor,
            patch.object(runtime, "series_points", side_effect=points) as timed,
            redirect_stdout(io.StringIO()),
        ):
            executor.return_value.__enter__.return_value.map.side_effect = (
                lambda fn, jobs: map(fn, jobs)
            )
            result = commands.evaluate_runtime(
                self.results, "leetcode_o2", output, workers=2
            )
        self.assertEqual(result, output)
        executor.assert_called_once_with(max_workers=2)
        self.assertEqual(timed.call_count, 3)
        report = load_json(output)
        self.assertEqual((report["num_correct"], report["num_slower"]), (3, 1))
        details = report["details"]
        self.assertEqual([v["index"] for v in details], [7, 7, 8])
        self.assertEqual([v["prompt_index"] for v in details], [101, 102, 8])
        self.assertEqual([v["sample"] for v in details], [1, 0, 0])
        self.assertEqual([v["hint_level"] for v in details[:2]], [0, 2])
        self.assertEqual(details[2]["selected_hint_level"], 3)
        self.assertTrue(details[1]["series"]["grow"]["slower"])
        self.assertFalse(details[0]["slower"])

    def test_empty_eligible_set_writes_default_report_without_workers(self):
        details = [
            {"index": 999, "correct": False},
            {"index": 998, "correct": True, "generation": "missing tags"},
        ]
        save_json(self.results, {"details": details})
        with (
            patch("concurrent.futures.ProcessPoolExecutor") as executor,
            redirect_stdout(io.StringIO()),
        ):
            output = commands.evaluate_runtime(self.results, "leetcode_o2")
        executor.assert_not_called()
        self.assertEqual(output, self.root / "eval_runtime.json")
        self.assertEqual(
            load_json(output),
            {
                "results": str(self.results),
                "num_correct": 0,
                "num_slower": 0,
                "details": [],
            },
        )
        self.assertEqual(load_json(self.results), {"details": details})

    def test_rejects_bad_workers_and_overwriting_input_before_loading_data(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            commands.evaluate_runtime(self.results, "missing", workers=0)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            commands.evaluate_runtime(self.results, "missing", self.results)
        self.assertFalse(self.results.exists())

    def test_unsupported_python_fails_without_writing_misleading_verdicts(self):
        save_json(
            self.results,
            {
                "details": [
                    {
                        "index": 7,
                        "correct": True,
                        "generation": f"<answer>{GOLD}</answer>",
                    },
                ]
            },
        )
        with (
            patch("sys.version_info", (3, 14, 0)),
            patch("concurrent.futures.ProcessPoolExecutor") as executor,
            self.assertRaisesRegex(RuntimeError, "CPython 3.12"),
        ):
            commands.evaluate_runtime(self.results, "leetcode_o2")
        executor.assert_not_called()
        self.assertFalse((self.root / "eval_runtime.json").exists())

    def test_rejects_unsupported_composed_and_stdio_answers(self):
        for kind in ("composed", "stdio"):
            with self.subTest(kind=kind):
                detail = {
                    "index": 7,
                    "correct": True,
                    "generation": f"<answer>{GOLD}</answer>",
                }
                if kind == "composed":
                    detail["source_indices"] = [7, 8]
                else:
                    rows = copy.deepcopy(self.problems)
                    rows[0]["mode"] = "stdio"
                    save_json(self.root / "leetcode_o2/problems/primitives.json", rows)
                save_json(self.results, {"details": [detail]})
                with self.assertRaisesRegex(ValueError, kind):
                    commands.evaluate_runtime(self.results, "leetcode_o2")

    def test_cli_wires_runtime_command_without_changing_evaluate(self):
        argv = [
            "pipeline",
            "evaluate_runtime",
            "--results",
            str(self.results),
            "--data-name",
            "leetcode_o3",
            "--workers",
            "1",
            "--output",
            str(self.root / "custom.json"),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(commands, "evaluate_runtime") as evaluate_runtime,
            patch.object(commands, "evaluate") as evaluate,
        ):
            main()
        evaluate_runtime.assert_called_once_with(
            results_path=self.results,
            data_name="leetcode_o3",
            output_path=self.root / "custom.json",
            workers=1,
        )
        evaluate.assert_not_called()

    @unittest.skipUnless(
        sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12),
        "Existing confined runtime driver requires CPython 3.12",
    )
    def test_real_confined_gold_comparison_with_one_worker(self):
        generator = (
            "def make(rng, name, size):\n    return {'nums': list(range(size))}\n"
            "def legal(args):\n    return 1 <= len(args['nums']) <= 10000\n"
        )
        tests = {
            "series": [{"name": "grow", "sizes": [1000, 10000]}],
            "limit_cases": [],
            "generator": generator,
        }
        spec = {"setup": "", "entry": "Solution().solve", "nodes": {}}
        tests["gold"] = runtime.measure_gold(spec, {**tests, "gold": GOLD})
        self.assertTrue(all(p["ok"] for p in tests["gold"]["series"]["grow"]))
        save_json(self.root / "leetcode_o2/runtime_tests.json", {"7": tests})
        save_json(
            self.results,
            {
                "details": [
                    {
                        "index": 7,
                        "correct": True,
                        "generation": f"<answer>{GOLD}</answer>",
                    },
                ]
            },
        )
        with redirect_stdout(io.StringIO()):
            output = commands.evaluate_runtime(self.results, "leetcode_o2", workers=1)
        report = load_json(output)
        self.assertEqual(report["num_correct"], 1)
        self.assertEqual(report["num_slower"], 0)
        self.assertIsNotNone(report["details"][0]["series"]["grow"]["ratio"])
