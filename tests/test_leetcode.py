import copy
import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from pipeline.commands.data import create_prompts, create_verification_data
from pipeline.commands.inference import evaluate
from pipeline.core.io import load_json, load_parquet_records, load_prompts, save_json
from pipeline.core.method import Method
from pipeline.tasks import get_task
from pipeline.tasks.leetcode.task import LeetCodeTask
from pipeline.tasks.leetcode.verifier import service

REPO = Path(__file__).resolve().parents[1]


def problem(index=7):
    return {
        "index": index,
        "task_id": "increment",
        "variant": "Easy",
        "source_split": "train",
        "problem": "Return n plus one.",
        "starter_code": "class Solution:\n    def solve(self, n: int) -> int:",
        "setup": "",
        "entry": "Solution().solve",
        "gold": "class Solution:\n    def solve(self, n): return n + 1",
        "tests": ["1", "3"],
        "expected": ["2", "4"],
        "complexity": {"time": "O(1)", "variables": []},
        "hint_steps": [
            {"insight": "Use addition.", "code": ""},
            {"insight": "", "code": "", "pseudocode": "return n + 1"},
            {"insight": "", "code": "class Solution:\n    def solve(self, n): return n + 1"},
        ],
    }


class LeetCodeDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_prompts_render_code_interfaces_and_task_specific_hint_levels(self):
        row = problem()
        for split in ("eval", "rl_val"):
            save_json(self.root / "leetcode/problems" / f"{split}.json", [row])
            for method_name in ("baseline_o2", "no_hint_reference", "hint_reference", "sys_2_continue"):
                with self.subTest(split=split, method=method_name):
                    method = Method.load(method_name, "leetcode")
                    output = create_prompts(
                        "leetcode", method_name, split_name=split,
                        num_hints=3 if method_name == "hint_reference" else None,
                    )
                    records = load_prompts(
                        output, template=method.load_template("leetcode", "rl"),
                        system_message=get_task("leetcode").system_message,
                    )
                    self.assertEqual(len(records), 4 if method_name == "hint_reference" else 1)
                    for record in records:
                        content = record["prompt"][1]["content"]
                        self.assertIn(row["problem"], content)
                        self.assertIn("Solution", content)
                        self.assertNotIn("{interface}", content)
                        self.assertNotIn("{runtime}", content)
                        self.assertIn("implemented in O(1) time complexity", content)
                    if method_name == "hint_reference":
                        self.assertEqual([r["hint_level"] for r in records], [0, 1, 2, 3])
                        content = records[2]["prompt"][1]["content"]
                        self.assertIn("Use addition.", content)
                        self.assertIn("return n + 1", content)
                    if method_name == "sys_2_continue":
                        self.assertEqual(len(records[0]["ground_truth"]["hint_exprs"]), 3)

    def test_prompts_reference_tests_stored_once_per_problem(self):
        from pipeline.tasks.leetcode import test_store
        from pipeline.tasks.leetcode.task import spec_of

        row = problem()
        save_json(self.root / "leetcode_o3/problems/rl_val.json", [row])
        create_prompts("leetcode", "hint_reference", split_name="rl_val", num_hints=3, data_name="leetcode_o3")
        output = create_prompts("leetcode", "hint_reference", split_name="rl_val", num_hints=3,
                                data_name="leetcode_o3", force_json=True)
        stored = list((self.root / "leetcode_o3/tests").iterdir())
        self.assertEqual([p.name for p in stored], ["7.json"])
        for gt in [r["ground_truth"] for r in load_json(output)]:
            self.assertNotIn("tests", gt)
            self.assertEqual(spec_of(gt), spec_of(get_task("leetcode").get_ground_truth(row)))
        stale = gt

        # Rebuilt primitives rewrite the file; a record built from the old ones then fails loudly.
        save_json(self.root / "leetcode_o3/problems/rl_val.json", [{**row, "tests": ["1"], "expected": ["2"]}])
        fresh = load_json(create_prompts("leetcode", "hint_reference", split_name="rl_val", num_hints=3,
                                         data_name="leetcode_o3", force_json=True))[0]["ground_truth"]
        self.assertEqual(spec_of(fresh)["tests"], ["1"])
        test_store._load.cache_clear()
        with self.assertRaisesRegex(ValueError, "rerun create_prompts"):
            spec_of(stale)

    def test_partition_files_reference_tests_and_format_like_full_rows(self):
        from pipeline.commands import create_partitions
        from pipeline.tasks.leetcode.test_store import hydrate_row, strip_partitions

        rows = [problem(index=i) for i in range(3)]
        problems = self.root / "leetcode_o3/problems"
        save_json(problems / "primitives.json", rows)
        save_json(problems / "rl_val.json", rows[:1])
        full = load_json(create_prompts("leetcode", "hint_reference", split_name="rl_val", num_hints=3,
                                        data_name="leetcode_o3", force_json=True))

        strip_partitions(problems)
        strip_partitions(problems)  # already converted: a no-op
        stripped = load_json(problems / "rl_val.json")[0]
        self.assertNotIn("tests", stripped)
        self.assertEqual(hydrate_row(stripped), rows[0])
        self.assertIn("tests", load_json(problems / "primitives.json")[0])
        again = load_json(create_prompts("leetcode", "hint_reference", split_name="rl_val", num_hints=3,
                                         data_name="leetcode_o3", force_json=True))
        self.assertEqual(again, full)

        with patch.object(LeetCodeTask, "SPLITS", {"rl_val": 2, "eval": None}):
            written = create_partitions("leetcode", data_name="leetcode_o3")
        self.assertTrue(all("tests_ref" in r for split in written for r in load_json(written[split])))
        self.assertEqual(len(list((self.root / "leetcode_o3/tests").iterdir())), 3)

    def test_predictor_data_uses_original_problem_for_both_a_and_c(self):
        row = problem()
        save_json(
            self.root / "leetcode/problems/primitives.json",
            [row, problem(index=8)], max_shard_bytes=1,
        )
        source = {
            "index": 29, "source_index": row["index"], "hint_level": 1,
            "hint_sequence": "Insight 1: Use addition.",
            "ground_truth": get_task("leetcode").get_ground_truth(row),
            "samples": [
                {"generation": "</think><answer>correct code</answer>", "correct": True},
                {"generation": "</think><answer>wrong code</answer>", "correct": False},
            ],
            "n_samples": 2, "n_correct": 1, "split": "rl_ver_train",
        }
        source_path = self.root / "solver.json"
        save_json(source_path, {"details": [source]})
        output = create_verification_data(
            "leetcode", source_path, self.root / "a.json", num_samples=2,
        )
        records = load_json(output)
        self.assertEqual([r["label"] for r in records], [1, 0])
        self.assertIn(row["problem"], records[0]["prompt"][1]["content"])
        self.assertIn("Use addition.", records[0]["prompt"][1]["content"])

        other = {**copy.deepcopy(source), "index": 30}
        save_json(source_path, {"details": [source, other]})
        output = create_verification_data("leetcode", source_path, method_name="method_c")
        self.assertIn(row["problem"], load_json(output)[0]["prompt"][1]["content"])
        rl_path = Method.load("method_c", "leetcode").formatted_path("leetcode", "rl_train")
        rl_rows = load_parquet_records(rl_path)
        self.assertEqual(len(rl_rows), 1)
        self.assertIn("interface", rl_rows[0]["primitive"])
        rendered = load_prompts(
            rl_path, template=Method.load("method_c", "leetcode").load_template("leetcode", "rl"),
            system_message=get_task("leetcode").system_message,
        )
        self.assertNotIn("{interface}", rendered[0]["prompt"][1]["content"])
        self.assertNotIn("{runtime}", rendered[0]["prompt"][1]["content"])

    def test_source_selection_is_additive_to_existing_cli(self):
        from pipeline.__main__ import main

        with patch.object(sys, "argv", [
            "pipeline", "create_primitives", "--task", "leetcode", "--sources", "leetcode,atcoder",
        ]), patch("pipeline.commands.create_primitives") as create:
            main()
        self.assertEqual(create.call_args.kwargs["sources"], "leetcode,atcoder")
        self.assertIn("rl_ver_train", get_task("countdown").supported_splits())
        self.assertNotIn("rl_ver_train", get_task("leetcode").supported_splits())

    def test_chains_use_task_hint_ladder_without_changing_generation_backend(self):
        import chain_method_a
        import chain_method_c

        task = get_task("leetcode")
        for module in (chain_method_a, chain_method_c):
            items = module.build_items(task, [problem()], num_samples=1, max_hints=5)
            self.assertEqual(items[0].local_max_hints, 3)
            with patch.object(module, "RoundGenerator") as generator:
                solver = generator.return_value
                if module is chain_method_a:
                    items[0].selected_level = 2
                    module.run_solver(task, "leetcode", solver, "{hint_sequence}\n{problem}", items)
                    content = solver.run.call_args.args[0][0][1]["content"]
                else:
                    solver.run.return_value = [[{"text": "</think><answer>code</answer>"}]]
                    verifier = generator.return_value.verifier
                    verifier.run.side_effect = [
                        [[{"text": f"<answer>{label}</answer>"}]] for label in (0, 0, 1)
                    ]
                    module.run_chain_rounds(
                        task, "leetcode", solver, verifier, "{hint_sequence}\n{problem}",
                        "{solution}", items, self.root / "chain.json",
                    )
                    self.assertEqual(items[0].selected_level, 2)
                    content = solver.run.call_args.args[0][0][1]["content"]
                self.assertIn("Use addition.", content)
                self.assertIn("return n + 1", content)


class LeetCodeIntegrationTests(unittest.TestCase):
    def test_runtime_keeps_external_service_and_cleans_up_its_own_service(self):
        task = get_task("leetcode")
        with patch.object(service, "launch") as launch:
            with task.rl_runtime({"VERIFIER_SOCKET": "/external/verifier.sock"}):
                launch.assert_not_called()

        with patch.object(service, "physical_cores", return_value=[0, 1, 2]), \
             patch.object(service, "hyperthread_siblings", side_effect=lambda c: {c}), \
             patch("os.sched_getaffinity", return_value={0, 1, 2}), \
             patch("os.sched_setaffinity") as affinity, \
             patch.object(service, "launch") as launch:
            env = {"VERIFIER_WORKERS": "1"}
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                with task.rl_runtime(env):
                    self.assertTrue(Path(env["VERIFIER_SOCKET"]).parent.is_dir())
                    self.assertEqual(affinity.call_args.args, (0, {0, 1}))
                    raise RuntimeError("training failed")
            self.assertEqual(affinity.call_args.args, (0, {0, 1, 2}))
            launch.return_value.terminate.assert_called_once()
            launch.return_value.wait.assert_called_once()
            self.assertFalse(Path(env["VERIFIER_SOCKET"]).parent.exists())

    def test_concurrent_first_calls_start_one_private_service(self):
        from concurrent.futures import ThreadPoolExecutor

        env = {k: v for k, v in os.environ.items() if k != service.SOCKET_ENV}
        with patch.dict(os.environ, env, clear=True), patch.object(service, "_default_client", None), \
             patch.object(service, "launch", side_effect=lambda *a: __import__("time").sleep(0.2)) as launch, \
             patch.object(service, "VerifierClient"), patch("atexit.register"):
            with ThreadPoolExecutor(8) as pool:
                clients = list(pool.map(lambda _: service.default_client(), range(8)))
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(len({id(c) for c in clients}), 1)

    def test_evaluation_batches_code_checks_and_retains_sample_order(self):
        task = get_task("leetcode")
        row = problem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "prompts.json"
            save_json(prompts, [{
                "index": i, "ground_truth": task.get_ground_truth(row),
                "prompt": [{"role": "user", "content": row["problem"]}],
            } for i in range(2)])
            for n in (1, 2):
                generations = [[{"text": f"sample {i}/{j}"} for j in range(n)] for i in range(2)]
                checks = [(i % 2 == 0, {"verdict": "PASS" if i % 2 == 0 else "WRONG_ANSWER"})
                          for i in range(2 * n)]
                with patch("pipeline.commands.inference.Generator") as generator, \
                     patch.object(LeetCodeTask, "check_correctness_batch", return_value=checks) as batch:
                    generator.return_value.generate_batched.return_value = generations
                    output = evaluate(
                        "leetcode", "test-model", method_name="no_hint_reference", prompts_path=prompts,
                        output_path=root / f"eval{n}.json", num_samples=n,
                    )
                batch.assert_called_once()
                self.assertEqual(batch.call_args.args[1], [g["text"] for gs in generations for g in gs])
                details = load_json(output)["details"]
                actual = ([d["correct"] for d in details] if n == 1 else
                          [s["correct"] for d in details for s in d["samples"]])
                self.assertEqual(actual, [c for c, _ in checks])

    def test_rl_uses_batch_reward_inside_task_runtime(self):
        from pipeline.commands.training import train_rl

        class LaunchCaptured(Exception):
            pass

        events = []

        @contextmanager
        def runtime(task, env):
            env["VERIFIER_SOCKET"] = "/test/verifier.sock"
            events.append("start")
            try:
                yield
            finally:
                events.append("stop")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "prompts.parquet"
            prompts.touch()
            with patch.object(LeetCodeTask, "rl_runtime", runtime), \
                 patch("subprocess.run", side_effect=LaunchCaptured) as launch, \
                 self.assertRaises(LaunchCaptured):
                train_rl(
                    "leetcode", method_name="sys_2_continue", run_id="test", base_model=str(root / "base"),
                    train_prompts_path=prompts, val_prompts_path=prompts, output_path=root / "output",
                    n_gpus_per_node=1, wandb=False,
                )
            command = launch.call_args.args[0]
            self.assertIn("reward_model.reward_manager=batch", command)
            self.assertIn("+method.params.reward_function=compute_score_hint", command)
            self.assertIn("+method.params.nested_request=True", command)
            self.assertEqual(launch.call_args.kwargs["env"]["VERIFIER_SOCKET"], "/test/verifier.sock")
            self.assertEqual(events, ["start", "stop"])

    def test_executable_verification_and_rl_reward_share_the_service(self):
        row = problem()
        with tempfile.TemporaryDirectory(prefix="leetcode-test-") as directory:
            address = str(Path(directory) / "v.sock")
            cpu = min(os.sched_getaffinity(0))
            proc = service.launch([cpu], address, gold_runs=1, gold_timeout_s=3)
            try:
                client = service.VerifierClient(address)
                self.assertEqual(client.stats()["workers"], [cpu])
                gold = f"</think><answer>{row['gold']}</answer>"
                wrong = gold.replace("return n + 1", "return n + 2")
                with patch.object(service, "default_client", return_value=client):
                    task = get_task("leetcode")
                    gt = task.get_ground_truth(row)
                    checks = task.check_correctness_batch([gt, gt, {"correct": 1}], [gold, wrong, "<answer>1</answer>"])
                    self.assertEqual([c for c, _ in checks], [True, False, True])
                    self.assertEqual(checks[0][1]["tests_passed"], 2)

                    spec = importlib.util.spec_from_file_location(
                        "leetcode_reward", REPO / "verl/recipe/leetcode/reward_function.py",
                    )
                    reward = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(reward)
                    stray_tag = gold.replace("</think>", "</think><think></think>", 1)
                    scores = reward.compute_score(["leetcode"] * 4, [gold, wrong, "unfinished", stray_tag], [gt] * 4)
                    self.assertEqual([s["score"] for s in scores], [1.0, 0.1, 0.0, 0.0])
                    self.assertEqual([s["malformed"] for s in scores], [0.0, 0.0, 1.0, 1.0])
                    hinted = "think <request></request>\n<response>Use addition.</response>\ndone" + gold
                    hint_scores = reward.compute_score_hint(["leetcode"], [hinted], [gt])
                    self.assertAlmostEqual(hint_scores[0]["score"], 0.9)
                    stdio = {
                        **gt, "mode": "stdio", "checker": "tokens", "setup": "", "entry": "",
                        "gold": "print(int(input()) + 1)", "tests": ["1\n", "3\n"],
                        "expected": ['"2\\n"', '"4\\n"'],
                    }
                    stdio_checks = task.check_correctness_batch(
                        [stdio], ["</think><answer>print(int(input()) + 1)</answer>"],
                    )
                    self.assertTrue(stdio_checks[0][0], stdio_checks)
                    self.assertEqual(client.stats()["gold_cached"], 2)
                    self.assertEqual(client.stats()["restarts"], 0)
                client._conn.close()
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()


class LeetCodeCanonicalizeTests(unittest.TestCase):
    def test_sample_records_are_rewritten_rescored_and_pass_rate_recomputed(self):
        from pipeline.tasks.leetcode.canonicalize import canonicalize_dataset

        fenced = "<think>\nplan\n</think>\n```python\nclass Solution: pass\n```"
        open_think = "<think>\nnever closed"
        record = {"index": 0, "ground_truth": "gt", "pass_rate": 0.0, "num_correct_samples": 0,
                  "correct": False, "samples": [
                      {"generation": fenced, "correct": False, "metadata": {"verdict": "MALFORMED"}},
                      {"generation": open_think, "correct": False, "metadata": {"verdict": "MALFORMED"}},
                  ]}
        with patch.object(LeetCodeTask, "check_correctness_batch",
                          return_value=[(True, {"verdict": "PASSED"})]) as check:
            (out,), stats = canonicalize_dataset([record])
        check.assert_called_once()
        self.assertEqual(check.call_args.args[0], ["gt"])
        first, second = out["samples"]
        self.assertIn("<answer>", first["generation"])
        self.assertTrue(first["correct"] and first["canonicalized"])
        self.assertEqual(second["generation"], open_think)
        self.assertEqual((out["pass_rate"], out["num_correct_samples"], out["correct"]), (0.5, 1, True))
        self.assertFalse(record["samples"][0]["correct"])
        self.assertEqual(stats["not_rewritable"], 1)
