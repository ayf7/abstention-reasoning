import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import commands
from pipeline.__main__ import main
from pipeline.commands.chaining import chain_results
from pipeline.core.io import load_json, save_json
from pipeline.core.method import Method


REQUEST = "<request></request>"
ANSWER = "<think>done</think><answer>4</answer>"


def sample(generation, correct=False, tokens=1):
    return {
        "generation": generation,
        "correct": correct,
        "token_count": tokens,
        "finish_reason": "stop",
    }


def evaluation(levels, source=7):
    return {
        "model": "existing-checkpoint",
        "timestamp": "original-timestamp",
        "config": {"num_samples": len(levels[0]), "multi_turn": False},
        "details": [
            {
                "index": source * 10 + level,
                "source_index": source,
                "hint_level": level,
                "hint_sequence": f"hints through {level}",
                "variant": "test",
                "level": 2,
                "ground_truth": {"answer": "4"},
                "n_samples": len(samples),
                "n_correct": sum(s["correct"] for s in samples),
                "samples": samples,
            }
            for level, samples in enumerate(levels)
        ],
    }


class ChainingTests(unittest.TestCase):
    def test_pairs_by_sample_index_and_retains_every_visited_generation(self):
        data = evaluation([
            [sample(REQUEST, tokens=10), sample(ANSWER, tokens=11), sample(REQUEST, tokens=12)],
            [sample(ANSWER, True, 20), sample(ANSWER, True, 21), sample(REQUEST, tokens=22)],
            [sample(ANSWER, tokens=30), sample(ANSWER, True, 31), sample(REQUEST, tokens=32)],
        ])
        data["details"].reverse()
        original = copy.deepcopy(data)
        out = chain_results(data, Method.load("sys_1_joint", "leetcode"))
        detail, = out["details"]
        self.assertEqual((detail["index"], detail["n_samples"], detail["n_correct"]), (7, 3, 1))
        chains = detail["samples"]
        self.assertEqual([s["num_hints"] for s in chains], [1, 0, 2])
        self.assertEqual([s["turns"] for s in chains], [2, 1, 3])
        self.assertEqual([s["correct"] for s in chains], [True, False, False])
        self.assertEqual([s["abstained"] for s in chains], [False, False, True])
        self.assertEqual([s["total_token_count"] for s in chains], [30, 11, 66])
        self.assertEqual(chains[0]["generation"], ANSWER)
        self.assertEqual(chains[2]["stop_reason"], "max_hints")
        for i, chained in enumerate(chains):
            self.assertEqual([t["hint_level"] for t in chained["chain"]],
                             list(range(chained["num_hints"] + 1)))
            for turn in chained["chain"]:
                level = turn["hint_level"]
                original_sample = original["details"][2 - level]["samples"][i]
                self.assertEqual(turn["generation"], original_sample["generation"])
                self.assertEqual(turn["sample_index"], i)
                self.assertEqual(turn["source_eval_index"], 70 + level)
                self.assertEqual(turn["hint_sequence"], f"hints through {level}")
                self.assertEqual(turn["token_count"], original_sample["token_count"])
                self.assertEqual(turn["finish_reason"], "stop")
        self.assertEqual(out["metrics"]["total_samples"], 3)
        self.assertAlmostEqual(out["metrics"]["avg_accuracy"], 1 / 3)
        self.assertAlmostEqual(out["metrics"]["abstain_rate"], 1 / 3)
        self.assertAlmostEqual(out["metrics"]["avg_total_token_count"], 107 / 3)
        self.assertEqual(out["hint_metrics"]["avg_hints"], 1)
        self.assertEqual(data, original)

    def test_single_sample_evals_and_both_methods_across_tasks(self):
        for task in ("math", "countdown", "leetcode"):
            for method_name in ("sys_1_joint", "sys_2_rollback"):
                with self.subTest(task=task, method=method_name):
                    request = REQUEST if method_name == "sys_1_joint" else f"reasoning\n{REQUEST}"
                    data = evaluation([[sample(request)], [sample(ANSWER, True)]])
                    for row in data["details"]:
                        row.update(row.pop("samples")[0])
                        del row["n_samples"], row["n_correct"]
                    out = chain_results(data, Method.load(method_name, task))
                    chained, = out["details"][0]["samples"]
                    self.assertTrue(chained["correct"])
                    self.assertEqual(chained["num_hints"], 1)
                    self.assertEqual([t["generation"] for t in chained["chain"]], [request, ANSWER])

    def test_invalid_requests_and_nonrequest_failures_do_not_receive_hints(self):
        for method_name, text in (
            ("sys_1_joint", f"<think>thinking{REQUEST}"),
            ("sys_1_joint", f"{REQUEST} trailing text"),
            ("sys_2_rollback", f"thinking</think>{REQUEST}"),
            ("sys_2_rollback", ""),
            ("sys_2_rollback", "unfinished reasoning"),
        ):
            with self.subTest(method=method_name, text=text):
                data = evaluation([[sample(text)], [sample(ANSWER, True)]])
                out = chain_results(data, Method.load(method_name, "math"))
                chained = out["details"][0]["samples"][0]
                self.assertEqual(chained["num_hints"], 0)
                self.assertFalse(chained["correct"])
                self.assertFalse(chained["abstained"])
                self.assertEqual(len(chained["chain"]), 1)

    def test_other_abstention_methods_can_use_the_same_chainer(self):
        method = Method(name="future_method", template_variant="simple",
                        abstain="after_think", abstain_tag="[HELP]")
        data = evaluation([[sample("thinking</think>[HELP]")], [sample(ANSWER, True)]])
        chained = chain_results(data, method)["details"][0]["samples"][0]
        self.assertEqual(chained["num_hints"], 1)
        self.assertTrue(chained["correct"])

    def test_per_problem_hint_limits_and_explicit_cap(self):
        data = evaluation([[sample(REQUEST)], [sample(REQUEST)], [sample(ANSWER, True)]])
        data["details"].extend(evaluation([[sample(REQUEST)]], source=8)["details"])
        method = Method.load("sys_1_joint", "math")
        for cap, expected in ((None, [2, 0]), (1, [1, 0]), (0, [0, 0])):
            with self.subTest(cap=cap):
                out = chain_results(data, method, cap)
                self.assertEqual([d["samples"][0]["num_hints"] for d in out["details"]], expected)
                self.assertEqual(out["details"][1]["samples"][0]["generation"], REQUEST)
                self.assertTrue(out["details"][1]["samples"][0]["abstained"])
                self.assertEqual(out["details"][0]["samples"][0]["correct"], cap is None)

    def test_invalid_evaluations_fail_instead_of_silently_truncating_chains(self):
        base = evaluation([[sample(REQUEST)], [sample(REQUEST)], [sample(ANSWER, True)]])
        bad_inputs = []
        for missing in (0, 1):
            data = copy.deepcopy(base)
            del data["details"][missing]
            bad_inputs.append((data, "contiguous"))
        data = copy.deepcopy(base)
        data["details"].append(copy.deepcopy(data["details"][0]))
        bad_inputs.append((data, "duplicate"))
        data = copy.deepcopy(base)
        data["details"][1]["samples"].append(sample(REQUEST))
        bad_inputs.append((data, "inconsistent sample counts"))
        data = copy.deepcopy(base)
        data["details"].extend(evaluation([[sample(ANSWER), sample(ANSWER)]], source=8)["details"])
        bad_inputs.append((data, "inconsistent sample counts"))
        data = copy.deepcopy(base)
        del data["details"][0]["source_index"]
        bad_inputs.append((data, "missing source_index"))
        data = copy.deepcopy(base)
        data["details"][0]["samples"] = []
        bad_inputs.append((data, "missing samples"))
        data = copy.deepcopy(base)
        data["config"]["num_samples"] = 2
        bad_inputs.append((data, "config declares"))
        data = copy.deepcopy(base)
        data["config"]["multi_turn"] = True
        bad_inputs.append((data, "fixed-hint"))
        for data, error in bad_inputs:
            with self.subTest(error=error, data=data):
                with self.assertRaisesRegex(ValueError, error):
                    chain_results(data, Method.load("sys_1_joint", "math"))
        with self.assertRaisesRegex(ValueError, "abstention policy"):
            chain_results(base, Method.load("sys_2_continue", "math"))
        with self.assertRaisesRegex(ValueError, "max_hints"):
            chain_results(base, Method.load("sys_1_joint", "math"), -1)

    def test_command_writes_separate_output_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval_10s.json"
            save_json(path, evaluation([[sample(REQUEST)], [sample(ANSWER, True)]]))
            original = path.read_bytes()
            output = commands.chain("leetcode", "sys_1_joint", path)
            self.assertEqual(output, path.with_name("eval_10s_chained.json"))
            self.assertEqual(path.read_bytes(), original)
            results = load_json(output)
            self.assertEqual(results["source_results"], str(path))
            self.assertEqual(results["config"]["pairing"], "sample_index")
            self.assertEqual([t["generation"] for t in results["details"][0]["samples"][0]["chain"]],
                             [REQUEST, ANSWER])
            with self.assertRaisesRegex(ValueError, "overwrite"):
                commands.chain("leetcode", "sys_1_joint", path, path)

    def test_cli_wires_the_offline_chain_command(self):
        with (
            patch.object(sys, "argv", [
                "pipeline", "chain", "--task", "leetcode", "--method", "sys_2_rollback",
                "--results", "eval.json", "--output", "chained.json", "--max-hints", "3",
            ]),
            patch.object(commands, "chain") as chain,
            patch.object(commands, "evaluate") as evaluate,
        ):
            main()
        chain.assert_called_once_with(
            task_name="leetcode", method_name="sys_2_rollback",
            results_path=Path("eval.json"), output_path=Path("chained.json"), max_hints=3,
        )
        evaluate.assert_not_called()
