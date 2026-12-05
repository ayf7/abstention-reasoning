import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.commands.data import create_verification_data
from pipeline.core.io import load_json, load_prompts, save_json, save_parquet
from pipeline.tasks import get_task

REPO = Path(__file__).resolve().parents[1]


class MethodAVerificationDataTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.generations = self.root / "solver.json"
        self.output = self.root / "sft.json"

    def source(self, labels, index=12, hint_level=1):
        return {
            "index": index,
            "source_index": 4,
            "hint_level": hint_level,
            "hint_sequence": "1 + 2" if hint_level else "No partial solution",
            "ground_truth": {"numbers": [1, 2, 3], "target": 6},
            "n_samples": len(labels),
            "n_correct": sum(labels),
            "samples": [
                {"generation": f"rollout {i}", "correct": correct}
                for i, correct in enumerate(labels)
            ],
            "variant": "3_operands",
            "split": "rl_ver_train",
        }

    def create(self, data, **kwargs):
        save_json(self.generations, data)
        create_verification_data(
            "countdown",
            generations_path=self.generations,
            output_path=self.output,
            **kwargs,
        )
        return load_json(self.output)

    def test_retains_all_rollouts_and_both_labels_across_hint_levels(self):
        labels = [True] * 7 + [False] * 3
        sources = [self.source(labels), self.source(labels[::-1], index=13, hint_level=0)]
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                records = self.create({"details": sources} if wrapped else sources)
                self.assertEqual(len(records), 20)
                self.assertEqual([r["index"] for r in records], list(range(20)))
                self.assertEqual([r["label"] for r in records], list(map(int, labels + labels[::-1])))
                for offset, source in ((0, sources[0]), (10, sources[1])):
                    rows = records[offset:offset + 10]
                    self.assertTrue(all(r["prompt"] == rows[0]["prompt"] for r in rows))
                    self.assertIn(source["hint_sequence"], rows[0]["prompt"][1]["content"])
                    for i, record in enumerate(rows):
                        self.assertEqual(record["generation"], f"<answer>{int(source['samples'][i]['correct'])}</answer>")
                        self.assertEqual(record["solver_sample"], source["samples"][i])
                        self.assertEqual(record["sample_index"], i)
                        self.assertEqual(record["prompt_index"], source["index"])
                        self.assertEqual(record["source_index"], 4)
                        self.assertEqual(record["hint_level"], source["hint_level"])
                        self.assertEqual(record["split"], "rl_ver_train")
                self.assertEqual(get_task("countdown").filter_for_sft(records), records)
                self.assertNotEqual(records[0]["prompt"], records[10]["prompt"])

    def test_sample_count_is_configurable_and_uniform_outcomes_are_retained(self):
        sources = [self.source([flag] * 3, index=i) for i, flag in enumerate((True, False))]
        records = self.create({"details": sources}, num_samples=3)
        self.assertEqual([r["label"] for r in records], [1, 1, 1, 0, 0, 0])

    def test_rejects_missing_incomplete_or_inconsistent_rollout_results(self):
        source = self.source([True] * 7 + [False] * 3)
        cases = []
        missing = copy.deepcopy(source)
        del missing["samples"]
        cases.append((missing, "individual samples"))
        incomplete = copy.deepcopy(source)
        incomplete["samples"].pop()
        cases.append((incomplete, "individual samples"))
        for flag in (None, 1, "false"):
            invalid = copy.deepcopy(source)
            invalid["samples"][0]["correct"] = flag
            cases.append((invalid, "correct.*flag"))
        mismatch = copy.deepcopy(source)
        mismatch["n_correct"] = 8
        cases.append((mismatch, "does not match individual"))
        wrong_count = copy.deepcopy(source)
        wrong_count["n_samples"] = 9
        cases.append((wrong_count, "expected num_samples=10"))
        for data, message in cases:
            with self.subTest(message=message, data=data):
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    self.create({"details": [data]})
                self.assertFalse(self.output.exists())

    def test_run_solver_reuses_evaluation_and_expands_individual_rollouts(self):
        source = self.source([True] * 7 + [False] * 3)
        save_json(self.generations, {"details": [source]})
        with patch("pipeline.commands.inference.evaluate") as evaluate:
            create_verification_data(
                "countdown",
                output_path=self.output,
                data_name="countdown",
                run_solver=True,
                solver_run_id="qwen2.5-3b",
                solver_split="rl_ver_train",
                solver_output_path=self.generations,
            )
        evaluate.assert_not_called()
        self.assertEqual([r["label"] for r in load_json(self.output)], [1] * 7 + [0] * 3)

    def test_parquet_hint_metadata_survives_loading_and_evaluation(self):
        from pipeline.commands.inference import copy_source_fields

        path = self.root / "prompts.parquet"
        source = self.source([True] * 10)
        hint_sequence = source.pop("hint_sequence")
        source["primitive"] = {"hint_sequence": hint_sequence}
        save_parquet(path, [source])
        prompt = load_prompts(path, template="{hint_sequence}")[0]
        detail = {}
        copy_source_fields(detail, prompt)
        self.assertEqual(detail["hint_sequence"], hint_sequence)
        self.assertEqual(prompt["prompt"][0]["content"], hint_sequence)

    def test_cached_eval_recovers_exact_hint_text_and_rejects_mismatched_prompts(self):
        source = self.source([True] * 7 + [False] * 3)
        original = copy.deepcopy(source)
        del source["hint_sequence"]
        save_json(self.generations, {"details": [source]})
        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch):
                prompt = copy.deepcopy(original)
                if mismatch:
                    prompt["hint_level"] += 1
                with patch("pipeline.commands.inference.evaluate") as evaluate, \
                     patch("pipeline.commands.data.load_prompts", return_value=[prompt]):
                    kwargs = {
                        "output_path": self.output,
                        "run_solver": True,
                        "solver_run_id": "qwen2.5-3b",
                        "solver_split": "rl_ver_train",
                        "solver_output_path": self.generations,
                    }
                    if mismatch:
                        with self.assertRaisesRegex(ValueError, "metadata does not match"):
                            create_verification_data("countdown", **kwargs)
                    else:
                        create_verification_data("countdown", **kwargs)
                        records = load_json(self.output)
                        self.assertEqual(len(records), 10)
                        self.assertEqual(records[0]["hint_sequence"], original["hint_sequence"])
                        self.assertEqual([r["label"] for r in records], [1] * 7 + [0] * 3)
                    evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
