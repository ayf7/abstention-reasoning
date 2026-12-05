import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.commands.data import create_prompts
from pipeline.core.io import load_json, load_parquet_records, save_json


class MethodEPromptsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.data_root = Path(self.temp_dir.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.data_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def create_records(self, task_name, split, primitives, num_hints=3, method="method_e"):
        save_json(self.data_root / task_name / "problems" / f"{split}.json", primitives)
        output = create_prompts(
            task_name,
            method_name=method,
            split_name=split,
            num_hints=num_hints,
        )
        self.assertEqual(output.stem, f"{split}__{method}")
        return load_parquet_records(output) if output.suffix == ".parquet" else load_json(output)

    def test_all_splits_expand_every_level_with_unique_indices(self):
        primitives = [
            {
                "index": index,
                "numbers": [1, 2, 3, 4],
                "target": 10,
                "hint_exprs": ["1 + 2", "(1 + 2) + 3", "((1 + 2) + 3) + 4"],
            }
            for index in (0, 1)
        ]
        for split in (
            "sft_train",
            "sft_val",
            "rl_train",
            "rl_val",
            "rl_gen_train",
            "rl_gen_val",
            "rl_ver_train",
            "rl_ver_val",
            "eval",
        ):
            with self.subTest(split=split):
                records = self.create_records("countdown", split, primitives)
                self.assertEqual(len(records), 8)
                self.assertEqual(len({record["index"] for record in records}), 8)
                for source in (0, 1):
                    rows = [r for r in records if r["source_index"] == source]
                    self.assertEqual([r["hint_level"] for r in rows], [0, 1, 2, 3])
                    for row, hint in zip(rows, ["No partial solution", *primitives[source]["hint_exprs"]], strict=True):
                        if split.startswith("rl"):
                            self.assertEqual(row["primitive"]["hint_sequence"], hint)
                            self.assertEqual(row["extra_info"]["index"], row["index"])
                            self.assertNotIn("interaction_kwargs", row["extra_info"])
                        else:
                            self.assertEqual(row["hint_sequence"], hint)
                            self.assertIn(f"Partial Solution: {hint}", row["prompt"][1]["content"])

    def test_hint_levels_cap_at_available_hints_including_no_hints(self):
        primitives = [
            {"index": i, "numbers": [1, 2], "target": 3, "hint_exprs": hints}
            for i, hints in enumerate(([], ["1 + 2"], ["1", "1 + 2", "3"]))
        ]
        records = self.create_records("countdown", "sft_train", primitives, num_hints=2)
        self.assertEqual(
            [(r["source_index"], r["hint_level"]) for r in records],
            [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)],
        )
        self.assertEqual(len({r["index"] for r in records}), len(records))

    def test_math_and_sql_hints_accumulate_using_ac_prompts(self):
        primitive = {
            "index": 4,
            "level": "Level 1",
            "variant": "example",
            "problem": "Example problem",
            "answer": "3",
            "db_id": "example",
            "prefix_hints": {"hint_1": "First step", "hint_2": "Second step"},
        }
        for task in ("math", "sql"):
            with self.subTest(task=task):
                records = self.create_records(task, "sft_train", [primitive])
                self.assertEqual([r["hint_level"] for r in records], [0, 1, 2])
                self.assertEqual(
                    [r["hint_sequence"] for r in records],
                    ["No partial solution", "First step", "First step\nSecond step"],
                )
                e_records = self.create_records(task, "eval", [primitive])
                ac_records = self.create_records(task, "eval", [primitive], method="hint_reference")
                self.assertEqual(e_records, ac_records)

    def test_hint_reference_still_samples_only_two_sft_levels(self):
        primitive = {
            "index": 0,
            "numbers": [1, 2, 3],
            "target": 6,
            "hint_exprs": ["1", "1 + 2", "1 + 2 + 3"],
        }
        records = self.create_records("countdown", "sft_train", [primitive], method="hint_reference")
        self.assertEqual(len(records), 2)
        self.assertEqual(len({r["hint_level"] for r in records}), 2)

    def test_method_f_uses_the_same_all_level_prompts_as_method_e(self):
        primitive = {
            "index": 4,
            "numbers": [1, 2, 3],
            "target": 6,
            "hint_exprs": ["1 + 2", "(1 + 2) + 3"],
        }
        for split in ("sft_train", "rl_train", "rl_val", "eval"):
            with self.subTest(split=split):
                expected = self.create_records("countdown", split, [primitive])
                actual = self.create_records("countdown", split, [primitive], method="method_f")
                self.assertEqual(actual, expected)

    def test_requires_positive_num_hints_like_hint_reference(self):
        primitive = {"index": 0, "numbers": [1, 2], "target": 3}
        for num_hints in (None, -1, 0):
            with self.subTest(num_hints=num_hints), self.assertRaises(ValueError):
                self.create_records("countdown", "sft_train", [primitive], num_hints)


class MethodETrainingConfigTests(unittest.TestCase):
    def test_project_tag_skips_checkpoint_layout_directories(self):
        from pipeline.commands.training import _model_project_tag

        for path, expected in (
            ("Qwen/Qwen3-4B", "qwen3-4b"),
            ("models/countdown/method_ac_sft/qwen2.5-1.5b/model", "qwen2.5-1.5b"),
            ("models/countdown/method_ac_sft/qwen2.5-1.5b/best", "qwen2.5-1.5b"),
            ("models/countdown/method_ac_sft/qwen2.5-1.5b/best/model/", "qwen2.5-1.5b"),
            ("models/math/method_ac_sft/qwen3-4b-up4x/last/model", "qwen3-4b"),
            ("models/math/method_ac_sft/qwen3-4b-up4x/last", "qwen3-4b"),
            ("/path/to/my-model", "my-model"),
        ):
            with self.subTest(path=path):
                self.assertEqual(_model_project_tag(path), expected)

    def test_rl_project_name_handles_resolved_sft_symlink_and_explicit_override(self):
        from pipeline.commands.training import train_rl

        class LaunchCaptured(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "method_ac_sft" / "qwen2.5-1.5b"
            (run / "best").mkdir(parents=True)
            (run / "model").symlink_to("best", target_is_directory=True)
            prompts = root / "prompts.parquet"
            prompts.touch()
            for override in (None, "custom-project"):
                with self.subTest(override=override):
                    with (
                        patch("subprocess.run", side_effect=LaunchCaptured) as launch,
                        self.assertRaises(LaunchCaptured),
                    ):
                        train_rl(
                            "countdown",
                            method_name="method_e",
                            run_id="test",
                            sft_model_path=Path(os.path.relpath(run / "model")),
                            train_prompts_path=prompts,
                            val_prompts_path=prompts,
                            output_path=root / "output",
                            project_name=override,
                            wandb=False,
                        )
                    command = launch.call_args.args[0]
                    expected = override or "countdown-rl-qwen2.5-1.5b"
                    self.assertIn(f"trainer.project_name={expected}", command)
                    self.assertIn(f"actor_rollout_ref.model.path={run / 'best'}", command)

    def test_cli_passes_auxiliary_options(self):
        from pipeline.__main__ import main

        args = [
            "pipeline",
            "train_rl",
            "--task",
            "countdown",
            "--method",
            "method_e",
            "--run-id",
            "test",
            "--success-loss-weight",
            "0.3",
            "--success-interval",
            "20",
            "--no-success-update-backbone",
        ]
        with patch.object(sys, "argv", args), patch("pipeline.commands.train_rl") as train:
            main()
        self.assertEqual(train.call_args.kwargs["success_loss_weight"], 0.3)
        self.assertEqual(train.call_args.kwargs["success_interval"], 20)
        self.assertIs(train.call_args.kwargs["success_update_backbone"], False)

    def test_training_command_uses_method_defaults_and_explicit_overrides(self):
        from pipeline.commands.training import train_rl

        class LaunchCaptured(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "prompts.parquet"
            prompts.touch()
            for method, options, expected in (
                ("method_e", {}, (0.1, 10, True)),
                ("method_f", {}, (1.0, 50, False)),
                (
                    "method_e",
                    {
                        "success_loss_weight": 0.3,
                        "success_interval": 20,
                        "success_update_backbone": False,
                    },
                    (0.3, 20, False),
                ),
                ("hint_reference", {}, None),
                ("sys_2_continue", {}, None),
                ("no_hint_reference", {}, None),
            ):
                with self.subTest(method=method, options=options):
                    with (
                        patch("subprocess.run", side_effect=LaunchCaptured) as launch,
                        self.assertRaises(LaunchCaptured),
                    ):
                        train_rl(
                            "countdown",
                            method_name=method,
                            run_id="test",
                            base_model=str(root / "base"),
                            train_prompts_path=prompts,
                            val_prompts_path=prompts,
                            output_path=root / f"output_{method}",
                            wandb=False,
                            save_best=None,
                            **options,
                        )
                    command = launch.call_args.args[0]
                    reward_name = "compute_score_hint" if method == "sys_2_continue" else "compute_score"
                    if expected is None:  # the core methods run on the RL method registry
                        self.assertIn(f"+method.name={method}", command)
                        self.assertIn(f"+method.params.reward_function={reward_name}", command)
                    else:
                        self.assertIn("actor_rollout_ref.rollout.n=8", command)
                        self.assertIn(f"custom_reward_function.name={reward_name}", command)
                    source = "prompt" if method in {"hint_reference", "method_e", "method_f"} else "rollout"
                    self.assertIn(f"data.hint_metrics_source={source}", command)
                    self.assertIn(f"actor_rollout_ref.actor.use_kl_loss={method != 'method_f'}", command)
                    self.assertEqual("+trainer.save_best=True" in command, method != "method_f")
                    if expected is None:
                        self.assertFalse(any("actor.success_" in arg for arg in command))
                    else:
                        weight, interval, joint = expected
                        self.assertIn(f"actor_rollout_ref.actor.success_loss_weight={weight}", command)
                        self.assertIn(f"actor_rollout_ref.actor.success_interval={interval}", command)
                        self.assertIn(f"actor_rollout_ref.actor.success_update_backbone={joint}", command)

    def test_method_f_defaults_to_trained_ac_and_short_head_only_training(self):
        from pipeline.commands.training import train_rl
        from pipeline.core.method import Method

        class LaunchCaptured(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("rl_train", "rl_val"):
                save_json(root / "countdown" / "problems" / f"{split}.json", [])
                method = Method.load("method_f", "countdown")
                with patch("pipeline.core.method.DATA_ROOT", root):
                    path = method.formatted_path("countdown", split)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            for options, steps, frequency in (({}, 100, 20), ({"total_steps": 30, "test_freq": 5}, 30, 5)):
                with (
                    self.subTest(options=options),
                    patch("pipeline.core.method.DATA_ROOT", root),
                    patch("pipeline.core.method.MODELS_ROOT", root / "models"),
                    patch("subprocess.run", side_effect=LaunchCaptured) as launch,
                    self.assertRaises(LaunchCaptured),
                ):
                    train_rl(
                        "countdown", method_name="method_f", run_id="trained-ac",
                        output_path=root / "output", wandb=False, **options,
                    )
                command = launch.call_args.args[0]
                self.assertIn(f"trainer.total_training_steps={steps}", command)
                self.assertIn(f"trainer.test_freq={frequency}", command)
                self.assertIn(f"actor_rollout_ref.model.path={root}/models/countdown/hint_reference_rl/trained-ac/model", command)
                self.assertIn("actor_rollout_ref.actor.success_only=True", command)
                self.assertIn(f"data.train_files={root}/countdown/problems_with_format/rl_train__method_f.parquet", command)
                self.assertIn(f"data.val_files={root}/countdown/problems_with_format/rl_val__method_f.parquet", command)

    def test_method_f_rejects_joint_training_or_disabled_classifier(self):
        from pipeline.commands.training import train_rl

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for options in ({"success_update_backbone": True}, {"success_loss_weight": 0}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "head-only"):
                    train_rl(
                        "countdown", method_name="method_f", run_id="test",
                        base_model=str(root / "ac"), output_path=root / "output",
                        train_prompts_path=root / "prompts.parquet", wandb=False, **options,
                    )

    def test_resume_preserves_saved_auxiliary_settings(self):
        import yaml

        from pipeline.commands.training import train_rl

        class LaunchCaptured(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / "checkpoints"
            (checkpoints / ".hydra").mkdir(parents=True)
            saved_actor = {
                "success_loss_weight": 0.25,
                "success_interval": 30,
                "success_update_backbone": False,
            }
            config = {
                "actor_rollout_ref": {
                    "model": {"path": str(root / "base")},
                    "actor": saved_actor,
                },
                "trainer": {"experiment_name": "method_e-resume"},
            }
            (checkpoints / ".hydra" / "config.yaml").write_text(yaml.safe_dump(config))
            prompts = root / "prompts.parquet"
            prompts.touch()
            with patch("subprocess.run", side_effect=LaunchCaptured) as launch, self.assertRaises(LaunchCaptured):
                train_rl(
                    "countdown",
                    method_name="method_e",
                    run_id="test",
                    train_prompts_path=prompts,
                    val_prompts_path=prompts,
                    resume_path=checkpoints,
                    wandb=False,
                )
            command = launch.call_args.args[0]
            for name, value in saved_actor.items():
                self.assertIn(f"actor_rollout_ref.actor.{name}={value}", command)


class HintReportingTests(unittest.TestCase):
    def test_prompt_counts_follow_repeated_and_reordered_rollouts_without_changing_scorer_info(self):
        import numpy as np
        import torch

        from verl import DataProto
        from verl.trainer.ppo.metric_utils import (
            compute_hint_metrics,
            compute_validation_hint_metrics,
            hint_metrics_reward_info,
        )

        batch = DataProto.from_dict(
            tensors={"input_ids": torch.zeros(3, 2, dtype=torch.long)},
            non_tensors={"hint_level": np.array([0, 1, 2], dtype=object)},
        ).repeat(2, interleave=True)
        batch.reorder(torch.tensor([4, 1, 5, 2, 0, 3]))
        scorer_info = {"num_hints": [0] * 6, "correct": [True, True, False, False, False, False]}
        reported = hint_metrics_reward_info(batch, scorer_info, "prompt")
        self.assertEqual(reported["num_hints"], [2, 0, 2, 1, 0, 1])
        self.assertEqual(scorer_info["num_hints"], [0] * 6)
        self.assertEqual(reported["correct"], scorer_info["correct"])
        training = compute_hint_metrics(reported["num_hints"], reported["correct"])
        validation = compute_validation_hint_metrics(reported, fixed_hint_levels=True)
        self.assertAlmostEqual(training["rollout/num_hints/pct_1"], 1 / 3)
        self.assertEqual(training["precision/hints_1"], 0)
        self.assertEqual(validation["val/precision/hints_0"], 0.5)
        self.assertEqual(validation["val/accuracy/hint_0"], 0.5)
        self.assertIs(hint_metrics_reward_info(batch, scorer_info, "rollout"), scorer_info)
        interactive = compute_validation_hint_metrics(scorer_info)
        self.assertEqual(interactive["val/rollout/num_hints/pct_0"], 1)
        self.assertAlmostEqual(interactive["val/accuracy/hint_0"], 1 / 3)

    def test_prompt_hint_metrics_fail_for_missing_or_invalid_levels_and_omit_empty_accuracy(self):
        import numpy as np
        import torch

        from verl import DataProto
        from verl.trainer.ppo.metric_utils import compute_validation_hint_metrics, hint_metrics_reward_info

        for levels in (None, [None], [-1], [0.5], [True], [0, 1]):
            with self.subTest(levels=levels):
                batch = DataProto.from_dict(tensors={"input_ids": torch.zeros(1, 2)})
                if levels is not None:
                    batch.non_tensor_batch["hint_level"] = np.array(levels, dtype=object)
                with self.assertRaises(ValueError):
                    hint_metrics_reward_info(batch, {}, "prompt")
        metrics = compute_validation_hint_metrics({"num_hints": [1], "correct": [True]}, fixed_hint_levels=True)
        self.assertNotIn("val/accuracy/hint_0", metrics)
        self.assertEqual(metrics["val/precision/hints_1"], 1)


class MethodELauncherTests(unittest.TestCase):
    def test_method_f_launcher_uses_explicit_ac_model_without_sft(self):
        script = Path(__file__).resolve().parents[1] / "launch_scripts" / "run_train_f.sh"
        stub = """
python() { printf '%s\\n' "$*"; }
export -f python
bash "$1" countdown test "$2" countdown --n-gpus-per-node 4 --tensor-parallel-size 1
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "trained-ac"
            model.mkdir()
            (model / "config.json").touch()
            result = subprocess.run(
                ["bash", "-c", stub, "test", str(script), str(model)],
                cwd=root, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("-m pipeline create_prompts "), 2)
            self.assertNotIn("train_sft", result.stdout)
            command = result.stdout.splitlines()[-1]
            self.assertIn("--method method_f ", command)
            self.assertIn(f"--base-model {model} ", command)
            self.assertIn("--n-gpus-per-node 4", command)
            self.assertIn("--tensor-parallel-size 1", command)
            prompts = root / "data/countdown/problems_with_format"
            prompts.mkdir(parents=True)
            (prompts / "rl_train__method_f.shard000.parquet").touch()
            (prompts / "rl_val__method_f.parquet").touch()
            result = subprocess.run(
                ["bash", "-c", stub, "test", str(script), str(model)],
                cwd=root, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("create_prompts", result.stdout)

    def test_run_name_matches_backbone_mode_without_changing_sft_input(self):
        script = Path(__file__).resolve().parents[1] / "launch_scripts" / "run_train_e.sh"
        stub = """
python() { printf '%s\\n' "$*"; }
export -f python
bash "$1" countdown test unused countdown "$2"
"""
        for mode, suffix, flag in (
            ("", None, None),
            ("true", "joint", "--success-update-backbone"),
            ("false", "head-only", "--no-success-update-backbone"),
            ("invalid", None, None),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                env = {**os.environ, "SUCCESS_UPDATE_BACKBONE": "false" if mode == "true" else "true"}
                result = subprocess.run(
                    ["bash", "-c", stub, "test", str(script), mode],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if suffix is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("must be true or false", result.stderr)
                    self.assertNotIn("-m pipeline", result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    command = next(
                        line for line in result.stdout.splitlines() if line.startswith("-m pipeline train_rl ")
                    )
                    self.assertIn(f"--run-id test-{suffix} ", command)
                    self.assertIn(flag, command.split())
                    self.assertIn("--sft-model models/countdown/hint_reference_sft/test/model", command)

    def test_creates_all_prompts_only_when_a_split_is_missing(self):
        script = Path(__file__).resolve().parents[1] / "launch_scripts" / "run_train_e.sh"
        splits = (
            "sft_train",
            "sft_val",
            "rl_train",
            "rl_val",
            "eval",
            "rl_gen_train",
            "rl_gen_val",
            "rl_ver_train",
            "rl_ver_val",
        )
        stub = """
python() {
  printf '%s\\n' "$*"
  if [[ "$3" == create_prompts && "${FAIL_PROMPTS:-0}" == 1 ]]; then
    return 7
  fi
}
export -f python
bash "$1" countdown test unused countdown true
"""
        for missing, fail in ((set(splits), False), ({"rl_ver_val"}, False), (set(), False), ({"eval"}, True)):
            with self.subTest(missing=missing, fail=fail), tempfile.TemporaryDirectory() as directory:
                prompts = Path(directory) / "data" / "countdown" / "problems_with_format"
                prompts.mkdir(parents=True)
                for split in splits:
                    if split not in missing:
                        extension = "parquet" if split.startswith("rl") else "json"
                        (prompts / f"{split}__method_e.{extension}").touch()
                env = {**os.environ, "NUM_HINTS": "7", "FAIL_PROMPTS": str(int(fail))}
                result = subprocess.run(
                    ["bash", "-c", stub, "test", str(script)],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                calls = [line for line in result.stdout.splitlines() if line.startswith("-m pipeline")]
                if missing:
                    self.assertIn(
                        "-m pipeline create_prompts --task countdown --method method_e "
                        "--data-name countdown --split all --num-hints 7",
                        calls[0],
                    )
                self.assertEqual(len(calls), int(bool(missing)) + int(not fail))
                self.assertEqual(result.returncode, 7 if fail else 0, result.stderr)
                if not fail:
                    self.assertTrue(calls[-1].startswith("-m pipeline train_rl "))
                    self.assertIn("--sft-model models/countdown/hint_reference_sft/test/model", calls[-1])


if __name__ == "__main__":
    unittest.main()
