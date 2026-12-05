import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PipelineAcLauncherTests(unittest.TestCase):
    def launch(self, *options):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            python.chmod(0o755)
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launch_scripts/run_pipeline_ac.sh"),
                    "math",
                    "qwen3-4b",
                    "Qwen/Qwen3-4B-Base",
                    "math_o3",
                    *options,
                ],
                cwd=ROOT,
                env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}"},
                capture_output=True,
                text=True,
                check=True,
            )
        return result.stdout.splitlines()[1:]

    def test_evaluate_preserves_default_run_ids(self):
        for source, expected in (
            ("baseline_rl", "qwen3-4b"),
            ("base", "qwen3-4b_from_base"),
        ):
            with self.subTest(source=source):
                args = self.launch(f"sft_from={source}", "pipeline=evaluate")
                self.assertEqual(args[args.index("--run-id") + 1], expected)
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_evaluate_uses_exact_dated_run_id(self):
        run_id = "12_05-method_ac-qwen3-4b_from_base"
        args = self.launch(
            f"run_id={run_id}", "sft_from=base", "pipeline=evaluate"
        )
        self.assertEqual(args[:3], ["-m", "pipeline", "evaluate"])
        self.assertEqual(args[args.index("--run-id") + 1], run_id)
        self.assertEqual(args[args.index("--data-name") + 1], "math_o3")
        self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_training_uses_override_for_sft_output_and_rl_input(self):
        run_id = "12_05-method_ac-qwen3-4b_from_base"
        args = self.launch(
            "sft_from=base", f"run_id={run_id}", "pipeline=train_sft,train_rl"
        )
        split = args.index("train_rl") - 2
        sft_args, rl_args = args[:split], args[split:]
        self.assertEqual(sft_args[sft_args.index("--run-id") + 1], run_id)
        self.assertEqual(
            sft_args[sft_args.index("--base-model") + 1], "Qwen/Qwen3-4B-Base"
        )
        self.assertEqual(rl_args[rl_args.index("--run-id") + 1], run_id)
        self.assertEqual(
            rl_args[rl_args.index("--sft-model") + 1],
            f"models/math_o3/method_ac_sft/{run_id}/model",
        )
