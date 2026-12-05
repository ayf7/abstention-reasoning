import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PipelineLauncherTests(unittest.TestCase):
    def launch(self, method, *options):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.write_text(
                '#!/bin/bash\nprintf "%s\\n" "$@"\n'
                'case "$3" in\n'
                '  train_sft) echo 12_05 > "$TEST_DATE" ;;\n'
                '  train_rl) echo 12_06 > "$TEST_DATE" ;;\n'
                'esac\n'
            )
            python.chmod(0o755)
            date = Path(directory) / "date"
            date.write_text('#!/bin/bash\ncat "$TEST_DATE"\n')
            date.chmod(0o755)
            clock = Path(directory) / "clock"
            clock.write_text("12_04\n")
            script = {
                "baseline": "run_pipeline_baseline.sh",
                "method_ac": "run_pipeline_ac.sh",
                "method_b": "run_pipeline_b.sh",
            }[method]
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launch_scripts" / script),
                    "math",
                    "qwen3-4b",
                    "Qwen/Qwen3-4B-Base",
                    "math_o3",
                    *options,
                ],
                cwd=ROOT,
                env={
                    **os.environ,
                    "PATH": f"{directory}:{os.environ['PATH']}",
                    "TEST_DATE": str(clock),
                },
                capture_output=True,
                text=True,
                check=True,
            )
        commands = {}
        for command in result.stdout.split("-m\npipeline\n")[1:]:
            args = ["-m", "pipeline", *command.splitlines()]
            commands[args[2]] = args
        return commands

    def test_evaluate_preserves_default_run_ids(self):
        for method, options, expected in (
            ("baseline", (), "qwen3-4b"),
            ("method_ac", ("sft_from=baseline_rl",), "qwen3-4b"),
            ("method_ac", ("sft_from=base",), "qwen3-4b_from_base"),
            ("method_b", (), "qwen3-4b_quad-a0.5_b0.1"),
        ):
            with self.subTest(method=method, options=options):
                args = self.launch(method, *options, "pipeline=evaluate")["evaluate"]
                self.assertEqual(args[args.index("--run-id") + 1], expected)
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_evaluate_uses_exact_dated_run_id(self):
        for method in ("baseline", "method_ac", "method_b"):
            with self.subTest(method=method):
                run_id = f"12_05-{method}-qwen3-4b"
                if method == "method_b":
                    run_id += "_quad-a0.5_b0.1"
                args = self.launch(
                    method, f"run_id={run_id}", "pipeline=evaluate"
                )["evaluate"]
                self.assertEqual(args[:3], ["-m", "pipeline", "evaluate"])
                self.assertEqual(args[args.index("--run-id") + 1], run_id)
                self.assertEqual(args[args.index("--data-name") + 1], "math_o3")
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_training_uses_override_for_sft_output_and_rl_input(self):
        for method in ("baseline", "method_ac", "method_b"):
            with self.subTest(method=method):
                run_id = "custom-sft"
                options = ("sft_from=base",) if method == "method_ac" else ()
                commands = self.launch(
                    method, *options, f"run_id={run_id}", "pipeline=train_sft,train_rl"
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], run_id)
                base_model = (
                    f"models/math_o1/baseline_rl/{run_id}/model"
                    if method == "method_b" else "Qwen/Qwen3-4B-Base"
                )
                self.assertEqual(sft_args[sft_args.index("--base-model") + 1], base_model)
                rl_input_id = f"{run_id}_quad-a0.5_b0.1" if method == "method_b" else run_id
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], rl_input_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/{method}_sft/{run_id}/model",
                )

    def test_evaluate_follows_rl_output_even_when_training_crosses_midnight(self):
        for method, options, default_run_id, rl_suffix in (
            ("baseline", (), "qwen3-4b", ""),
            ("method_ac", ("sft_from=baseline_rl",), "qwen3-4b", ""),
            ("method_ac", ("sft_from=base",), "qwen3-4b_from_base", ""),
            ("method_b", (), "qwen3-4b", "_quad-a0.5_b0.1"),
            (
                "method_b", ("true", "2", "1.25", "0.2", ""),
                "qwen3-4b", "_quad-a1.25_b0.2",
            ),
        ):
            for override in (None, "custom-sft"):
                with self.subTest(method=method, options=options, override=override):
                    run_id = override or default_run_id
                    extra = (f"run_id={override}",) if override else ()
                    commands = self.launch(
                        method, *options, *extra, "pipeline=train_sft,train_rl,evaluate"
                    )
                    sft_args = commands["train_sft"]
                    rl_args = commands["train_rl"]
                    eval_args = commands["evaluate"]
                    self.assertEqual(sft_args[sft_args.index("--run-id") + 1], run_id)
                    self.assertEqual(
                        rl_args[rl_args.index("--sft-model") + 1],
                        f"models/math_o3/{method}_sft/{run_id}/model",
                    )
                    rl_input_id = f"{run_id}{rl_suffix}"
                    self.assertEqual(rl_args[rl_args.index("--run-id") + 1], rl_input_id)
                    rl_output_id = rl_args[rl_args.index("--experiment-name") + 1]
                    self.assertEqual(rl_output_id, f"12_05-{method}-{rl_input_id}")
                    self.assertEqual(
                        eval_args[eval_args.index("--run-id") + 1], rl_output_id
                    )
                    if method == "method_b":
                        alpha, base = ("1.25", "0.2") if options else ("0.5", "0.1")
                        self.assertIn(f"hint_penalty_alpha={alpha}", rl_args)
                        self.assertIn(f"hint_penalty_base={base}", rl_args)
