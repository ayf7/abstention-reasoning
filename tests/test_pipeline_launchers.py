import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHOD_PATHS = ROOT / "launch_scripts" / "lib" / "method_paths.sh"


class PipelineLauncherTests(unittest.TestCase):
    def launch(self, method, *options, task="math", model="qwen3-4b",
               data_name=None, all_commands=False, existing=()):
        """Run a launcher with python/date stubbed, from a scratch working directory.

        Launchers resolve artifact paths relative to the working directory, falling
        back to legacy-named artifacts that exist there; `existing` creates such
        artifacts (relative paths: .json files, otherwise directories) first."""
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
            for relative in existing:
                path = Path(directory) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch() if path.suffix == ".json" else path.mkdir()
            script = {
                "no_hint_reference": "run_pipeline_no_hint_reference.sh",
                "hint_reference": "run_pipeline_hint_reference.sh",
                "sys_2_continue": "run_pipeline_sys_2_continue.sh",
                "method_b_abs": "run_pipeline_b_abs.sh",
                "system_2_rollback": "run_pipeline_system_2_rollback.sh",
            }[method]
            positional = [
                task, model, "Qwen/Qwen3-4B-Base",
                data_name or ("math_o3" if task == "math" else task),
            ]
            if method in ("no_hint_reference", "hint_reference"):
                # Named-argument launcher; the shared run_id= tests mean its SFT run ID.
                positional = [
                    f"{key}={value}"
                    for key, value in zip(("TASK", "MODEL", "HF_MODEL", "DATA_NAME"), positional)
                ]
                options = [
                    "RUN_ID_SFT=" + option.split("=", 1)[1] if option.startswith("run_id=") else option
                    for option in options
                ]
            result = subprocess.run(
                ["bash", str(ROOT / "launch_scripts" / script), *positional, *options],
                cwd=directory,
                env={
                    **os.environ,
                    "PATH": f"{directory}:{os.environ['PATH']}",
                    "TEST_DATE": str(clock),
                },
                capture_output=True,
                text=True,
                check=True,
            )
        commands = [
            ["-m", *command.splitlines()]
            for command in result.stdout.split("-m\n")[1:]
        ]
        if all_commands:
            return commands
        return {
            args[2] if args[1] == "pipeline" else args[1]: args
            for args in commands
        }

    def test_evaluate_preserves_default_run_ids(self):
        for method, options, expected in (
            ("no_hint_reference", (), "12_04-no_hint_reference-qwen3-4b"),
            ("hint_reference", (), "12_04-hint_reference-qwen3-4b"),
            ("sys_2_continue", (), "qwen3-4b_quad-a0.5_b0.1"),
            ("method_b_abs", (), "qwen3-4b"),
        ):
            with self.subTest(method=method, options=options):
                args = self.launch(method, *options, "pipeline=evaluate")["evaluate"]
                self.assertEqual(args[args.index("--run-id") + 1], expected)
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_evaluate_uses_exact_dated_run_id(self):
        for method in ("no_hint_reference", "hint_reference", "sys_2_continue", "method_b_abs"):
            with self.subTest(method=method):
                run_id = f"12_05-{method}-qwen3-4b"
                if method == "sys_2_continue":
                    run_id += "_quad-a0.5_b0.1"
                args = self.launch(
                    method, f"run_id={run_id}", "pipeline=evaluate"
                )["evaluate"]
                self.assertEqual(args[:3], ["-m", "pipeline", "evaluate"])
                self.assertEqual(args[args.index("--run-id") + 1], run_id)
                self.assertEqual(args[args.index("--data-name") + 1], "math_o3")
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_training_uses_override_for_sft_output_and_rl_input(self):
        for method in ("no_hint_reference", "hint_reference", "sys_2_continue", "method_b_abs"):
            with self.subTest(method=method):
                run_id = "custom-sft"
                options = ()
                commands = self.launch(
                    method, *options, f"run_id={run_id}", "pipeline=train_sft,train_rl"
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], run_id)
                if method in ("sys_2_continue", "method_b_abs"):
                    baseline_data = "math_o1" if method == "sys_2_continue" else "math_o3"
                    base_model = f"models/{baseline_data}/no_hint_reference_rl/{run_id}/model"
                else:
                    base_model = "Qwen/Qwen3-4B-Base"
                self.assertEqual(sft_args[sft_args.index("--base-model") + 1], base_model)
                rl_input_id = f"{run_id}_quad-a0.5_b0.1" if method == "sys_2_continue" else run_id
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], rl_input_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/{method}_sft/{run_id}/model",
                )

    def test_evaluate_follows_rl_output_even_when_training_crosses_midnight(self):
        for method, options, default_run_id, rl_suffix in (
            ("sys_2_continue", (), "qwen3-4b", "_quad-a0.5_b0.1"),
            ("method_b_abs", (), "qwen3-4b", ""),
            (
                "sys_2_continue", ("true", "2", "1.25", "0.2", ""),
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
                    if method == "sys_2_continue":
                        alpha, base = ("1.25", "0.2") if options else ("0.5", "0.1")
                        self.assertIn(f"hint_penalty_alpha={alpha}", rl_args)
                        self.assertIn(f"hint_penalty_base={base}", rl_args)

    def test_hint_reference_rl_run_id_defaults_to_sft_run_id(self):
        dated = "12_04-hint_reference-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, dated),
            (("RUN_ID_SFT=custom-sft", "RUN_ID_RL=custom-rl"), "custom-sft", "custom-rl"),
        ):
            with self.subTest(extra=extra):
                commands = self.launch(
                    "hint_reference", *extra, "PIPELINE=train_sft,train_rl,evaluate"
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                eval_args = commands["evaluate"]
                self.assertEqual(
                    sft_args[sft_args.index("--base-model") + 1], "Qwen/Qwen3-4B-Base"
                )
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], sft_id)
                self.assertEqual(sft_args[sft_args.index("--experiment-name") + 1], sft_id)
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], sft_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/hint_reference_sft/{sft_id}/model",
                )
                self.assertEqual(rl_args[rl_args.index("--experiment-name") + 1], rl_id)
                self.assertEqual(eval_args[eval_args.index("--run-id") + 1], rl_id)

    def test_no_hint_reference_rl_run_id_defaults_to_sft_run_id(self):
        dated = "12_04-no_hint_reference-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, dated),
            (("RUN_ID_SFT=custom-sft",), "custom-sft", "custom-sft"),
            (("RUN_ID_RL=custom-rl",), dated, "custom-rl"),
            (("RUN_ID_SFT=custom-sft", "RUN_ID_RL=custom-rl"), "custom-sft", "custom-rl"),
        ):
            with self.subTest(extra=extra):
                commands = self.launch(
                    "no_hint_reference", *extra, "pipeline=train_sft,train_rl,evaluate"
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                eval_args = commands["evaluate"]
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], sft_id)
                self.assertEqual(sft_args[sft_args.index("--experiment-name") + 1], sft_id)
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], sft_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/no_hint_reference_sft/{sft_id}/model",
                )
                self.assertEqual(rl_args[rl_args.index("--experiment-name") + 1], rl_id)
                self.assertEqual(eval_args[eval_args.index("--run-id") + 1], rl_id)

    def test_no_hint_reference_evaluate_only_reads_rl_run_id(self):
        args = self.launch(
            "no_hint_reference", "RUN_ID_RL=11_30-no_hint_reference-qwen3-4b", "PIPELINE=evaluate"
        )["evaluate"]
        self.assertEqual(args[args.index("--run-id") + 1], "11_30-no_hint_reference-qwen3-4b")

    def test_named_arg_launchers_reject_positional_and_missing_args(self):
        for method, args in (
            (method, args)
            for method in ("no_hint_reference", "hint_reference")
            for args in (
            ["math", "qwen3-4b", "Qwen/Qwen3-4B-Base", "math_o3"],
            ["TASK=math", "MODEL=qwen3-4b", "HF_MODEL=Qwen/Qwen3-4B-Base"],
            ["TASK=math", "MODEL=qwen3-4b", "HF_MODEL=Qwen/Qwen3-4B-Base",
             "DATA_NAME=math_o3", "run_id=old"],
            )
        ):
            script = str(ROOT / "launch_scripts" / f"run_pipeline_{method}.sh")
            with self.subTest(method=method, args=args):
                result = subprocess.run(["bash", script, *args], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)

    def test_abstention_pipeline_builds_labelled_sft_and_uses_no_hint_reference_rl(self):
        for task in ("math", "countdown"):
            for model in ("qwen2.5-3b", "qwen3-4b"):
                with self.subTest(task=task, model=model):
                    data_name = "math_o3" if task == "math" else "countdown"
                    commands = self.launch(
                        "method_b_abs",
                        "pipeline=create_prompts,sft_generate,train_sft,train_rl,evaluate",
                        "gen_model=test/teacher", "gpus=2", "num_hints=3",
                        task=task, model=model, all_commands=True,
                    )
                    self.assertEqual(len(commands), 10)
                    prompts_dir = f"data/{data_name}/problems_with_format"
                    dataset_dir = f"data/{data_name}/sft_datasets"
                    prompts = commands[0]
                    self.assertEqual(prompts[:3], ["-m", "pipeline", "create_prompts"])
                    self.assertEqual(prompts[prompts.index("--method") + 1], "method_b_abs")
                    self.assertEqual(prompts[prompts.index("--num-hints") + 1], "3")
                    for split, prompt, generate, build in (
                        ("sft_train", commands[1], commands[3], commands[4]),
                        ("sft_val", commands[2], commands[5], commands[6]),
                    ):
                        self.assertEqual(prompt[prompt.index("--method") + 1], "hint_reference")
                        self.assertEqual(prompt[prompt.index("--split") + 1], split)
                        self.assertIn("--all-hint-levels", prompt)
                        self.assertEqual(
                            generate[generate.index("--prompts") + 1],
                            f"{prompts_dir}/{split}__hint_reference__all_levels.json",
                        )
                        self.assertEqual(generate[generate.index("--model") + 1], "test/teacher")
                        self.assertEqual(generate[generate.index("--sample-strategy") + 1], "all")
                        self.assertEqual(generate[generate.index("--data-parallel-size") + 1], "2")
                        attempts = generate[generate.index("--output") + 1]
                        self.assertEqual(
                            build[:5],
                            ["-m", "scripts.build_abstain_sft", attempts, prompts_dir, dataset_dir],
                        )
                        self.assertEqual(build[build.index("--split") + 1], split)
                        self.assertEqual(build[build.index("--methods") + 1], "method_b_abs")
                    sft, rl, evaluate = commands[7:]
                    self.assertEqual(
                        sft[sft.index("--base-model") + 1],
                        f"models/{data_name}/no_hint_reference_rl/{model}/model",
                    )
                    self.assertEqual(
                        sft[sft.index("--dataset") + 1],
                        f"{dataset_dir}/sft_train__method_b_abs.json",
                    )
                    self.assertEqual("--strip-think-tokens" in sft, model == "qwen3-4b")
                    self.assertEqual(
                        rl[rl.index("--sft-model") + 1],
                        f"models/{data_name}/method_b_abs_sft/{model}/model",
                    )
                    self.assertNotIn("--reward-kwargs", rl)
                    self.assertEqual(
                        evaluate[evaluate.index("--run-id") + 1],
                        f"12_05-method_b_abs-{model}",
                    )

    def test_fixed_reward_pipeline_reuses_sft_and_selects_grpo(self):
        for task in ("math", "countdown"):
            for model in ("qwen2.5-3b", "qwen3-4b"):
                with self.subTest(task=task, model=model):
                    data_name = "math_o3" if task == "math" else task
                    commands = self.launch(
                        "system_2_rollback",
                        "pipeline=create_prompts,sft_generate,train_sft,train_rl,evaluate",
                        "gen_model=test/teacher", "gpus=2", "num_hints=3",
                        task=task, model=model, all_commands=True,
                    )
                    self.assertEqual(len(commands), 10)
                    prompts, generate = commands[0], commands[3]
                    self.assertEqual(prompts[prompts.index("--method") + 1], "method_b_abs")
                    self.assertEqual(prompts[prompts.index("--num-hints") + 1], "3")
                    self.assertEqual(generate[generate.index("--model") + 1], "test/teacher")
                    self.assertEqual(generate[generate.index("--data-parallel-size") + 1], "2")
                    sft, rl, evaluate = commands[7:]
                    self.assertEqual(
                        sft[sft.index("--base-model") + 1],
                        f"models/{data_name}/no_hint_reference_rl/{model}/model",
                    )
                    self.assertEqual(
                        rl[rl.index("--sft-model") + 1],
                        f"models/{data_name}/method_b_abs_sft/{model}/model",
                    )
                    # The RL objective and mid-think position come from the method config.
                    self.assertEqual(rl[rl.index("--method") + 1], "system_2_rollback")
                    self.assertNotIn("--rl-method", rl)
                    self.assertEqual(rl[rl.index("--reward-kwargs") + 1], "abstain_score=0.5")
                    output_id = f"12_05-system_2_rollback-{model}_r0.5"
                    self.assertEqual(rl[rl.index("--experiment-name") + 1], output_id)
                    self.assertEqual(evaluate[evaluate.index("--run-id") + 1], output_id)
                    self.assertEqual(evaluate[evaluate.index("--method") + 1], "system_2_rollback")
                    self.assertEqual(evaluate[evaluate.index("--data-parallel-size") + 1], "2")

    def test_fixed_reward_sft_only_forwards_no_hint_reference_namespace(self):
        for options, namespace in (((), "math_o3"), (("sft_base_data=other",), "other")):
            with self.subTest(options=options):
                commands = self.launch("system_2_rollback", *options, "pipeline=train_sft")
                self.assertEqual(set(commands), {"train_sft"})
                sft = commands["train_sft"]
                self.assertEqual(
                    sft[sft.index("--base-model") + 1],
                    f"models/{namespace}/no_hint_reference_rl/qwen3-4b/model",
                )

    def test_fixed_reward_rl_only_uses_custom_score_and_existing_sft(self):
        commands = self.launch(
            "system_2_rollback", "abstain_score=0.3", "run_id=custom-sft",
            "pipeline=train_rl,evaluate",
        )
        self.assertEqual(set(commands), {"train_rl", "evaluate"})
        rl, evaluate = commands["train_rl"], commands["evaluate"]
        self.assertEqual(rl[rl.index("--reward-kwargs") + 1], "abstain_score=0.3")
        self.assertEqual(
            rl[rl.index("--sft-model") + 1],
            "models/math_o3/method_b_abs_sft/custom-sft/model",
        )
        output_id = "12_04-system_2_rollback-custom-sft_r0.3"
        self.assertEqual(rl[rl.index("--experiment-name") + 1], output_id)
        self.assertEqual(evaluate[evaluate.index("--run-id") + 1], output_id)

    def test_fixed_reward_evaluate_only_uses_exact_existing_run(self):
        # A pre-rename run name; evaluate finds it under method_b_abs_rl/ itself.
        run_id = "12_01-abstain_grpo-qwen3-4b_r0.3"
        commands = self.launch(
            "system_2_rollback", f"run_id={run_id}", "pipeline=evaluate"
        )
        self.assertEqual(set(commands), {"evaluate"})
        evaluate = commands["evaluate"]
        self.assertEqual(evaluate[evaluate.index("--run-id") + 1], run_id)
        self.assertEqual(evaluate[evaluate.index("--method") + 1], "system_2_rollback")

    def test_launchers_fall_back_to_legacy_artifacts_and_prefer_canonical(self):
        legacy_sft = "models/math_o3/method_ac_sft/qwen3-4b"
        canonical_sft = "models/math_o3/hint_reference_sft/qwen3-4b"
        for existing, rl_sft in (
            ((), canonical_sft),
            ((legacy_sft,), legacy_sft),
            ((legacy_sft, canonical_sft), canonical_sft),
        ):
            with self.subTest(existing=existing):
                rl = self.launch(
                    "hint_reference", "RUN_ID_SFT=qwen3-4b", "PIPELINE=train_rl",
                    existing=existing,
                )["train_rl"]
                self.assertEqual(rl[rl.index("--sft-model") + 1], f"{rl_sft}/model")
                self.assertEqual(rl[rl.index("--method") + 1], "hint_reference")

    def test_legacy_prompt_file_is_read_in_place(self):
        prompts_dir = "data/math_o3/problems_with_format"
        legacy = f"{prompts_dir}/sft_train__method_ac__all_levels.json"
        commands = self.launch(
            "method_b_abs", "pipeline=sft_generate", existing=(legacy,), all_commands=True,
        )
        prompts = [c[c.index("--prompts") + 1] for c in commands if "--prompts" in c]
        self.assertEqual(prompts, [legacy, f"{prompts_dir}/sft_val__hint_reference__all_levels.json"])

    def test_bash_legacy_names_mirror_python(self):
        from pipeline.core.method_names import LEGACY_ARTIFACT_NAMES

        case_labels = re.findall(r"^\s+(\w+)\) echo \w+ ;;$", METHOD_PATHS.read_text(), re.M)
        self.assertEqual(set(case_labels), set(LEGACY_ARTIFACT_NAMES))
        names = [*LEGACY_ARTIFACT_NAMES, "method_b_abs", "baseline"]
        result = subprocess.run(
            ["bash", "-c", f'source "{METHOD_PATHS}"; for n in "$@"; do echo "$n=$(legacy_artifact_name "$n")"; done',
             "_", *names],
            capture_output=True, text=True, check=True,
        )
        expected = [f"{n}={LEGACY_ARTIFACT_NAMES.get(n, '')}" for n in names]
        self.assertEqual(result.stdout.splitlines(), expected)
