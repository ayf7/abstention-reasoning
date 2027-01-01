import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PipelineLauncherTests(unittest.TestCase):
    def launch(self, method, *options, task="math", model="qwen3-4b",
               data_name=None, all_commands=False, existing=(), check=True, links=None, inspect=None):
        """Run a launcher with python/date stubbed, from a scratch working directory.

        Launchers resolve artifact paths relative to the working directory; `existing`
        creates artifacts there first (relative paths: .json files, otherwise directories)."""
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.write_text(
                '#!/bin/bash\n'
                'if [[ "$1" == -c ]]; then echo "annotated:$4:$5:$6:$7:$8"; exit; fi\n'
                'printf "%s\\n" "$@"\n'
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
            for relative, target in (links or {}).items():
                path = Path(directory) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target)
            script = {
                "no_hint_reference": "run_pipeline_no_hint_reference.sh",
                "hint_reference": "run_pipeline_hint_reference.sh",
                "sys_2_continue": "run_pipeline_sys_2_continue.sh",
                "sys_2_rollback": "run_pipeline_sys_2_rollback.sh",
                "sys_1_joint": "run_pipeline_sys_1_joint.sh",
                "sys_1_joint_composed": "run_pipeline_sys_1_joint_composed.sh",
                "no_hint_reference_composed": "run_pipeline_no_hint_reference_composed.sh",
                "hint_reference_composed": "run_pipeline_hint_reference_composed.sh",
                "sys_2_continue_composed": "run_pipeline_sys_2_continue_composed.sh",
            }[method]
            values = (
                task, model, "Qwen/Qwen3-4B-Base",
                data_name or ("math_o3" if task == "math" else task),
            )
            positional = [
                f"{key}={value}"
                for key, value in zip(("TASK", "MODEL", "HF_MODEL", "DATA_NAME"), values)
            ]
            # run_id= in the tests means the SFT run ID.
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
            )
            if check:
                result.check_returncode()
            else:
                return result
            if inspect is not None:
                inspect(Path(directory))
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
        ):
            with self.subTest(method=method, options=options):
                args = self.launch(method, *options, "pipeline=evaluate")["evaluate"]
                self.assertEqual(args[args.index("--run-id") + 1], expected)
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_evaluate_uses_exact_dated_run_id(self):
        for method in ("no_hint_reference", "hint_reference"):
            with self.subTest(method=method):
                run_id = f"12_05-{method}-qwen3-4b"
                args = self.launch(
                    method, f"RUN_ID_RL={run_id}", "pipeline=evaluate"
                )["evaluate"]
                self.assertEqual(args[:3], ["-m", "pipeline", "evaluate"])
                self.assertEqual(args[args.index("--run-id") + 1], run_id)
                self.assertEqual(args[args.index("--data-name") + 1], "math_o3")
                self.assertEqual(args[args.index("--model") + 1], "rl")

    def test_training_uses_override_for_sft_output_and_rl_input(self):
        for method in ("no_hint_reference", "hint_reference"):
            with self.subTest(method=method):
                run_id = "custom-sft"
                commands = self.launch(
                    method, f"run_id={run_id}", "pipeline=train_sft,train_rl"
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], run_id)
                self.assertEqual(
                    sft_args[sft_args.index("--base-model") + 1], "Qwen/Qwen3-4B-Base"
                )
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], run_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/{method}_sft/{run_id}/model",
                )

    def test_sft_data_is_named_by_gen_model(self):
        for method in ("no_hint_reference", "hint_reference"):
            for extra, gen in (
                ((), "qwen3-14b"),
                (("GEN_MODEL=Qwen/Qwen3-32B",), "qwen3-32b"),
                (("GEN_MODEL=models/math_o3/hint_reference_rl/12_01-hint_reference-qwen3-4b/model",),
                 "12_01-hint_reference-qwen3-4b"),
            ):
                with self.subTest(method=method, extra=extra):
                    commands = self.launch(
                        method, *extra, "PIPELINE=sft_generate,train_sft", all_commands=True
                    )
                    paths = [f"data/math_o3/sft_datasets/{split}__{method}__{gen}.json"
                             for split in ("sft_train", "sft_val")]
                    generates = [c for c in commands if c[2] == "generate"]
                    self.assertEqual([c[c.index("--output") + 1] for c in generates], paths)
                    sft = next(c for c in commands if c[2] == "train_sft")
                    self.assertEqual(sft[sft.index("--dataset") + 1], paths[0])
                    self.assertEqual(sft[sft.index("--eval-dataset") + 1], paths[1])
    def test_hint_reference_rl_run_id_defaults_to_today(self):
        dated = "12_04-hint_reference-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, dated),
            (("RUN_ID_SFT=11_20-hint_reference-qwen3-4b",), "11_20-hint_reference-qwen3-4b", dated),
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

    def test_no_hint_reference_rl_run_id_defaults_to_today(self):
        dated = "12_04-no_hint_reference-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, dated),
            (("RUN_ID_SFT=11_20-no_hint_reference-qwen3-4b",),
             "11_20-no_hint_reference-qwen3-4b", dated),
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
            for method in ("no_hint_reference", "hint_reference", "sys_2_continue")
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

    def test_launchers_never_read_legacy_artifacts(self):
        for method, legacy in (("no_hint_reference", "baseline"), ("hint_reference", "method_ac"),
                               ("sys_2_continue", "method_b")):
            with self.subTest(method=method):
                rl = self.launch(
                    method, "RUN_ID_SFT=qwen3-4b", "PIPELINE=train_rl",
                    existing=(f"models/math_o3/{legacy}_sft/qwen3-4b/model",),
                )["train_rl"]
                self.assertEqual(
                    rl[rl.index("--sft-model") + 1], f"models/math_o3/{method}_sft/qwen3-4b/model"
                )

    def test_sys_2_continue_pins_run_ids_and_starts_from_no_hint_reference_rl(self):
        init = "models/math_o3/no_hint_reference_rl/12_01-no_hint_reference-qwen3-4b"
        dated = "12_04-sys_2_continue-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, f"{dated}_quad-a1.5_b0.05"),
            (("ALPHA=1", "BASE=0"), dated, f"{dated}_quad-a1_b0"),
            (("RUN_ID_SFT=11_20-sys_2_continue-qwen3-4b",),
             "11_20-sys_2_continue-qwen3-4b", f"{dated}_quad-a1.5_b0.05"),
            (("RUN_ID_SFT=custom-sft", "RUN_ID_RL=custom-rl"), "custom-sft", "custom-rl"),
        ):
            with self.subTest(extra=extra):
                commands = self.launch(
                    "sys_2_continue", "INIT_RUN_ID=12_01-no_hint_reference-qwen3-4b", *extra,
                    "PIPELINE=train_sft,train_rl,evaluate", existing=(f"{init}/model",),
                )
                sft_args, rl_args = commands["train_sft"], commands["train_rl"]
                eval_args = commands["evaluate"]
                self.assertEqual(sft_args[sft_args.index("--base-model") + 1], f"{init}/model")
                self.assertEqual(sft_args[sft_args.index("--run-id") + 1], sft_id)
                self.assertEqual(sft_args[sft_args.index("--experiment-name") + 1], sft_id)
                self.assertEqual(rl_args[rl_args.index("--run-id") + 1], sft_id)
                self.assertEqual(
                    rl_args[rl_args.index("--sft-model") + 1],
                    f"models/math_o3/sys_2_continue_sft/{sft_id}/model",
                )
                self.assertEqual(rl_args[rl_args.index("--experiment-name") + 1], rl_id)
                self.assertEqual(eval_args[eval_args.index("--run-id") + 1], rl_id)

    def test_sys_2_continue_sft_data_is_named_by_gen_model(self):
        init = "models/math_o3/no_hint_reference_rl/12_01-no_hint_reference-qwen3-4b/model"
        for extra, desc in (
            ((), "hintmix-qwen3-14b"),
            (("GEN_MODEL=Qwen/Qwen3-32B", "SFT_DATA_SUFFIX=mix2"), "mix2-qwen3-32b"),
        ):
            with self.subTest(extra=extra):
                commands = self.launch(
                    "sys_2_continue", "INIT_RUN_ID=12_01-no_hint_reference-qwen3-4b", *extra,
                    "PIPELINE=sft_generate,train_sft", existing=(init,), all_commands=True,
                )
                outputs = [c[c.index("--output") + 1] for c in commands
                           if "--hint-schedule" in c]
                self.assertEqual(outputs, [
                    f"data/math_o3/sft_datasets/{split}__sys_2_continue__{desc}.json"
                    for split in ("sft_train", "sft_val")
                ])
                sft = next(c for c in commands if c[2] == "train_sft")
                self.assertEqual(sft[sft.index("--dataset") + 1], outputs[0])
                self.assertEqual(sft[sft.index("--eval-dataset") + 1], outputs[1])

    def test_sys_2_continue_teacher_and_sft_lengths(self):
        init = "models/math_o3/no_hint_reference_rl/12_01-no_hint_reference-qwen3-4b/model"
        for extra, tokens, max_length, tag in (
            ((), "2048", "4096", ""),
            (("MAX_NEW_TOKENS=4096", "SFT_MAX_LENGTH=8192"), "4096", "8192", "-t4096"),
        ):
            with self.subTest(extra=extra):
                commands = self.launch(
                    "sys_2_continue", "INIT_RUN_ID=12_01-no_hint_reference-qwen3-4b", *extra,
                    "PIPELINE=sft_generate,train_sft", existing=(init,), all_commands=True,
                )
                gens = [c for c in commands if c[2] == "generate"]
                self.assertEqual(len(gens), 4)
                self.assertEqual({g[g.index("--max-new-tokens") + 1] for g in gens}, {tokens})
                probes = {g[g.index("--output") + 1] for g in gens if "--no-hints" in g}
                self.assertEqual(probes, {
                    f"data/math_o3/.scratch/{split}__no_hint_reference__probe{tag}.json"
                    for split in ("sft_train", "sft_val")
                })
                self.assertEqual({g[g.index("--hint-schedule") + 1] for g in gens if "--hint-schedule" in g}, probes)
                sft = next(c for c in commands if c[2] == "train_sft")
                self.assertEqual(sft[sft.index("--max-length") + 1], max_length)
                self.assertEqual(sft[sft.index("--dataset") + 1],
                                 f"data/math_o3/sft_datasets/sft_train__sys_2_continue__hintmix-qwen3-14b{tag}.json")

    def test_sys_2_continue_hint_mix_depends_on_data_name(self):
        for data_name, extra, mix, max_hints in (
            ("math_o2", (), "0:0.4,1:0.3,2:0.3", "2"),
            ("countdown_o2", (), "0:0.3,1:0.2,2:0.2,3:0.2,4:0.15,5:0.15", "5"),
            ("countdown_o2", ("HINT_MIX=0:0.5,1:0.2,3:0.3",), "0:0.5,1:0.2,3:0.3", "3"),
        ):
            with self.subTest(data_name=data_name, extra=extra):
                commands = self.launch(
                    "sys_2_continue", *extra, "PIPELINE=sft_generate",
                    data_name=data_name, all_commands=True,
                )
                hinted = [c for c in commands if "--hint-schedule" in c]
                self.assertTrue(hinted)
                for c in hinted:
                    self.assertEqual(c[c.index("--hint-mix") + 1], mix)
                    self.assertEqual(c[c.index("--max-hints") + 1], max_hints)

    def test_sys_2_continue_evaluate_only_reads_rl_run_id(self):
        args = self.launch(
            "sys_2_continue", "RUN_ID_RL=11_30-sys_2_continue-qwen3-4b_quad-a0.5_b0.1",
            "PIPELINE=evaluate",
        )["evaluate"]
        self.assertEqual(
            args[args.index("--run-id") + 1], "11_30-sys_2_continue-qwen3-4b_quad-a0.5_b0.1"
        )

    def test_sys_2_continue_train_sft_requires_existing_init(self):
        for extra in ((), ("INIT_RUN_ID=missing",)):
            with self.subTest(extra=extra):
                result = self.launch(
                    "sys_2_continue", *extra, "PIPELINE=train_sft", check=False
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("no_hint_reference", result.stderr)
                self.assertNotIn("-m\n", result.stdout)


class RollbackPipelineLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    def test_sft_uses_reference_initialization_and_generated_rollback_data(self):
        for task, data_name, extra, teacher in (
            ("math", "math_o2", (), "qwen3-14b"),
            ("countdown", "countdown_o2", ("GEN_MODEL=Qwen/Qwen3-32B",), "qwen3-32b"),
            ("leetcode", "leetcode_o3", (), "qwen3-14b"),
        ):
            init = f"models/{data_name}/hint_reference_rl/reference/model"
            with self.subTest(task=task):
                commands = self.launch(
                    "sys_2_rollback", "INIT_RUN_ID=reference", *extra,
                    "PIPELINE=sft_generate,train_sft", "RESAMPLE_ROUNDS=0",
                    task=task, data_name=data_name, existing=(init,), all_commands=True,
                )
                built = [c[4] for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
                expected = [
                    f"data/{data_name}/sft_datasets/{split}__sys_2_rollback__abstainmix-{teacher}.json"
                    for split in ("sft_train", "sft_val")
                ]
                self.assertEqual(built, expected)
                sft = next(c for c in commands if c[2] == "train_sft")
                self.assertEqual(sft[sft.index("--method") + 1], "sys_2_rollback")
                self.assertEqual(sft[sft.index("--base-model") + 1], init)
                self.assertEqual(sft[sft.index("--dataset") + 1], built[0])
                self.assertEqual(sft[sft.index("--eval-dataset") + 1], built[1])
                self.assertIn("--strip-think-tokens", sft)
                self.assertEqual(sft[sft.index("--max-length") + 1], "4096")
                probes = [c[2] for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
                suffix = "__canonical.json" if task == "leetcode" else "__probe.json"
                self.assertTrue(all(p.endswith(suffix) for p in probes), probes)
                gens = [c for c in commands if c[2] == "generate"]
                self.assertTrue(gens)
                self.assertTrue(all(g[g.index("--max-new-tokens") + 1] == "2048" for g in gens))

    def test_teacher_token_limits_do_not_override_rl_or_evaluation(self):
        for method in ("sys_1_joint", "sys_2_rollback"):
            for task in ("math", "countdown", "leetcode"):
                for options, length in (((), "2048"), (("MAX_NEW_TOKENS=4096",), "4096"),
                                        (("MAX_NEW_TOKENS=6144",), "6144")):
                    with self.subTest(method=method, task=task, length=length):
                        commands = self.launch(
                            method, *options, "RESAMPLE_ROUNDS=0", "CALIBRATE=0",
                            "PIPELINE=sft_generate,train_rl,evaluate",
                            task=task, all_commands=True,
                        )
                        for args in commands:
                            if args[2] == "generate":
                                self.assertEqual(args[args.index("--max-new-tokens") + 1], length)
                        rl = next(c for c in commands if c[2] == "train_rl")
                        self.assertFalse(any("max_response_length=" in arg for arg in rl))
                        self.assertNotIn("--max-response-length", rl)
                        ev = next(c for c in commands if c[2] == "evaluate")
                        self.assertNotIn("--max-new-tokens", ev)

    def test_all_launchers_delegate_eval_limits_to_saved_training_config(self):
        for method in (
            "no_hint_reference", "hint_reference", "sys_2_continue",
            "sys_1_joint", "sys_2_rollback",
            "no_hint_reference_composed", "hint_reference_composed",
        ):
            for task in ("math", "countdown", "leetcode"):
                if method.endswith("_composed") and task == "leetcode":
                    continue
                with self.subTest(method=method, task=task):
                    options = ("THINK_BUDGET=3072",) if method == "sys_2_continue" else ()
                    args = self.launch(method, *options, "PIPELINE=evaluate", task=task)["evaluate"]
                    self.assertNotIn("--max-new-tokens", args)

    def test_token_lengths_are_passed_explicitly_and_tag_sft_data(self):
        init = "models/leetcode_o3/hint_reference_rl/reference/model"
        commands = self.launch(
            "sys_2_rollback", "INIT_RUN_ID=reference", "RESAMPLE_ROUNDS=0",
            "MAX_NEW_TOKENS=4096", "SFT_MAX_LENGTH=6656",
            "PIPELINE=sft_generate,train_sft,evaluate",
            task="leetcode", data_name="leetcode_o3", existing=(init,), all_commands=True,
        )
        gens = [c for c in commands if c[2] == "generate"]
        self.assertEqual({g[g.index("--max-new-tokens") + 1] for g in gens}, {"4096"})
        probes = [c[2] for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
        self.assertTrue(all(p.startswith("data/leetcode_o3/.scratch/sys_2_rollback_probe-t4096/") for p in probes))
        sft = next(c for c in commands if c[2] == "train_sft")
        self.assertEqual(sft[sft.index("--max-length") + 1], "6656")
        self.assertEqual(
            sft[sft.index("--dataset") + 1],
            "data/leetcode_o3/sft_datasets/sft_train__sys_2_rollback__abstainmix-qwen3-14b-t4096.json",
        )

    def test_checkpoint_handoffs_pin_default_ids_and_preserve_independent_overrides(self):
        dated = "12_04-sys_2_rollback-qwen3-4b"
        for extra, sft_id, rl_id in (
            ((), dated, f"{dated}_r0.5"),
            (("ABSTAIN_SCORE=0.7",), dated, f"{dated}_r0.7"),
            (("RUN_ID_SFT=older-sft",), "older-sft", f"{dated}_r0.5"),
            (("RUN_ID_RL=custom-rl",), dated, "custom-rl"),
            (("RUN_ID_SFT=custom-sft", "RUN_ID_RL=custom-rl"), "custom-sft", "custom-rl"),
        ):
            init = "models/math_o2/hint_reference_rl/reference/model"
            ref_eval = "models/math_o2/hint_reference_rl/reference/evals/rl_val_10s.json"
            with self.subTest(extra=extra):
                commands = self.launch(
                    "sys_2_rollback", "INIT_RUN_ID=reference", *extra,
                    "PIPELINE=train_sft,train_rl,evaluate", data_name="math_o2",
                    existing=(init, ref_eval),
                )
                sft, rl, evaluation = (commands[c] for c in ("train_sft", "train_rl", "evaluate"))
                self.assertEqual(sft[sft.index("--run-id") + 1], sft_id)
                self.assertEqual(sft[sft.index("--experiment-name") + 1], sft_id)
                self.assertEqual(rl[rl.index("--run-id") + 1], sft_id)
                self.assertEqual(
                    rl[rl.index("--sft-model") + 1],
                    f"models/math_o2/sys_2_rollback_sft/{sft_id}/model",
                )
                self.assertEqual(rl[rl.index("--experiment-name") + 1], rl_id)
                self.assertEqual(evaluation[evaluation.index("--run-id") + 1], rl_id)
                self.assertEqual(evaluation[evaluation.index("--model") + 1], "rl")

    def test_separate_rl_and_evaluation_invocations_use_exact_ids(self):
        commands = self.launch(
            "sys_2_rollback", "RUN_ID_SFT=older-sft", "CALIBRATE=0", "PIPELINE=train_rl",
        )
        rl = commands["train_rl"]
        self.assertEqual(
            rl[rl.index("--sft-model") + 1], "models/math_o3/sys_2_rollback_sft/older-sft/model",
        )
        for extra, expected in (
            ((), "12_04-sys_2_rollback-qwen3-4b_r0.5"),
            (("run_id_rl=11_30-existing-rl",), "11_30-existing-rl"),
        ):
            with self.subTest(extra=extra):
                args = self.launch("sys_2_rollback", *extra, "pipeline=evaluate")["evaluate"]
                self.assertEqual(args[args.index("--run-id") + 1], expected)

    def test_sft_reference_namespace_override_and_prerequisite_checks(self):
        init = "models/reference-data/hint_reference_rl/reference/model"
        commands = self.launch(
            "sys_2_rollback", "INIT_RUN_ID=reference", "INIT_DATA_NAME=reference-data",
            "PIPELINE=train_sft", model="qwen2.5-3b", data_name="math_o2", existing=(init,),
        )
        sft = commands["train_sft"]
        self.assertEqual(sft[sft.index("--base-model") + 1], init)
        self.assertNotIn("--strip-think-tokens", sft)
        for extra in ((), ("INIT_RUN_ID=missing",)):
            with self.subTest(extra=extra):
                result = self.launch(
                    "sys_2_rollback", *extra, "PIPELINE=create_prompts,train_sft", check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("hint_reference", result.stderr)
                self.assertNotIn("-m\n", result.stdout)

    def test_rejects_positional_missing_and_legacy_options(self):
        for args in (
            ["math", "qwen3-4b", "Qwen/Qwen3-4B-Base", "math_o2"],
            ["TASK=math", "MODEL=qwen3-4b", "HF_MODEL=Qwen/Qwen3-4B-Base"],
            ["TASK=math", "MODEL=qwen3-4b", "HF_MODEL=Qwen/Qwen3-4B-Base",
             "DATA_NAME=math_o2", "run_id=old"],
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(ROOT / "launch_scripts/run_pipeline_sys_2_rollback.sh"), *args],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("-m\n", result.stdout)


class Sys1JointPipelineLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    def test_all_stages_use_joint_artifacts_and_reference_initialization_across_tasks(self):
        for task, data_name in (("math", "math_o3"), ("countdown", "countdown_o2"), ("leetcode", "leetcode_o3")):
            init = f"models/{data_name}/hint_reference_rl/reference/model"
            with self.subTest(task=task):
                commands = self.launch(
                    "sys_1_joint", "INIT_RUN_ID=reference", "RESAMPLE_ROUNDS=0",
                    "PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate",
                    task=task, data_name=data_name, all_commands=True,
                    existing=(init, f"models/{data_name}/hint_reference_rl/reference/evals/rl_val_10s.json"),
                )
                creates = [c for c in commands if c[2] == "create_prompts"]
                self.assertEqual([c[c.index("--method") + 1] for c in creates],
                                 ["sys_1_joint", "hint_reference", "hint_reference"])
                builders = [c for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
                self.assertEqual(len(builders), 2)
                for split, builder in zip(("sft_train", "sft_val"), builders):
                    self.assertEqual(builder[builder.index("--method") + 1], "sys_1_joint")
                    self.assertEqual(builder[4],
                                     f"data/{data_name}/sft_datasets/{split}__sys_1_joint__abstainmix-qwen3-14b.json")
                    self.assertEqual(builder[builder.index("--hint-mix") + 1], "0:0.7,1:0.3")
                    self.assertTrue(builder[2].endswith("__canonical.json" if task == "leetcode" else "__probe.json"))
                sft = next(c for c in commands if c[2] == "train_sft")
                rl = next(c for c in commands if c[2] == "train_rl")
                ev = next(c for c in commands if c[2] == "evaluate")
                dated = "12_04-sys_1_joint-qwen3-4b"
                self.assertEqual(sft[sft.index("--base-model") + 1], init)
                self.assertEqual(sft[sft.index("--dataset") + 1], builders[0][4])
                self.assertEqual(sft[sft.index("--eval-dataset") + 1], builders[1][4])
                self.assertEqual(rl[rl.index("--sft-model") + 1],
                                 f"models/{data_name}/sys_1_joint_sft/{dated}/model")
                self.assertEqual(rl[rl.index("--experiment-name") + 1], f"{dated}_r0.5")
                self.assertEqual(ev[ev.index("--run-id") + 1], f"{dated}_r0.5")
                self.assertEqual(ev[ev.index("--model") + 1], "rl")

    def test_token_lengths_are_passed_explicitly_and_tag_sft_data(self):
        init = "models/leetcode_o3/hint_reference_rl/reference/model"
        commands = self.launch(
            "sys_1_joint", "INIT_RUN_ID=reference", "RESAMPLE_ROUNDS=0",
            "MAX_NEW_TOKENS=4096", "SFT_MAX_LENGTH=6656",
            "PIPELINE=create_prompts,sft_generate,train_sft,evaluate",
            task="leetcode", data_name="leetcode_o3", existing=(init,), all_commands=True,
        )
        gens = [c for c in commands if c[2] == "generate"]
        self.assertEqual({g[g.index("--max-new-tokens") + 1] for g in gens}, {"4096"})
        builders = [c for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
        probe_dir = "data/leetcode_o3/.scratch/sys_1_joint_probe-t4096/"
        self.assertTrue(all(b[2].startswith(probe_dir) and b[2].endswith("__canonical.json") for b in builders))
        creates = [c for c in commands if c[2] == "create_prompts" and "--output" in c]
        self.assertTrue(all(c[c.index("--output") + 1] == probe_dir.rstrip("/") for c in creates))
        sft = next(c for c in commands if c[2] == "train_sft")
        self.assertEqual(sft[sft.index("--max-length") + 1], "6656")
        self.assertEqual(sft[sft.index("--dataset") + 1], builders[0][4])
        self.assertEqual(builders[0][4],
                         "data/leetcode_o3/sft_datasets/sft_train__sys_1_joint__abstainmix-qwen3-14b-t4096.json")

    def test_local_checkpoint_teacher_names_sft_data_by_run_folder(self):
        teacher = "models/leetcode_o3/hint_reference_rl/12_08-hint_reference-qwen3-4b/model"
        for method in ("sys_1_joint", "sys_2_rollback"):
            with self.subTest(method=method):
                commands = self.launch(
                    method, f"GEN_MODEL={teacher}", "MAX_NEW_TOKENS=4096", "RESAMPLE_ROUNDS=0",
                    "PIPELINE=sft_generate", task="leetcode", data_name="leetcode_o3", all_commands=True,
                )
                gens = [c for c in commands if c[2] == "generate"]
                self.assertTrue(gens and all(g[g.index("--model") + 1] == teacher for g in gens))
                builders = [c for c in commands if c[1] == "scripts.build_sys_2_rollback_sft"]
                self.assertEqual(builders[0][4], f"data/leetcode_o3/sft_datasets/sft_train__{method}"
                                 "__abstainmix-12_08-hint_reference-qwen3-4b-t4096.json")

    def test_independent_run_overrides_and_reward_reach_rl_and_evaluation(self):
        commands = self.launch(
            "sys_1_joint", "RUN_ID_SFT=old-sft", "RUN_ID_RL=chosen-rl", "ABSTAIN_SCORE=0.7",
            "CALIBRATE=0", "PIPELINE=train_rl,evaluate",
        )
        rl, ev = commands["train_rl"], commands["evaluate"]
        self.assertEqual(rl[rl.index("--sft-model") + 1], "models/math_o3/sys_1_joint_sft/old-sft/model")
        self.assertEqual(rl[rl.index("--reward-kwargs") + 1], "abstain_score=0.7")
        self.assertEqual(rl[rl.index("--experiment-name") + 1], "chosen-rl")
        self.assertEqual(ev[ev.index("--run-id") + 1], "chosen-rl")
        args = self.launch("sys_1_joint", "RUN_ID_RL=existing", "PIPELINE=evaluate")["evaluate"]
        self.assertEqual(args[args.index("--run-id") + 1], "existing")

    def test_reference_prerequisites_fail_before_running_any_stage(self):
        for extra in ((), ("INIT_RUN_ID=missing",)):
            with self.subTest(extra=extra):
                result = self.launch("sys_1_joint", *extra, "PIPELINE=create_prompts,train_sft", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("hint_reference", result.stderr)
                self.assertNotIn("-m\n", result.stdout)
        init = "models/reference-data/hint_reference_rl/reference/model"
        sft = self.launch(
            "sys_1_joint", "INIT_RUN_ID=reference", "INIT_DATA_NAME=reference-data", "PIPELINE=train_sft",
            model="qwen2.5-3b", existing=(init,),
        )["train_sft"]
        self.assertEqual(sft[sft.index("--base-model") + 1], init)
        self.assertNotIn("--strip-think-tokens", sft)



class Sys1JointComposedPipelineLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    def test_all_stages_are_composed_and_start_from_hint_reference_composed(self):
        for task, data_name in (("math", "math_o2"), ("countdown", "countdown_o2"), ("leetcode", "leetcode_o4")):
            init = f"models/{data_name}/hint_reference_composed_rl/ref/model"
            with self.subTest(task=task):
                commands = self.launch(
                    "sys_1_joint_composed", "INIT_RUN_ID=ref", "RESAMPLE_ROUNDS=0",
                    "PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate,chain",
                    task=task, data_name=data_name, all_commands=True,
                    existing=(init, f"models/{data_name}/hint_reference_composed_rl/ref/evals/rl_val_k2_10s.json"))
                creates = [c for c in commands if c[2] == "create_prompts"]
                self.assertEqual([c[c.index("--method") + 1] for c in creates],
                                 ["sys_1_joint_composed", "no_hint_reference", "no_hint_reference"])
                self.assertIn("--compose-k", creates[0])
                probes = [c for c in commands if c[2] == "generate"]
                self.assertEqual([c[c.index("--method") + 1] for c in probes], ["no_hint_reference"] * 2)
                builders = [c for c in commands if c[1] == "scripts.build_sys_1_joint_composed_sft"]
                self.assertEqual(len(builders), 2)
                for split, builder in zip(("sft_train", "sft_val"), builders):
                    self.assertEqual(builder[3], f"data/{data_name}/problems_with_format/"
                                                 f"{split}__sys_1_joint_composed__k2.json")
                    self.assertEqual(builder[4], f"data/{data_name}/sft_datasets/"
                                                 f"{split}__sys_1_joint_composed__k2__abstainmix-qwen3-14b.json")
                    self.assertEqual(builder[builder.index("--split") + 1], split)
                    self.assertTrue(builder[2].endswith("__canonical.json" if task == "leetcode" else "__probe.json"))
                sft = next(c for c in commands if c[2] == "train_sft")
                rl = next(c for c in commands if c[2] == "train_rl")
                ev = next(c for c in commands if c[2] == "evaluate")
                ch = next(c for c in commands if c[2] == "chain")
                self.assertEqual(sft[sft.index("--base-model") + 1], init)
                for command in (sft, rl, ev):
                    self.assertEqual(command[command.index("--compose-k") + 1], "2")
                rl_id = "12_04-sys_1_joint_composed-qwen3-4b-k2_r0.5-mean"
                self.assertEqual(rl[rl.index("--experiment-name") + 1], rl_id)
                self.assertEqual(rl[rl.index("--max-prompt-length") + 1], "4096")
                self.assertIn("compose_aggregate=mean", rl)
                self.assertIn("abstain_score=0.5", rl)
                self.assertIn("--save-hint-pareto", rl)
                self.assertEqual(ev[ev.index("--run-id") + 1], rl_id)
                self.assertEqual(ch[ch.index("--results") + 1],
                                 f"models/{data_name}/sys_1_joint_composed_rl/{rl_id}/evals/eval_k2_10s.json")
                self.assertEqual(ch[ch.index("--max-hints") + 1], "2")


class HintTargetLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch
    REF = "models/math_o2/hint_reference_rl/{run}/evals/rl_val_10s{tag}.json"

    def ref_eval(self, run="reference", tag=""):
        return self.REF.format(run=run, tag=tag)

    def stages(self, commands):
        return [c[2] if c[1] == "pipeline" else c[1] for c in commands]

    def test_abstainers_annotate_rl_val_right_before_train_rl(self):
        for method in ("sys_2_rollback", "sys_1_joint"):
            for extra, run, tokens, threshold in (
                (("INIT_RUN_ID=reference",), "reference", "2048", "0.5"),
                (("INIT_RUN_ID=reference", "HINT_REF_RUN_ID=other", "HINT_REF_TOKENS=4096",
                  "HINT_REF_THRESHOLD=0.3"), "other", "4096", "0.3"),
                (("INIT_RUN_ID=x", "INIT_DATA_NAME=elsewhere", "HINT_REF_RUN_ID=reference"),
                 "reference", "2048", "0.5"),
            ):
                with self.subTest(method=method, extra=extra):
                    tag = "" if tokens == "2048" else f"_t{tokens}"
                    commands = self.launch(
                        method, *extra, "PIPELINE=create_prompts,train_rl,evaluate",
                        data_name="math_o2", existing=(self.ref_eval(run, tag),), all_commands=True,
                    )
                    stages = self.stages(commands)
                    i = stages.index("annotate_val")
                    self.assertEqual(stages[i + 1], "train_rl")
                    self.assertLess(max(j for j, s in enumerate(stages) if s == "create_prompts"), i)
                    args = commands[i]
                    for flag, value in (("--task", "math"), ("--method", method),
                                        ("--data-name", "math_o2"), ("--ref-run-id", run),
                                        ("--ref-max-new-tokens", tokens), ("--threshold", threshold)):
                        self.assertEqual(args[args.index(flag) + 1], value)
                    train = commands[i + 1]
                    self.assertEqual(train[train.index("--val-prompts") + 1],
                                     f"annotated:{method}:math_o2:{run}:{tokens}:{threshold}")
                    self.assertIn("--save-hint-pareto", train)
                    self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=4", train)

    def test_abstainers_fail_fast_without_reference_and_calibrate_0_skips(self):
        for method in ("sys_2_rollback", "sys_1_joint"):
            for extra, message in (
                (("INIT_RUN_ID=reference",), "python -m pipeline evaluate"),
                (("INIT_RUN_ID=reference", "HINT_REF_TOKENS=4096"), "rl_val_10s_t4096.json"),
                ((), "HINT_REF_RUN_ID"),
                (("INIT_RUN_ID=reference", "INIT_DATA_NAME=elsewhere"), "HINT_REF_RUN_ID"),
                (("INIT_RUN_ID=reference", "CALIBRATE=yes"), "CALIBRATE"),
            ):
                with self.subTest(method=method, extra=extra):
                    result = self.launch(
                        method, *extra, "PIPELINE=create_prompts,train_rl",
                        data_name="math_o2", check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("-m\n", result.stdout)
            with self.subTest(method=method, calibrate=0):
                commands = self.launch(
                    method, "INIT_RUN_ID=reference", "CALIBRATE=0", "PIPELINE=train_rl",
                    data_name="math_o2", all_commands=True,
                )
                self.assertEqual(self.stages(commands), ["train_rl"])
                self.assertNotIn("--save-hint-pareto", commands[0])
                self.assertNotIn("--val-prompts", commands[0])
                self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=1", commands[0])
            with self.subTest(method=method, without_train_rl=True):
                commands = self.launch(method, "PIPELINE=evaluate", data_name="math_o2", all_commands=True)
                self.assertEqual(self.stages(commands), ["evaluate"])

    def test_sys_2_continue_annotates_only_when_reference_is_given(self):
        commands = self.launch(
            "sys_2_continue", "PIPELINE=train_rl,evaluate", data_name="math_o2", all_commands=True,
        )
        self.assertEqual(self.stages(commands), ["train_rl", "evaluate"])
        self.assertNotIn("--save-hint-pareto", commands[0])
        self.assertNotIn("--val-prompts", commands[0])
        self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=1", commands[0])
        commands = self.launch(
            "sys_2_continue", "HINT_REF_RUN_ID=reference", "PIPELINE=train_rl,evaluate",
            data_name="math_o2", existing=(self.ref_eval(),), all_commands=True,
        )
        self.assertEqual(self.stages(commands), ["annotate_val", "train_rl", "evaluate"])
        self.assertEqual(commands[0][commands[0].index("--method") + 1], "sys_2_continue")
        self.assertEqual(commands[1][commands[1].index("--val-prompts") + 1],
                         "annotated:sys_2_continue:math_o2:reference:2048:0.5")
        self.assertIn("--save-hint-pareto", commands[1])
        self.assertIn("--save-hint-bests", commands[1])
        self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=4", commands[1])
        result = self.launch(
            "sys_2_continue", "HINT_REF_RUN_ID=missing", "PIPELINE=train_rl",
            data_name="math_o2", check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("python -m pipeline evaluate", result.stderr)
        self.assertNotIn("-m\n", result.stdout)

    def test_sys_2_continue_composed_annotates_from_composed_reference_only_when_given(self):
        method = "sys_2_continue_composed"
        commands = self.launch(method, "PIPELINE=train_rl,evaluate", data_name="math_o2", all_commands=True)
        self.assertEqual(self.stages(commands), ["train_rl", "evaluate"])
        self.assertNotIn("--save-hint-pareto", commands[0])
        self.assertNotIn("--val-prompts", commands[0])
        self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=1", commands[0])
        for extra, tokens, tag in (((), "4096", ""), (("HINT_REF_TOKENS=8192",), "8192", "_t8192")):
            with self.subTest(extra=extra):
                ref = f"models/math_o2/hint_reference_composed_rl/reference/evals/rl_val_k2_10s{tag}.json"
                commands = self.launch(
                    method, "HINT_REF_RUN_ID=reference", *extra, "PIPELINE=train_rl,evaluate",
                    data_name="math_o2", existing=(ref,), all_commands=True,
                )
                self.assertEqual(self.stages(commands), ["annotate_val", "train_rl", "evaluate"])
                annotate, train = commands[0], commands[1]
                for flag, value in (("--method", method), ("--compose-k", "2"), ("--ref-run-id", "reference"),
                                    ("--ref-max-new-tokens", tokens), ("--threshold", "0.5")):
                    self.assertEqual(annotate[annotate.index(flag) + 1], value)
                self.assertEqual(train[train.index("--val-prompts") + 1],
                                 f"annotated:{method}:math_o2:reference:{tokens}:0.5")
                self.assertIn("--save-hint-pareto", train)
                self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=4", train)
        result = self.launch(method, "HINT_REF_RUN_ID=missing", "PIPELINE=train_rl",
                             data_name="math_o2", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rl_val_k2_10s.json", result.stderr)
        self.assertIn("--method hint_reference_composed --compose-k 2", result.stderr)
        self.assertNotIn("-m\n", result.stdout)


class EvalAllCheckpointsLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    def run_dir(self, method):
        return f"models/math_o2/{method}_rl/run"

    def test_default_evaluates_only_the_rl_model(self):
        for method in ("sys_2_continue", "sys_2_rollback", "sys_1_joint"):
            with self.subTest(method=method):
                run = self.run_dir(method)
                commands = self.launch(
                    method, "RUN_ID_RL=run", "PIPELINE=evaluate", data_name="math_o2",
                    existing=(f"{run}/best", f"{run}/last"), all_commands=True,
                )
                self.assertEqual([c[c.index("--model") + 1] for c in commands], ["rl"])

    def test_eval_all_ckpts_evaluates_each_distinct_checkpoint_and_links_aliases(self):
        for method in ("sys_2_continue", "sys_2_rollback", "sys_1_joint"):
            with self.subTest(method=method):
                run = self.run_dir(method)
                links = {}
                commands = self.launch(
                    method, "RUN_ID_RL=run", "EVAL_ALL_CKPTS=1", "PIPELINE=evaluate", data_name="math_o2",
                    existing=(f"{run}/best", f"{run}/last", f"{run}/best_hint_0",
                              f"{run}/hint_pareto/global_step_20", f"{run}/hint_pareto/global_step_40"),
                    links={f"{run}/hint_pareto/global_step_60": "../best",
                           f"{run}/best_combined": "best_hint_0",
                           f"{run}/best_hint_acc": "hint_pareto/global_step_40"},
                    inspect=lambda d: links.update(
                        (p.name, os.readlink(p)) for p in (d / run / "evals").iterdir() if p.is_symlink()),
                    all_commands=True,
                )
                labels = ("best_hint_0", "hint_pareto/global_step_20", "hint_pareto/global_step_40", "last")
                self.assertEqual([c[c.index("--model") + 1] for c in commands],
                                 ["rl"] + [f"{run}/{label}" for label in labels])
                self.assertEqual([c[c.index("--output") + 1] for c in commands[1:]],
                                 [f"{run}/evals/eval_10s__{label.replace('/', '-')}.json" for label in labels])
                for command in commands[1:]:
                    for flag, value in (("--method", method), ("--run-id", "run"), ("--num-samples", "10")):
                        self.assertEqual(command[command.index(flag) + 1], value)
                self.assertEqual(links, {
                    "eval_10s__best_combined.json": "eval_10s__best_hint_0.json",
                    "eval_10s__hint_pareto-global_step_60.json": "eval_10s.json",
                    "eval_10s__best_hint_acc.json": "eval_10s__hint_pareto-global_step_40.json",
                })

    def test_composed_eval_all_ckpts_names_evals_by_k(self):
        method = "sys_2_continue_composed"
        run = self.run_dir(method)
        commands = self.launch(
            method, "RUN_ID_RL=run", "EVAL_ALL_CKPTS=1", "PIPELINE=evaluate", data_name="math_o2",
            existing=(f"{run}/best", f"{run}/hint_pareto/global_step_20"), all_commands=True,
        )
        self.assertEqual([c[c.index("--model") + 1] for c in commands], ["rl", f"{run}/hint_pareto/global_step_20"])
        self.assertEqual(commands[1][commands[1].index("--output") + 1],
                         f"{run}/evals/eval_k2_10s__hint_pareto-global_step_20.json")
        self.assertEqual(commands[1][commands[1].index("--compose-k") + 1], "2")

    def test_abstainers_chain_every_extra_eval_when_enabled(self):
        for method in ("sys_2_rollback", "sys_1_joint"):
            run = self.run_dir(method)
            evals = (f"{run}/evals/eval_10s.json", f"{run}/evals/eval_10s__last.json",
                     f"{run}/evals/eval_10s__last_chained.json")
            for flag, expected in (("EVAL_ALL_CKPTS=0", ["eval_10s.json"]),
                                   ("EVAL_ALL_CKPTS=1", ["eval_10s.json", "eval_10s__last.json"])):
                with self.subTest(method=method, flag=flag):
                    commands = self.launch(
                        method, "RUN_ID_RL=run", flag, "PIPELINE=chain", data_name="math_o2",
                        existing=evals, all_commands=True,
                    )
                    self.assertEqual([Path(c[c.index("--results") + 1]).name for c in commands], expected)


class ChainPipelineLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    def test_optional_chain_uses_the_rl_evaluation_across_methods_and_tasks(self):
        for method in ("sys_1_joint", "sys_2_rollback"):
            for task in ("math", "countdown", "leetcode"):
                for pipeline in ("chain", "evaluate,chain", "evaluate"):
                    with self.subTest(method=method, task=task, pipeline=pipeline):
                        data_name = f"{task}_test"
                        commands = self.launch(
                            method, "RUN_ID_SFT=unrelated-sft", "RUN_ID_RL=chosen-rl",
                            "NUM_HINTS=3", f"PIPELINE={pipeline}", task=task,
                            data_name=data_name, all_commands=True,
                        )
                        self.assertEqual([c[2] for c in commands], pipeline.split(","))
                        if "chain" in pipeline:
                            args = commands[-1]
                            self.assertEqual(args[args.index("--method") + 1], method)
                            self.assertEqual(args[args.index("--task") + 1], task)
                            self.assertEqual(args[args.index("--max-hints") + 1], "3")
                            self.assertEqual(
                                args[args.index("--results") + 1],
                                f"models/{data_name}/{method}_rl/chosen-rl/evals/eval_10s.json",
                            )


class ComposedPipelineLauncherTests(unittest.TestCase):
    launch = PipelineLauncherTests.launch

    INIT = "models/math_o3/no_hint_reference_rl/12_01-no_hint_reference-qwen3-4b/model"
    TRACES = ("data/math_o3/sft_datasets/sft_train__no_hint_reference__12_01-no_hint_reference-qwen3-4b.json",
              "data/math_o3/sft_datasets/sft_val__no_hint_reference__12_01-no_hint_reference-qwen3-4b.json")
    METHODS = ("no_hint_reference_composed", "hint_reference_composed")
    INIT_ID = "INIT_RUN_ID=12_01-no_hint_reference-qwen3-4b"

    def run_composed(self, method, *options, existing=None):
        return self.launch(
            method, self.INIT_ID, *options,
            "PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate",
            existing=(self.INIT, *(self.TRACES if existing is None else existing)), all_commands=True,
        )

    @staticmethod
    def by_name(commands, name):
        return [args for args in commands if args[2] == name]

    def test_composed_run_ids_and_handoffs(self):
        for method in self.METHODS:
            for extra, sft_id, rl_id in (
                ((), f"12_04-{method}-qwen3-4b-k2-stitched", f"12_04-{method}-qwen3-4b-k2-stitched-mean"),
                (("COMPOSE_K=3", "COMPOSE_AGGREGATE=min"),
                 f"12_04-{method}-qwen3-4b-k3-stitched", f"12_04-{method}-qwen3-4b-k3-stitched-min"),
                (("RUN_ID_SFT=11_20-old-sft",), "11_20-old-sft", f"12_04-{method}-qwen3-4b-k2-stitched-mean"),
            ):
                with self.subTest(method=method, extra=extra):
                    commands = self.run_composed(method, *extra)
                    k = next((o.split("=")[1] for o in extra if o.startswith("COMPOSE_K=")), "2")
                    (sft,) = self.by_name(commands, "train_sft")
                    (rl,) = self.by_name(commands, "train_rl")
                    (ev,) = self.by_name(commands, "evaluate")
                    for args in (sft, rl, ev):
                        self.assertEqual(args[args.index("--method") + 1], method)
                        self.assertEqual(args[args.index("--compose-k") + 1], k)
                    self.assertEqual(sft[sft.index("--run-id") + 1], sft_id)
                    self.assertEqual(sft[sft.index("--base-model") + 1], self.INIT)
                    self.assertEqual(rl[rl.index("--sft-model") + 1],
                                     f"models/math_o3/{method}_sft/{sft_id}/model")
                    self.assertEqual(rl[rl.index("--experiment-name") + 1], rl_id)
                    self.assertEqual(rl[rl.index("--total-steps") + 1], "400")
                    self.assertEqual(ev[ev.index("--run-id") + 1], rl_id)
                    length = str(2048 * int(k))
                    self.assertEqual(rl[rl.index("--max-response-length") + 1], length)
                    self.assertNotIn("--max-new-tokens", ev)
                    self.assertEqual(rl[rl.index("--max-prompt-length") + 1], length)
                    self.assertEqual(sft[sft.index("--max-length") + 1], str(2 * 2048 * int(k)))
                    self.assertEqual(rl[rl.index("--reward-kwargs") + 1],
                                     f"compose_aggregate={rl_id.rsplit('-', 1)[1]}")

    def test_composed_eval_split_and_overlong_filter(self):
        for method in self.METHODS:
            for task, data_name, options, split in (("math", None, (), "eval"),
                                                    ("leetcode", "leetcode_o3", (), "rl_val"),
                                                    ("leetcode", "leetcode_o3", ("EVAL_SPLIT=eval",), "eval")):
                with self.subTest(method=method, data_name=data_name, options=options):
                    commands = self.launch(method, "PIPELINE=train_rl,evaluate", *options, task=task,
                                           data_name=data_name, all_commands=True)
                    (ev,) = self.by_name(commands, "evaluate")
                    self.assertEqual(ev[ev.index("--split") + 1], split)
                    (rl,) = self.by_name(commands, "train_rl")
                    self.assertIn("data.filter_overlong_prompts=True", rl)

    def test_composed_sft_data_paths(self):
        ds = "data/math_o3/sft_datasets"
        for method in self.METHODS:
            for options, gen in (((), "12_01-no_hint_reference-qwen3-4b"),
                                 (("GEN_MODEL=Qwen/Qwen3-14B",), "qwen3-14b")):
                traces = [f"{ds}/{s}__no_hint_reference__{gen}.json" for s in ("sft_train", "sft_val")]
                with self.subTest(method=method, gen=gen, traces="existing"):
                    commands = self.run_composed(method, *options, existing=traces)
                    self.assertFalse(self.by_name(commands, "generate"))
                    stitches = self.by_name(commands, "stitch_composed_sft")
                    self.assertEqual([a[a.index("--source") + 1] for a in stitches], traces)
                    self.assertEqual(
                        [a[a.index("--output") + 1] for a in stitches],
                        [f"{ds}/{s}__{method}__k2__stitched-{gen}.json" for s in ("sft_train", "sft_val")],
                    )
                    (sft,) = self.by_name(commands, "train_sft")
                    self.assertEqual(sft[sft.index("--dataset") + 1],
                                     f"{ds}/sft_train__{method}__k2__stitched-{gen}.json")
                    self.assertEqual(sft[sft.index("--eval-dataset") + 1],
                                     f"{ds}/sft_val__{method}__k2__stitched-{gen}.json")

            with self.subTest(method=method, rounds=3):
                commands = self.run_composed(method, "STITCH_ROUNDS=3")
                stitches = self.by_name(commands, "stitch_composed_sft")
                self.assertEqual([a[a.index("--rounds") + 1] for a in stitches], ["3", "3"])
                gen = "12_01-no_hint_reference-qwen3-4b"
                self.assertEqual(stitches[0][stitches[0].index("--output") + 1],
                                 f"{ds}/sft_train__{method}__k2__stitched-{gen}-r3.json")

            with self.subTest(method=method, traces="missing"):
                commands = self.run_composed(method, existing=(self.TRACES[1],))
                (generate,) = self.by_name(commands, "generate")
                self.assertEqual(generate[generate.index("--method") + 1], "no_hint_reference")
                self.assertEqual(generate[generate.index("--model") + 1], self.INIT)
                self.assertEqual(generate[generate.index("--split") + 1], "sft_train")
                self.assertEqual(generate[generate.index("--num-samples") + 1], "8")
                self.assertEqual(generate[generate.index("--sample-strategy") + 1], "random_correct")
                self.assertEqual(generate[generate.index("--output") + 1], self.TRACES[0])
                prompts = [a for a in self.by_name(commands, "create_prompts")
                           if a[a.index("--method") + 1] == "no_hint_reference"]
                self.assertEqual([a[a.index("--split") + 1] for a in prompts], ["sft_train"])
                self.assertEqual(
                    [a[a.index("--source") + 1] for a in self.by_name(commands, "stitch_composed_sft")],
                    list(self.TRACES),
                )

    def test_composed_requires_init_for_train_sft_and_default_gen(self):
        for method in self.METHODS:
            for options, message in (
                (("PIPELINE=train_sft",), "need INIT_RUN_ID"),
                (("PIPELINE=sft_generate",), "need INIT_RUN_ID"),
                (("PIPELINE=train_sft", "GEN_MODEL=Qwen/Qwen3-14B"), "need INIT_RUN_ID"),
                (("PIPELINE=train_sft", "INIT_RUN_ID=missing"), "no_hint_reference RL model not found"),
            ):
                with self.subTest(method=method, options=options):
                    result = self.launch(method, *options, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("-m\npipeline", result.stdout)
            with self.subTest(method=method, options="sft_generate with GEN_MODEL, no INIT_RUN_ID"):
                commands = self.launch(method, "PIPELINE=sft_generate", "GEN_MODEL=Qwen/Qwen3-14B",
                                       all_commands=True)
                self.assertEqual(len(self.by_name(commands, "stitch_composed_sft")), 2)

    def test_composed_rejects_unsupported_tasks_and_options(self):
        for method in ("no_hint_reference_composed", "hint_reference_composed"):
            for options, task in ((("PIPELINE=evaluate",), "sql"),
                                  (("COMPOSE_AGGREGATE=max",), "math"),
                                  (("SFT_MODE=direct",), "math"),
                                  (("positional",), "math")):
                with self.subTest(method=method, options=options):
                    result = self.launch(method, *options, task=task, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout.count("pipeline"), 0)
