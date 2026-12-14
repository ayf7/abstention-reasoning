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
               data_name=None, all_commands=False, existing=(), check=True):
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
                "sys_2_rollback": "run_pipeline_sys_2_rollback.sh",
                "sys_1_joint": "run_pipeline_sys_1_joint.sh",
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

    def test_token_lengths_are_passed_explicitly_and_tag_sft_data(self):
        init = "models/leetcode_o3/hint_reference_rl/reference/model"
        commands = self.launch(
            "sys_2_rollback", "INIT_RUN_ID=reference", "RESAMPLE_ROUNDS=0",
            "MAX_NEW_TOKENS=4096", "SFT_MAX_LENGTH=6656",
            "PIPELINE=sft_generate,train_sft,evaluate",
            task="leetcode", data_name="leetcode_o3", existing=(init,), all_commands=True,
        )
        gens = [c for c in commands if c[2] in ("generate", "evaluate")]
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
            with self.subTest(extra=extra):
                commands = self.launch(
                    "sys_2_rollback", "INIT_RUN_ID=reference", *extra,
                    "PIPELINE=train_sft,train_rl,evaluate", data_name="math_o2", existing=(init,),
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
            "sys_2_rollback", "RUN_ID_SFT=older-sft", "PIPELINE=train_rl",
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
                    task=task, data_name=data_name, existing=(init,), all_commands=True,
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
        gens = [c for c in commands if c[2] in ("generate", "evaluate")]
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
            "PIPELINE=train_rl,evaluate",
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
