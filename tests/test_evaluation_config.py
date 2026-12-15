import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import yaml

from pipeline import commands
from pipeline.__main__ import main
from pipeline.commands import inference


class EvaluationConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / "sys_1_joint_rl" / "run"
        self.model = self.run / "model"
        self.config = self.run / "checkpoints" / ".hydra" / "config.yaml"

    def save_config(self, value):
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_text(yaml.safe_dump(value))

    def budget(self, explicit=None, model=None):
        with redirect_stdout(io.StringIO()):
            return inference._eval_response_budget(str(model or self.model), explicit)

    def test_saved_method_params_override_generic_training_defaults(self):
        for method in ("sys_1_joint", "sys_2_rollback", "hint_reference", "no_hint_reference"):
            with self.subTest(method=method):
                self.save_config({
                    "data": {"max_response_length": 2048},
                    "method": {"name": method, "params": {"max_response_length": 3584}},
                })
                self.assertEqual(self.budget(), 3584)

    def test_pre_registry_configs_resolve_registered_defaults(self):
        for method, expected in (("hint_reference", 2048), ("sys_2_rollback", 4640),
                                 ("sys_2_continue", 2048)):
            with self.subTest(method=method):
                self.save_config({
                    "data": {"max_response_length": 1024},
                    "method": {"name": method},
                })
                self.assertEqual(self.budget(), expected)

    def test_continue_counts_generated_tokens_not_injected_hint_capacity(self):
        for k in (1, 3):
            with self.subTest(k=k):
                self.save_config({
                    "data": {"max_response_length": 2048},
                    "actor_rollout_ref": {"rollout": {"think_budget": 9999, "composed_k": k}},
                    "method": {"name": "sys_2_continue", "params": {
                        "think_budget": 1536, "hint_budget": 8192,
                    }},
                })
                self.assertEqual(self.budget(), 1536 * k)

    def test_plain_training_configs_and_checkpoint_model_paths(self):
        self.save_config({"data": {"max_response_length": 6144}})
        for model in (self.model, self.run / "best", self.run / "last",
                      self.run / "checkpoints/global_step_50/actor/huggingface",
                      self.run / "hint_pareto/global_step_50"):
            with self.subTest(model=model):
                self.assertEqual(self.budget(model=model), 6144)
        self.save_config({
            "data": {"max_response_length": 6144},
            "actor_rollout_ref": {"rollout": {"think_budget": 3072}},
        })
        self.assertEqual(self.budget(), 3072)

    def test_missing_rl_config_requires_explicit_limit_but_stock_and_sft_do_not(self):
        with self.assertRaisesRegex(ValueError, "saved RL training config"):
            self.budget()
        with self.assertRaisesRegex(ValueError, "--max-new-tokens"):
            inference._eval_response_budget(str(self.root / "custom"), None, is_rl=True)
        self.assertEqual(self.budget(explicit=2048), 2048)
        self.assertEqual(self.budget(model=self.root / "stock"), 2048)
        self.assertEqual(self.budget(model=self.root / "method_sft/run/model"), 2048)

    def test_explicit_comparison_budget_overrides_saved_training_limit(self):
        self.save_config({"data": {"max_response_length": 4096}})
        self.assertEqual(self.budget(explicit=2048), 2048)
        self.config.write_text("invalid: [")
        self.assertEqual(self.budget(explicit=1024), 1024)

    def test_invalid_training_budgets_fail_before_generation(self):
        for saved in (
            {"data": {"max_response_length": 0}},
            {"data": {"max_response_length": True}},
            {"data": {"max_response_length": "4096"}},
            {"data": {"max_response_length": 1024},
             "actor_rollout_ref": {"rollout": {"think_budget": 2048}}},
            {"method": {"name": "sys_2_continue", "params": {
                "think_budget": 4096, "max_response_length": 2048,
            }}},
            None,
        ):
            with self.subTest(saved=saved):
                self.save_config(saved)
                with self.assertRaisesRegex(ValueError, "Cannot resolve evaluation response budget"):
                    self.budget()
        for explicit in (0, -1):
            with self.subTest(explicit=explicit), self.assertRaisesRegex(ValueError, "positive integer"):
                self.budget(explicit=explicit)

    def test_evaluate_passes_and_records_resolved_budget_across_backends(self):
        prompts = [{
            "index": 0, "ground_truth": {"answer": "1"},
            "prompt": [{"role": "user", "content": "question"}],
        }]
        sample = {"text": "<answer>1</answer>", "token_count": 1, "finish_reason": "stop"}
        task = SimpleNamespace(
            check_correctness_batch=lambda primitives, texts: [(True, {}) for _ in texts],
        )
        for use_async in (False, True):
            for multi_turn, method, params, automatic in (
                (False, "sys_1_joint", {"max_response_length": 4096}, 4096),
                (True, "sys_2_continue", {"think_budget": 1536, "hint_budget": 8192}, 1536),
            ):
                self.save_config({
                    "data": {"max_response_length": 2048},
                    "method": {"name": method, "params": params},
                })
                for explicit in (None, 2048):
                    with self.subTest(use_async=use_async, multi_turn=multi_turn, explicit=explicit):
                        expected = automatic if explicit is None else explicit
                        output = self.root / f"eval-{use_async}-{multi_turn}-{explicit}.json"
                        backend = Mock()
                        backend.generate_batched.return_value = [[sample, sample]]
                        backend.generate_async = AsyncMock(return_value=[[sample, sample]])
                        backend.generate_with_hints_batched.return_value = [[sample], [sample]]
                        backend.generate_with_hints_async = AsyncMock(return_value=[[sample], [sample]])
                        with (
                            patch.object(inference, "get_task", return_value=task),
                            patch.object(inference, "load_prompts", return_value=prompts),
                            patch.object(inference.Method, "rl_model_path", return_value=self.model),
                            patch.object(inference, "Generator", return_value=backend) as sync,
                            patch.object(inference, "AsyncGenerator", return_value=backend) as asynchronous,
                            redirect_stdout(io.StringIO()),
                        ):
                            inference.evaluate(
                                "math", "rl", method_name=method, run_id="run",
                                prompts_path=self.root / "prompts.json",
                                output_path=output, num_samples=2, use_async=use_async,
                                max_new_tokens=explicit, checkpoint_every=0,
                            )
                        self.assertEqual(sync.call_args.args[0].max_new_tokens, expected)
                        if use_async:
                            self.assertEqual(asynchronous.call_args.args[0].max_new_tokens, expected)
                        self.assertEqual(json.loads(output.read_text())["config"]["max_new_tokens"], expected)

    def test_cli_uses_auto_only_for_evaluate_and_preserves_explicit_limits(self):
        for command, options, expected in (
            ("evaluate", [], None),
            ("evaluate", ["--max-new-tokens", "3072"], 3072),
            ("generate", [], 2048),
        ):
            with self.subTest(command=command, options=options):
                with (
                    patch.object(sys, "argv", ["pipeline", command, "--task", "math",
                                              "--model", "fake", *options]),
                    patch.object(commands, command) as called,
                ):
                    main()
                self.assertEqual(called.call_args.kwargs["max_new_tokens"], expected)
