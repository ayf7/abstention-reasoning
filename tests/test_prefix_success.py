import copy
import gc
import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl import DataProto
from verl.utils.prefix_success import (
    SUCCESS_HEAD_FILE,
    attach_success_head,
    prefix_success_loss,
    rollout_success_labels,
    save_success_head,
    success_policy_metrics,
    success_reporting_metrics,
    success_reporting_statistics,
    validate_success_config,
)
from verl.utils.torch_functional import logprobs_from_logits_naive
from verl.workers.actor.dp_actor import DataParallelPPOActor


def tiny_model():
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
    )


def actor_config(weight=None, dynamic=False):
    return OmegaConf.create(
        {
            "success_loss_weight": weight,
            "success_interval": 2,
            "success_update_backbone": True,
            "use_remove_padding": False,
            "use_fused_kernels": False,
            "ulysses_sequence_parallel_size": 1,
            "entropy_from_logits_with_chunking": False,
            "use_torch_compile": False,
            "use_kl_loss": True,
            "kl_loss_type": "low_var_kl",
            "kl_loss_coef": 0.001,
            "ppo_mini_batch_size": 2,
            "ppo_micro_batch_size_per_gpu": 1,
            "ppo_epochs": 1,
            "use_dynamic_bsz": dynamic,
            "ppo_max_token_len_per_gpu": 10,
            "clip_ratio": 0.2,
            "clip_ratio_low": None,
            "clip_ratio_high": None,
            "entropy_coeff": 0.0,
            "loss_agg_mode": "seq-mean-token-mean",
            "policy_loss": {"loss_mode": "vanilla"},
            "grad_clip": 100.0,
        }
    )


def rollout_batch():
    input_ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [0, 3, 4, 6, 7, 8, 0, 0]])
    attention_mask = torch.tensor([[1] * 8, [0, 1, 1, 1, 1, 1, 0, 0]])
    positions = (attention_mask.cumsum(-1) - 1).clamp_min(0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": positions,
        "responses": input_ids[:, 3:],
        "response_mask": attention_mask[:, 3:],
        "success_labels": torch.tensor([1.0, 0.0]),
        "advantages": torch.tensor([[1.0] * 5, [-1.0] * 5]),
    }


class PrefixSuccessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_loss_uses_only_checkpoints_and_weights_rollouts_equally(self):
        logits = torch.tensor([[9.0, 0.0, 9.0, 2.0], [9.0, -1.0, 9.0, 9.0]], requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        labels = torch.tensor([1.0, 0.0])
        loss, metrics = prefix_success_loss(logits, mask, labels, 2)
        expected = (
            (F.softplus(torch.tensor(0.0)) + F.softplus(torch.tensor(-2.0))) / 2 + F.softplus(torch.tensor(-1.0))
        ) / 2
        torch.testing.assert_close(loss, expected)
        self.assertNotIn("actor/success_prediction_points_per_rollout", metrics)
        loss.backward()
        self.assertEqual(logits.grad[0, 0].item(), 0)
        self.assertEqual(logits.grad[0, 2].item(), 0)
        self.assertEqual(logits.grad[1, 2:].abs().sum().item(), 0)
        self.assertLess(logits.grad[0, 1].item(), 0)
        self.assertGreater(logits.grad[1, 1].item(), 0)

    def test_short_responses_have_finite_zero_loss_and_gradients(self):
        logits = torch.randn(2, 3, requires_grad=True)
        loss, _ = prefix_success_loss(logits, torch.ones_like(logits), torch.ones(2), 10)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_reporting_averages_per_trajectory_and_omits_empty_groups(self):
        probabilities = torch.full((3, 220), 0.9)
        probabilities[0, :20] = 0.2
        probabilities[1] = 0.8
        probabilities[2] = 0.1
        mask = torch.zeros_like(probabilities)
        mask[0, :20] = 1
        mask[1, :200] = 1
        mask[2, :100] = 1
        statistics = success_reporting_statistics(probabilities.logit(), mask, 10)
        metrics = success_reporting_metrics(statistics, torch.tensor([1, 1, 0]), "test")
        self.assertAlmostEqual(metrics["test/overall/prob_correct"], 0.5, places=6)
        self.assertAlmostEqual(metrics["test/overall/prob_incorrect"], 0.1, places=6)
        self.assertAlmostEqual(metrics["test/overall/brier"], (0.64 + 0.04 + 0.01) / 3, places=6)
        self.assertTrue(all(key.endswith(("/prob_correct", "/prob_incorrect", "/brier")) for key in metrics))
        self.assertNotIn("test/tokens_101_200/prob_incorrect", metrics)
        self.assertNotIn("test/tokens_201_400/brier", metrics)

    def test_reporting_uses_valid_token_positions_interval_and_overflow_bucket(self):
        probabilities = torch.full((1, 805), 0.9)
        mask = torch.ones_like(probabilities)
        mask[:, :3] = 0
        probabilities[:, 3:103] = 0.2
        probabilities[:, 103:203] = 0.4
        statistics = success_reporting_statistics(probabilities.logit(), mask, 2)
        metrics = success_reporting_metrics(statistics, torch.ones(1), "test")
        self.assertAlmostEqual(metrics["test/tokens_1_100/prob_correct"], 0.2, places=6)
        self.assertAlmostEqual(metrics["test/tokens_101_200/prob_correct"], 0.4, places=6)
        self.assertAlmostEqual(metrics["test/tokens_801_plus/prob_correct"], 0.9, places=6)
        short_statistics = success_reporting_statistics(torch.zeros(1, 3), torch.ones(1, 3), 10)
        short_report = success_reporting_metrics(short_statistics, torch.ones(1), "test")
        self.assertEqual(short_report, {})

    def test_policy_minimum_checks_every_interval_but_not_completed_or_padding_tokens(self):
        probabilities = torch.tensor([[0.01, 0.8, 0.01, 0.2, 0.01, 0.05, 0.0], [0.0, 0.01, 0.3, 0.01, 0.0, 0.0, 0.0]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0, 0]])
        statistics = success_reporting_statistics(probabilities.logit(), mask, 2)
        torch.testing.assert_close(statistics["success_report_min_probability"], torch.tensor([0.2, 0.3]))
        short = success_reporting_statistics(torch.zeros(1, 2), torch.ones(1, 2), 2)
        self.assertTrue(torch.isinf(short["success_report_min_probability"]).all())

    def test_policy_selects_maximum_mean_of_zero_hint_accuracy_and_precision(self):
        records = [
            ("math", "a", 0, True, 0.9),
            ("math", "a", 1, False, 0.0),
            ("math", "b", 0, False, 0.1),
            ("math", "b", 1, True, 0.0),
            ("math", "c", 0, True, 0.2),
            ("math", "c", 1, True, 0.0),
            ("math", "d", 0, False, 0.8),
            ("math", "d", 1, False, 0.1),
            ("math", "d", 2, True, 0.0),
        ]
        metrics, frontier = success_policy_metrics(records)
        threshold = float(torch.nextafter(torch.tensor(0.8), torch.tensor(math.inf)))
        self.assertEqual(metrics["val/success_policy/threshold"], threshold)
        self.assertTrue(torch.tensor(0.8) < threshold)
        self.assertEqual(metrics["val/success_policy/accuracy_at_0"], 0.25)
        self.assertEqual(metrics["val/success_policy/precision_at_0"], 1)
        self.assertEqual(metrics["val/success_policy/final_accuracy"], 1)
        self.assertEqual(metrics["val/success_policy/mean_hints"], 1)
        self.assertIn((0.0, 0.5, 0.0), frontier)
        self.assertIn((metrics["val/success_policy/threshold"], 1.0, 1.0), frontier)

    def test_policy_pairs_samples_and_forces_acceptance_at_each_problems_max_hint(self):
        records = [
            ("sql", 7, 1, False, 0.0),
            ("sql", 7, 1, True, 0.0),
            ("sql", 7, 0, True, 0.9),
            ("sql", 7, 0, False, 0.1),
        ]
        metrics, _ = success_policy_metrics(records, samples_per_prompt=2)
        self.assertEqual(metrics["val/success_policy/accuracy_at_0"], 0.5)
        self.assertEqual(metrics["val/success_policy/precision_at_0"], 1)
        self.assertEqual(metrics["val/success_policy/final_accuracy"], 1)
        self.assertEqual(metrics["val/success_policy/mean_hints"], 0.5)
        short, _ = success_policy_metrics([("sql", 7, 0, False, math.inf), ("sql", 7, 1, True, 0.8)])
        self.assertEqual(short["val/success_policy/threshold"], 0)
        self.assertEqual(short["val/success_policy/final_accuracy"], 0)
        single_level, _ = success_policy_metrics([("sql", 7, 0, True, 0.0)])
        self.assertEqual(single_level["val/success_policy/accuracy_at_0"], 1)
        self.assertEqual(single_level["val/success_policy/mean_hints"], 0)

    def test_policy_rejects_incomplete_chains_and_never_optimizes_undefined_precision(self):
        with self.assertRaisesRegex(ValueError, "every hint level"):
            success_policy_metrics([("math", 1, 0, True, 0.1), ("math", 1, 2, True, 0.1)])
        with self.assertRaisesRegex(ValueError, "samples"):
            success_policy_metrics([("math", 1, 0, True, 0.1)], samples_per_prompt=2)
        with self.assertRaisesRegex(ValueError, "every hint level"):
            success_policy_metrics([("math", 1, 0, True, 0.1)], expected_levels={("math", 1): {0, 1}})
        with self.assertRaisesRegex(ValueError, "lost problems"):
            success_policy_metrics([("math", 1, 0, True, 0.1)], expected_levels={("math", 1): {0}, ("math", 2): {0}})
        metrics, _ = success_policy_metrics([("math", 1, 0, False, 0.0), ("math", 1, 1, True, 0.0)])
        self.assertEqual(metrics["val/success_policy/threshold"], 0)
        self.assertEqual(metrics["val/success_policy/precision_at_0"], 0)

    def test_reporting_aggregates_unequal_microbatches_without_mean_of_means(self):
        probabilities = torch.tensor([[0.2] * 4, [0.6] * 4, [0.8] * 4])
        masks = torch.ones_like(probabilities)
        labels = torch.tensor([1, 0, 1])
        full = success_reporting_statistics(probabilities.logit(), masks, 2)
        parts = [
            success_reporting_statistics(probabilities[:1].logit(), masks[:1], 2),
            success_reporting_statistics(probabilities[1:].logit(), masks[1:], 2),
        ]
        merged = {key: torch.cat([part[key] for part in parts]) for key in full}
        self.assertEqual(
            success_reporting_metrics(full, labels, "test"),
            success_reporting_metrics(merged, labels, "test"),
        )

    def test_policy_dashboard_has_four_headlines_and_paired_diagnostics(self):
        import wandb
        from verl.utils.tracking import Tracking

        statistics = success_reporting_statistics(torch.zeros(2, 850), torch.ones(2, 850), 50)
        data = {"actor/success_accuracy": 0.5, "actor/success_brier": 0.25, "critic/score/mean": 0.5}
        for prefix in ("actor/success", "val/success"):
            data.update(success_reporting_metrics(statistics, torch.tensor([1, 0]), prefix))
        data.update(
            {
                "actor/success_loss": 0.7,
                "actor/success_positive_rate": 0.5,
                "actor/success_prediction_points_per_rollout": 17,
                "actor/success_loss_weight": 0.1,
                "actor/success_update_backbone": 1,
            }
        )
        headlines = {"accuracy_at_0": 0.6, "precision_at_0": 0.9, "final_accuracy": 0.95, "mean_hints": 0.4}
        data.update({f"val/success_policy/{key}": value for key, value in headlines.items()})
        data["val/success_policy/threshold"] = 0.4
        tracker = Tracking(
            "test",
            "test",
            default_backend=[],
            config={
                "actor_rollout_ref": {"actor": {"success_loss_weight": 0.1}},
                "data": {"hint_metrics_source": "prompt"},
            },
        )
        wandb_logger = Mock()
        wandb_logger.plot = wandb.plot
        wandb_logger.Table = wandb.Table
        tracker.logger = {"wandb": wandb_logger, "console": Mock()}
        tracker.log(data, step=42, success_policy_frontier=[(0.0, 0.5, 0.0), (0.5, 1.0, 1.0)])
        logged = tracker.logger["wandb"].log.call_args.kwargs
        self.assertEqual(logged["step"], 42)
        self.assertEqual(
            {key for key in logged["data"] if key.startswith("important/")},
            {f"important/val/success_policy/{key}" for key in headlines},
        )
        for key, value in data.items():
            if key.startswith(("actor/success/", "val/success/")):
                self.assertNotIn(key, logged["data"])
            else:
                self.assertEqual(logged["data"][key], value)
        chart = logged["data"]["success_diagnostics/val_prob_tokens_1_100"]
        self.assertEqual({row[1] for row in chart.table.data}, {"correct", "incorrect"})
        self.assertTrue(all(row[0] == 42 for row in chart.table.data))
        self.assertIn("success_diagnostics/val_brier", logged["data"])
        self.assertIn("success_diagnostics/accuracy_vs_hints", logged["data"])
        tracker.logger["console"].log.assert_called_once_with(data=data, step=42)
        tracker.log({"val/success/tokens_1_100/prob_correct": 0.8}, step=43)
        chart = wandb_logger.log.call_args.kwargs["data"]["success_diagnostics/val_prob_tokens_1_100"]
        self.assertIn([43, "correct", 0.8], chart.table.data)
        self.assertIn([42, "incorrect", 0.5], chart.table.data)

    def test_other_methods_keep_existing_important_metrics(self):
        from verl.utils.tracking import Tracking

        tracker = Tracking("test", "test", default_backend=[])
        tracker.logger = {"wandb": Mock()}
        data = {"critic/score/mean": 0.7, "val/precision/hints_1": 0.8, "rollout/num_hints/pct_1": 0.3}
        tracker.log(data, step=1)
        logged = tracker.logger["wandb"].log.call_args.kwargs["data"]
        self.assertEqual(logged, {**data, **{f"important/{key}": value for key, value in data.items()}})

    def test_diagnostics_history_survives_resume_without_future_or_duplicate_points(self):
        import wandb
        from verl.utils.tracking import Tracking

        logger = Mock()
        logger.run.id = "test-run"
        logger.plot = wandb.plot
        logger.Table = wandb.Table
        key = "val/success/overall/prob_correct"
        with tempfile.TemporaryDirectory() as directory:
            config = {"trainer": {"default_local_dir": directory}}
            with patch.dict("sys.modules", {"wandb": logger}):
                initial = Tracking("test", "test", default_backend="wandb", config=config)
                initial.log({key: 0.4}, step=1)
                initial.log({key: 0.6}, step=2)
                initial.log({key: 0.9}, step=3)
                resumed = Tracking("test", "test", default_backend="wandb", config=config)
                resumed.log({key: 0.7}, step=2)
                chart = logger.log.call_args.kwargs["data"]["success_diagnostics/val_prob_overall"]
                self.assertEqual(chart.table.data, [[1, "correct", 0.4], [2, "correct", 0.7]])
                logger.run.id = "different-run"
                fresh = Tracking("test", "test", default_backend="wandb", config=config)
                self.assertEqual(fresh.success_diagnostics_history, {})

    def test_validation_reports_all_batches_without_padding_duplicates(self):
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        def prompts(ids):
            inputs = torch.tensor([[i, i] for i in ids])
            raw = np.empty(len(ids), dtype=object)
            raw[:] = [[i, i] for i in ids]
            return {
                "input_ids": inputs,
                "attention_mask": torch.ones_like(inputs),
                "position_ids": torch.arange(2).expand_as(inputs),
                "raw_prompt_ids": raw,
                "hint_level": np.array([{2: 0, 3: 1, 8: 2}[i] for i in ids], dtype=object),
                "source_index": np.array([7] * len(ids), dtype=object),
            }

        def generate(data):
            inputs = data.batch["input_ids"]
            responses = torch.full((len(data), 2), 5)
            full = torch.cat([inputs, responses], dim=-1)
            return DataProto.from_dict(
                {
                    "input_ids": full,
                    "responses": responses,
                    "attention_mask": torch.ones_like(full),
                    "position_ids": torch.arange(4).expand_as(full),
                }
            )

        scored_sizes = []

        def score(data):
            self.assertTrue(data.meta_info["report_success"])
            scored_sizes.append(len(data))
            probabilities = data.batch["input_ids"][:, :1].float().expand(-1, 2) / 10
            return DataProto.from_dict(
                success_reporting_statistics(probabilities.logit(), data.batch["response_mask"], 2)
            )

        def reward(data, return_dict):
            correct = (data.batch["input_ids"][:, 0] % 2 == 0).tolist()
            return {
                "reward_tensor": torch.tensor(correct).float()[:, None].expand(-1, 2),
                "reward_extra_info": {"correct": correct, "num_hints": [0] * len(data)},
            }

        trainer = SimpleNamespace(
            config=OmegaConf.create(
                {
                    "actor_rollout_ref": {
                        "actor": {"success_loss_weight": 0.1},
                        "rollout": {"val_kwargs": {"n": 1, "do_sample": True}},
                    },
                    "reward_model": {"enable": False},
                    "trainer": {},
                }
            ),
            val_dataloader=[prompts([2]), prompts([3, 8])],
            tokenizer=SimpleNamespace(eos_token_id=1, pad_token_id=0, decode=lambda ids, **kwargs: str(ids.tolist())),
            actor_rollout_wg=SimpleNamespace(world_size=2, generate_sequences=generate, compute_log_prob=score),
            async_rollout_mode=False,
            val_reward_fn=reward,
            _maybe_log_val_generations=lambda **kwargs: None,
        )
        with patch("verl.trainer.ppo.ray_trainer.process_validation_metrics", return_value={}):
            metrics = RayPPOTrainer._validate(trainer)
        self.assertEqual(scored_sizes, [2, 2])
        self.assertAlmostEqual(metrics["val/success/overall/prob_correct"], 0.5, places=6)
        self.assertAlmostEqual(metrics["val/success/overall/prob_incorrect"], 0.3, places=6)
        self.assertAlmostEqual(metrics["val/success/overall/brier"], (0.64 + 0.04 + 0.09) / 3, places=6)
        trainer.config.actor_rollout_ref.actor.success_loss_weight = None
        with patch("verl.trainer.ppo.ray_trainer.process_validation_metrics", return_value={}):
            baseline_metrics = RayPPOTrainer._validate(trainer)
        self.assertEqual(scored_sizes, [2, 2])
        self.assertFalse(any(key.startswith("val/success/") for key in baseline_metrics))
        self.assertEqual(baseline_metrics["val/rollout/num_hints/pct_0"], 1)
        self.assertAlmostEqual(baseline_metrics["val/accuracy/hint_0"], 2 / 3)
        trainer.config.data = {"hint_metrics_source": "prompt"}
        with patch("verl.trainer.ppo.ray_trainer.process_validation_metrics", return_value={}):
            fixed_hint_metrics = RayPPOTrainer._validate(trainer)
        self.assertEqual(scored_sizes, [2, 2])
        self.assertAlmostEqual(fixed_hint_metrics["val/rollout/num_hints/pct_1"], 1 / 3)
        self.assertEqual(fixed_hint_metrics["val/precision/hints_1"], 0)
        self.assertEqual(fixed_hint_metrics["val/precision/hints_2"], 1)
        self.assertEqual(fixed_hint_metrics["val/accuracy/hint_0"], 1)
        trainer.config.actor_rollout_ref.actor.success_loss_weight = 0.1
        trainer.config.actor_rollout_ref.rollout.val_kwargs.n = 2
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.parquet"
            original = {"data_source": ["unknown"] * 3, "source_index": [7] * 3, "hint_level": [0, 1, 2]}
            pq.write_table(pa.table(original), path)
            trainer.val_dataset = SimpleNamespace(data_files=[path])
            with patch("verl.trainer.ppo.ray_trainer.process_validation_metrics", return_value={}):
                policy_metrics = RayPPOTrainer._validate(trainer)
        self.assertEqual(scored_sizes, [2, 2, 2, 4])
        self.assertEqual(policy_metrics["val/success_policy/accuracy_at_0"], 1)
        self.assertEqual(policy_metrics["val/success_policy/precision_at_0"], 1)
        self.assertEqual(policy_metrics["val/success_policy/final_accuracy"], 1)
        self.assertEqual(policy_metrics["val/success_policy/mean_hints"], 0)
        self.assertTrue(trainer.success_policy_frontier)

    def test_labels_come_from_raw_correctness_and_fail_closed(self):
        labels = rollout_success_labels({"correct": [True, False], "score": [0.0, 0.1]}, 2)
        torch.testing.assert_close(labels, torch.tensor([1.0, 0.0]))
        for info in ({}, {"correct": [True]}, {"correct": [0.1, 1]}, {"correct": [float("nan"), 1]}):
            with self.subTest(info=info), self.assertRaises(ValueError):
                rollout_success_labels(info, 2)

    def test_head_only_and_joint_gradients_without_changing_lm_outputs(self):
        for joint in (False, True):
            with self.subTest(joint=joint):
                model = tiny_model()
                inputs = torch.tensor([[2, 3, 4, 5]])
                with torch.no_grad():
                    original = model(inputs).logits.clone()
                attach_success_head(model, update_backbone=joint)
                output = model(inputs)
                torch.testing.assert_close(output.logits, original)
                self.assertEqual(output.success_logits.shape, inputs.shape)
                loss, _ = prefix_success_loss(output.success_logits, torch.ones_like(inputs), torch.ones(1), 2)
                loss.backward()
                self.assertGreater(model.success_head.weight.grad.abs().sum().item(), 0)
                grad = model.model.embed_tokens.weight.grad
                if joint:
                    self.assertGreater(grad.abs().sum().item(), 0)
                else:
                    self.assertIsNone(grad)
                self.assertNotIn("_prefix_success_logits", model.__dict__)

    def test_prefix_predictions_do_not_see_the_future(self):
        model = tiny_model().eval()
        attach_success_head(model)
        inputs = torch.tensor([[2, 3, 4, 5, 6]])
        with torch.no_grad():
            full = model(inputs).success_logits
            prefix = model(inputs[:, :3]).success_logits
        torch.testing.assert_close(full[:, :3], prefix)

    def test_export_and_reload_preserve_head_and_standard_lm(self):
        model = tiny_model().eval()
        attach_success_head(model)
        inputs = torch.tensor([[2, 3, 4]])
        with tempfile.TemporaryDirectory() as directory:
            state = model.state_dict()
            save_success_head(state, directory)
            self.assertNotIn("success_head.weight", state)
            model.save_pretrained(directory, state_dict=state)
            self.assertTrue((Path(directory) / SUCCESS_HEAD_FILE).is_file())
            loaded = Qwen2ForCausalLM.from_pretrained(directory).eval()
            attach_success_head(loaded, model_path=directory)
            with torch.no_grad():
                torch.testing.assert_close(model(inputs).logits, loaded(inputs).logits)
                torch.testing.assert_close(model(inputs).success_logits, loaded(inputs).success_logits)
            (Path(directory) / SUCCESS_HEAD_FILE).unlink()
            with self.assertRaises(FileNotFoundError):
                attach_success_head(Qwen2ForCausalLM.from_pretrained(directory), model_path=directory)

    def test_invalid_configuration_rejected(self):
        for weight, interval, joint in (
            (-1, 10, True),
            (float("nan"), 10, True),
            (float("inf"), 10, True),
            (0.1, 0, True),
            (0.1, 1.5, True),
            (0.1, True, True),
            (0.1, 10, "false"),
        ):
            with self.subTest(weight=weight, interval=interval, joint=joint), self.assertRaises(ValueError):
                validate_success_config(weight, interval, joint)

    def test_rollout_weight_sync_excludes_auxiliary_head(self):
        from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

        seen = []
        model = SimpleNamespace(load_weights=lambda weights: seen.extend(list(weights)))
        manager = SimpleNamespace(model_runner=SimpleNamespace(model=model), base_sync_done=False)
        params = {
            "lm_head.weight": torch.ones(3, 2),
            "success_head.weight": torch.ones(1, 2),
            "success_head.bias": torch.zeros(1),
        }
        with (
            patch("verl.workers.sharding_manager.fsdp_vllm.patch_vllm_moe_model_weight_loader"),
            patch("verl.workers.sharding_manager.fsdp_vllm.get_device_id", return_value="cpu"),
        ):
            FSDPVLLMShardingManager.update_params(manager, params)
        self.assertEqual([name for name, _ in seen], ["lm_head.weight"])
        self.assertTrue(manager.base_sync_done)


class PrefixSuccessActorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        for target, replacement in (
            ("torch.distributed.get_rank", lambda: 0),
            ("verl.workers.actor.dp_actor.get_device_id", lambda: "cpu"),
            ("verl.workers.actor.dp_actor.logprobs_from_logits", logprobs_from_logits_naive),
        ):
            patcher = patch(target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_actor(self, model, weight=None, dynamic=False):
        actor = DataParallelPPOActor(actor_config(weight, dynamic), model, torch.optim.SGD(model.parameters(), lr=0.01))
        actor.device_name = "cpu"
        return actor

    def test_success_alignment_reads_after_response_tokens(self):
        model = tiny_model()
        attach_success_head(model)
        actor = self.make_actor(model, 0.1)
        batch = rollout_batch()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            expected = model(
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
            ).success_logits[:, 3:]
        _, _, actual = actor._forward_micro_batch(batch, 1.0, calculate_success=True)
        torch.testing.assert_close(actual, expected)

    def test_combined_update_preserves_rl_in_head_only_and_zero_weight_modes(self):
        original = tiny_model()
        for weight, joint in ((0.1, False), (0.0, True), (0.1, True)):
            with self.subTest(weight=weight, joint=joint):
                baseline = copy.deepcopy(original)
                combined = copy.deepcopy(original)
                attach_success_head(combined, update_backbone=joint)
                baseline_actor = self.make_actor(baseline)
                combined_actor = self.make_actor(combined, weight)
                batch = rollout_batch()
                with torch.no_grad():
                    _, old = baseline_actor._forward_micro_batch(batch, 1.0)
                batch["old_log_probs"] = old
                batch["ref_log_prob"] = old.clone()
                head_before = combined.success_head.weight.detach().clone()
                for actor in (baseline_actor, combined_actor):
                    metrics = actor.update_policy(
                        DataProto.from_dict({k: v.clone() for k, v in batch.items()}, meta_info={"temperature": 1.0})
                    )
                differences = []
                for name, param in baseline.named_parameters():
                    other = dict(combined.named_parameters())[name]
                    differences.append((param - other).detach().abs().max().item())
                    if not joint or weight == 0:
                        torch.testing.assert_close(param, other)
                self.assertGreater(
                    (baseline.model.embed_tokens.weight - original.model.embed_tokens.weight).abs().max().item(), 0
                )
                if weight > 0:
                    self.assertFalse(torch.equal(combined.success_head.weight, head_before))
                else:
                    torch.testing.assert_close(combined.success_head.weight, head_before)
                if joint and weight > 0:
                    self.assertGreater(max(differences), 0)
                self.assertIn("actor/success_loss", metrics)
                self.assertTrue(all(math.isfinite(v) for v in metrics["actor/success_loss"]))

    def test_classifier_only_updates_head_without_rl_or_backbone_weight_decay(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                model = tiny_model()
                attach_success_head(model, update_backbone=False, freeze_backbone=True)
                before = {name: value.detach().clone() for name, value in model.named_parameters()}
                config = actor_config(1.0, dynamic)
                config.success_only = True
                config.success_update_backbone = False
                # Nonzero KL/entropy must still be excluded, and no advantages are needed.
                config.entropy_coeff = 0.1
                optimizer = torch.optim.AdamW(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    lr=0.01, weight_decay=0.1,
                )
                actor = DataParallelPPOActor(config, model, optimizer)
                actor.device_name = "cpu"
                batch = rollout_batch()
                del batch["advantages"]
                data = DataProto.from_dict(batch, meta_info={"temperature": 1.0})
                with (
                    patch("verl.workers.actor.dp_actor.compute_policy_loss", side_effect=AssertionError("RL loss")),
                    patch("verl.workers.actor.dp_actor.kl_penalty", side_effect=AssertionError("KL loss")),
                ):
                    for _ in range(2):
                        metrics = actor.update_policy(data)
                self.assertNotIn("actor/pg_loss", metrics)
                self.assertNotIn("actor/kl_loss", metrics)
                self.assertTrue(all(math.isfinite(value) for value in metrics["actor/success_loss"]))
                self.assertFalse(torch.equal(model.success_head.weight, before["success_head.weight"]))
                for name, parameter in model.named_parameters():
                    if not name.startswith("success_head."):
                        self.assertFalse(parameter.requires_grad)
                        self.assertTrue(torch.equal(parameter, before[name]), name)
                        self.assertIsNone(parameter.grad)

    def test_dynamic_and_fixed_microbatch_updates_match(self):
        original = tiny_model()
        updated = []
        for dynamic in (False, True):
            model = copy.deepcopy(original)
            torch.manual_seed(55)
            attach_success_head(model)
            actor = self.make_actor(model, 0.1, dynamic)
            batch = rollout_batch()
            with torch.no_grad():
                _, old = actor._forward_micro_batch(batch, 1.0)
            batch.update(old_log_probs=old, ref_log_prob=old.clone())
            actor.update_policy(DataProto.from_dict(batch, meta_info={"temperature": 1.0}))
            updated.append(model.state_dict())
        for key in updated[0]:
            torch.testing.assert_close(updated[0][key], updated[1][key])

    def test_log_prob_reporting_preserves_outputs_and_dynamic_order(self):
        model = tiny_model()
        attach_success_head(model)
        actor = self.make_actor(model, 0.1)
        batch = rollout_batch()
        batch["response_mask"][0, 1] = 0
        meta = {
            "temperature": 1.0,
            "micro_batch_size": 1,
            "max_token_len": 10,
            "use_dynamic_bsz": False,
        }
        data = DataProto.from_dict(batch, meta_info=meta)
        expected_log_probs, expected_entropy = actor.compute_log_prob(data, calculate_entropy=True)
        with torch.no_grad():
            _, _, logits = actor._forward_micro_batch(batch, 1.0, calculate_success=True)
        expected = success_reporting_statistics(logits, batch["response_mask"], 2)
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                data.meta_info.update(report_success=True, use_dynamic_bsz=dynamic)
                log_probs, entropy, statistics = actor.compute_log_prob(data, calculate_entropy=True)
                torch.testing.assert_close(log_probs, expected_log_probs)
                torch.testing.assert_close(entropy, expected_entropy)
                for key in expected:
                    torch.testing.assert_close(statistics[key], expected[key])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FSDP and packed FlashAttention")
class PrefixSuccessDistributedTests(unittest.TestCase):
    def test_fsdp_actor_packed_forward_update_checkpoint_and_export(self):
        import torch.distributed as dist
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import PreTrainedTokenizerFast

        from verl.models.transformers.monkey_patch import apply_monkey_patch
        from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
        from verl.utils.fsdp_utils import apply_fsdp2, get_fsdp_wrap_policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dist.init_process_group(
                "nccl",
                init_method=f"file://{root / 'rendezvous'}",
                rank=0,
                world_size=1,
                timeout=timedelta(seconds=90),
            )
            try:
                tokenizer = PreTrainedTokenizerFast(
                    tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")),
                    pad_token="[PAD]",
                    unk_token="[UNK]",
                )
                for strategy, success_only in (
                    ("fsdp", False), ("fsdp2", False), ("fsdp", True), ("fsdp2", True),
                ):
                    with self.subTest(strategy=strategy, success_only=success_only):
                        config = tiny_model().config
                        config._attn_implementation = "flash_attention_2"
                        model = Qwen2ForCausalLM(config).to("cuda", dtype=torch.bfloat16)
                        model.config.architectures = ["Qwen2ForCausalLM"]
                        attach_success_head(
                            model, update_backbone=not success_only, freeze_backbone=success_only,
                        )
                        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        apply_monkey_patch(model, use_remove_padding=True)
                        if strategy == "fsdp":
                            wrapped = FSDP(
                                model,
                                device_id=0,
                                auto_wrap_policy=get_fsdp_wrap_policy(model, is_lora=success_only),
                            )
                        else:
                            apply_fsdp2(
                                model,
                                {"mesh": init_device_mesh("cuda", (1,)), "reshard_after_forward": True},
                                OmegaConf.create({}),
                            )
                            wrapped = model
                        optimizer = torch.optim.AdamW(
                            (parameter for parameter in wrapped.parameters() if parameter.requires_grad), lr=0.01,
                        )
                        cfg = actor_config(0.1)
                        cfg.success_only = success_only
                        cfg.success_update_backbone = not success_only
                        actor = DataParallelPPOActor(cfg, wrapped, optimizer)
                        batch = {key: value.cuda() for key, value in rollout_batch().items()}
                        with torch.no_grad():
                            _, padded_log_probs, padded_success = actor._forward_micro_batch(
                                batch, 1.0, calculate_success=True
                            )
                            actor.use_remove_padding = True
                            _, packed_log_probs, packed_success = actor._forward_micro_batch(
                                batch, 1.0, calculate_success=True
                            )
                        valid = batch["response_mask"].bool()
                        torch.testing.assert_close(packed_success[valid], padded_success[valid], atol=0.005, rtol=0.02)
                        torch.testing.assert_close(
                            packed_log_probs[valid], padded_log_probs[valid], atol=0.02, rtol=0.02
                        )
                        batch.update(old_log_probs=packed_log_probs, ref_log_prob=packed_log_probs.clone())
                        metrics = actor.update_policy(DataProto.from_dict(batch, meta_info={"temperature": 1.0}))
                        self.assertTrue(all(math.isfinite(v) for v in metrics["actor/success_loss"]))

                        checkpoint = root / f"{strategy}-{success_only}"
                        manager = FSDPCheckpointManager(
                            model=wrapped,
                            optimizer=optimizer,
                            processing_class=tokenizer,
                            checkpoint_config=OmegaConf.create(
                                {
                                    "save_contents": ["model", "optimizer", "extra", "hf_model"],
                                    "load_contents": ["model", "optimizer", "extra"],
                                }
                            ),
                        )
                        manager.save_checkpoint(str(checkpoint), global_step=1)
                        manager.load_checkpoint(str(checkpoint))
                        exported = checkpoint / "huggingface"
                        self.assertTrue((exported / SUCCESS_HEAD_FILE).exists())
                        reloaded = Qwen2ForCausalLM.from_pretrained(exported).cuda().eval()
                        attach_success_head(reloaded, model_path=exported)
                        if success_only:
                            for name, parameter in reloaded.named_parameters():
                                if not name.startswith("success_head."):
                                    self.assertTrue(torch.equal(parameter, before[name]), name)
                            self.assertFalse(torch.equal(reloaded.success_head.weight, before["success_head.weight"]))
                        actor.use_remove_padding = False
                        with torch.no_grad():
                            _, _, restored = actor._forward_micro_batch(batch, 1.0, calculate_success=True)
                            expected = reloaded(
                                batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                position_ids=batch["position_ids"],
                            ).success_logits[:, 3:]
                        torch.testing.assert_close(
                            restored[valid].float(), expected[valid].float(), atol=0.005, rtol=0.02
                        )
                        del actor, manager, wrapped, optimizer, model, reloaded
                        gc.collect()
                        torch.cuda.empty_cache()
            finally:
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
