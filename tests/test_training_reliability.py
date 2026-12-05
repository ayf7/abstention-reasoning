import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.tracking import Tracking

import wandb
from pipeline.commands.training import train_rl
from pipeline.core.method import Method
from verl import DataProto


class TrainingReliabilityTests(unittest.TestCase):
    def test_actor_model_preserves_hub_ids_and_resolves_dated_local_checkpoints(self):
        class LaunchCaptured(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "models" / "12_04-method_ac-qwen3-4b" / "model"
            checkpoint.mkdir(parents=True)
            prompts = root / "prompts.parquet"
            prompts.touch()
            for model, expected in (
                ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B"),
                (os.path.relpath(checkpoint), str(checkpoint.resolve())),
            ):
                with (
                    self.subTest(model=model),
                    patch("subprocess.run", side_effect=LaunchCaptured) as launch,
                    self.assertRaises(LaunchCaptured),
                ):
                    train_rl(
                        "countdown",
                        method_name="no_hint_reference",
                        run_id="test",
                        base_model=model,
                        train_prompts_path=prompts,
                        val_prompts_path=prompts,
                        output_path=root / "output",
                        n_gpus_per_node=1,
                        wandb=False,
                    )
                self.assertIn(
                    f"actor_rollout_ref.model.path={expected}", launch.call_args.args[0]
                )

    def test_finish_flushes_ef_charts_and_headlines_once(self):
        for method_name in ("method_e", "method_f"):
            with self.subTest(method=method_name):
                method = Method.load(method_name, "countdown")
                tracker = Tracking(
                    "test",
                    "test",
                    default_backend=[],
                    config={
                        "actor_rollout_ref": {
                            "actor": {"success_loss_weight": method.success_loss_weight}
                        },
                        "data": {"hint_metrics_source": "prompt"},
                    },
                )
                backend = Mock()
                backend.plot = wandb.plot
                backend.Table = wandb.Table
                tracker.logger = {
                    "wandb": backend,
                    **{
                        name: Mock()
                        for name in (
                            "swanlab",
                            "vemlp_wandb",
                            "tensorboard",
                            "clearml",
                            "console",
                        )
                    },
                }
                data = {
                    "val/success/overall/prob_correct": 0.8,
                    "val/success/overall/prob_incorrect": 0.2,
                    "val/success/overall/brier": 0.04,
                    "val-accuracy/hard/1_hint": 0.5,
                    **{
                        f"val/success_policy/{name}": value
                        for name, value in {
                            "accuracy_at_0": 0.5,
                            "precision_at_0": 1.0,
                            "final_accuracy": 1.0,
                            "mean_hints": 0.5,
                        }.items()
                    },
                }
                tracker.log(data, step=42, success_policy_frontier=[(0.5, 1.0, 0.5)])
                tracker.finish()
                tracker.finish()
                tracker.__del__()

                logged = backend.log.call_args.kwargs["data"]
                self.assertEqual(backend.method_calls[-1], call.finish(exit_code=0))
                backend.finish.assert_called_once_with(exit_code=0)
                self.assertEqual(logged["val-accuracy/hard/1_hint"], 0.5)
                self.assertEqual(
                    {key for key in logged if key.startswith("important/")},
                    {
                        f"important/{key}"
                        for key in data
                        if key.startswith("val/success_policy/")
                    },
                )
                chart = logged["success_diagnostics/val_prob_overall"]
                self.assertEqual(
                    chart.table.data, [[42, "correct", 0.8], [42, "incorrect", 0.2]]
                )
                self.assertIn("success_diagnostics/val_brier", logged)
                self.assertIn("success_diagnostics/accuracy_vs_hints", logged)
                self.assertEqual(
                    tracker.success_diagnostics_history["val/success/overall/brier"],
                    {"42": 0.04},
                )
                for name in ("swanlab", "tensorboard", "clearml"):
                    tracker.logger[name].finish.assert_called_once_with()
                tracker.logger["vemlp_wandb"].finish.assert_called_once_with(
                    exit_code=0
                )
                tracker.logger["console"].finish.assert_not_called()
                tracker.logger["console"].log.assert_called_once_with(
                    data=data, step=42
                )

    def test_trainer_finishes_after_logging_on_each_normal_exit(self):
        for mode in ("last_step", "val_only", "exhausted"):
            with self.subTest(mode=mode):
                logger = Mock()
                generated = DataProto.from_dict(
                    tensors={
                        "responses": torch.ones(2, 2, dtype=torch.long),
                        "prompts": torch.ones(2, 2, dtype=torch.long),
                        "attention_mask": torch.ones(2, 4),
                    },
                    meta_info={"timing": {}},
                )
                worker = SimpleNamespace(
                    generate_sequences=Mock(return_value=generated),
                    compute_log_prob=Mock(
                        return_value=DataProto.from_dict(
                            tensors={
                                "old_log_probs": torch.zeros(2, 2),
                                "entropys": torch.zeros(2, 2),
                            },
                        )
                    ),
                    update_actor=Mock(
                        return_value=DataProto.from_dict(meta_info={"metrics": {}})
                    ),
                )
                trainer = SimpleNamespace(
                    config=OmegaConf.create(
                        {
                            "trainer": {
                                "project_name": "test",
                                "experiment_name": "test",
                                "logger": [],
                                "val_only": mode == "val_only",
                                "total_epochs": 1,
                                "profile_steps": None,
                                "use_epsilon": False,
                                "balance_batch": False,
                                "critic_warmup": 0,
                                "test_freq": 1,
                                "save_freq": -1,
                                "esi_redundant_time": 0,
                            },
                            "actor_rollout_ref": {
                                "actor": {"loss_agg_mode": "token-mean"},
                                "rollout": {
                                    "name": "vllm",
                                    "n": 2,
                                    "multi_turn": {"enable": False},
                                },
                            },
                            "reward_model": {"launch_reward_fn_async": False},
                            "algorithm": {
                                "adv_estimator": "grpo",
                                "gamma": 1,
                                "lam": 1,
                                "use_kl_in_reward": False,
                            },
                        }
                    ),
                    total_training_steps=1,
                    train_dataloader=[]
                    if mode == "exhausted"
                    else [
                        {
                            "input_ids": torch.ones(1, 2, dtype=torch.long),
                            "attention_mask": torch.ones(1, 2),
                            "position_ids": torch.zeros(1, 2, dtype=torch.long),
                            "raw_prompt_ids": np.array([[1, 1]], dtype=object),
                        }
                    ],
                    val_reward_fn=Mock(),
                    reward_fn=Mock(),
                    _load_checkpoint=Mock(),
                    _validate=Mock(
                        return_value={"val/success_policy/accuracy_at_0": 0.5}
                    ),
                    success_policy_frontier=[(0.5, 1.0, 0.5)],
                    _maybe_save_best_checkpoint=Mock(),
                    actor_rollout_wg=worker,
                    async_rollout_mode=False,
                    use_reference_policy=False,
                    use_critic=False,
                    use_rm=False,
                    resource_pool_manager=SimpleNamespace(get_n_gpus=lambda: 1),
                )
                with (
                    patch("verl.utils.tracking.Tracking", return_value=logger),
                    patch(
                        "verl.trainer.ppo.ray_trainer.compute_reward",
                        return_value=(torch.ones(2, 2), {"correct": [True, True]}),
                    ),
                    patch(
                        "verl.trainer.ppo.ray_trainer.should_save_ckpt_esi",
                        return_value=False,
                    ),
                ):
                    RayPPOTrainer.fit(trainer)
                logger.finish.assert_called_once_with()
                self.assertEqual(logger.method_calls[-1], call.finish())
                self.assertEqual(logger.log.call_count, 2 if mode == "last_step" else 1)
                self.assertEqual(
                    logger.log.call_args.kwargs["success_policy_frontier"],
                    trainer.success_policy_frontier,
                )
                self.assertEqual(
                    worker.update_actor.call_count, int(mode == "last_step")
                )
