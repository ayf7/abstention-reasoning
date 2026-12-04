import unittest
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.metric_utils import accuracy_by_hint_level, compute_data_metrics
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from verl import DataProto


class GroupedAccuracyTests(unittest.TestCase):
    def test_training_preserves_prompt_alignment_and_requested_hint_metrics(self):
        batch = DataProto.from_dict(
            tensors={
                "responses": torch.zeros(4, 2, dtype=torch.long),
                "attention_mask": torch.ones(4, 4),
                "response_mask": torch.ones(4, 2),
                **{
                    name: torch.zeros(4, 2)
                    for name in (
                        "token_level_scores",
                        "token_level_rewards",
                        "advantages",
                        "returns",
                    )
                },
            },
            non_tensors={
                "hint_level": np.array([0, 1, 1, 2], dtype=object),
                "variant": np.array(
                    ["Easy", "Hard", "Hard", "composed_k2"], dtype=object
                ),
                "correct": np.array([True, False, True, True], dtype=object),
                "num_hints": np.array([0, 0, 0, 0], dtype=object),
            },
        ).repeat(2, interleave=True)
        batch.reorder(torch.tensor([6, 0, 3, 7, 5, 4, 1, 2]))
        metrics = compute_data_metrics(batch, use_critic=False)
        self.assertEqual(metrics["accuracy/overall"], 0.75)
        self.assertEqual(metrics["accuracy/0_hints"], 1)
        self.assertEqual(metrics["accuracy/1_hint"], 0.5)
        self.assertEqual(metrics["accuracy/hard/overall"], 0.5)
        self.assertEqual(metrics["accuracy/composed_k2/2_hints"], 1)
        self.assertNotIn("accuracy/easy/2_hints", metrics)
        self.assertEqual(metrics["rollout/num_hints/mean"], 0)
        self.assertEqual(metrics["precision/hints_0"], 0.75)
        del batch.non_tensor_batch["hint_level"]
        metrics = compute_data_metrics(batch, use_critic=False)
        self.assertEqual(metrics["accuracy/overall"], 0.75)
        self.assertNotIn("accuracy/1_hint", metrics)

    def test_validation_aggregates_rollouts_across_unequal_batches(self):
        def batch(indices, levels, variants, correct):
            n = len(indices)
            return {
                "input_ids": torch.tensor(indices).reshape(n, 1),
                "attention_mask": torch.ones(n, 1),
                "position_ids": torch.zeros(n, 1, dtype=torch.long),
                "raw_prompt_ids": np.array(indices, dtype=object),
                "data_source": np.array(["test"] * n, dtype=object),
                "hint_level": np.array(levels, dtype=object),
                "variant": np.array(variants, dtype=object),
                "expected_correct": np.array(correct, dtype=object),
            }

        def reward(data, return_dict):
            correct = data.non_tensor_batch["expected_correct"].tolist()
            return {
                "reward_tensor": torch.tensor(correct, dtype=torch.float32).reshape(
                    -1, 1
                ),
                "reward_extra_info": {"correct": correct, "num_hints": [0] * len(data)},
            }

        for missing_variant in (False, True):
            with self.subTest(missing_variant=missing_variant):
                batches = [
                    batch([1], [1], ["Hard"], [True]),
                    batch(
                        [2, 3, 4],
                        [1, 1, 0],
                        ["Hard", "Hard", "Easy"],
                        [False, False, True],
                    ),
                ]
                if missing_variant:
                    del batches[-1]["variant"]
                trainer = SimpleNamespace(
                    config=OmegaConf.create(
                        {
                            "actor_rollout_ref": {
                                "actor": {},
                                "rollout": {"val_kwargs": {"n": 2, "do_sample": True}},
                            },
                            "reward_model": {"enable": False},
                            "trainer": {},
                            "data": {"hint_metrics_source": "prompt"},
                        }
                    ),
                    val_dataloader=batches,
                    val_reward_fn=reward,
                    tokenizer=SimpleNamespace(
                        eos_token_id=1,
                        pad_token_id=0,
                        decode=lambda ids, **kwargs: str(ids.tolist()),
                    ),
                    async_rollout_mode=False,
                    actor_rollout_wg=SimpleNamespace(
                        world_size=1,
                        generate_sequences=lambda data: DataProto.from_dict(
                            tensors={
                                "responses": torch.zeros(len(data), 1, dtype=torch.long)
                            },
                        ),
                    ),
                    _maybe_log_val_generations=lambda **kwargs: None,
                )
                metrics = RayPPOTrainer._validate(trainer)
                self.assertEqual(metrics["val/accuracy/hint_0"], 1)
                self.assertAlmostEqual(metrics["val/precision/hints_1"], 1 / 3)
                if missing_variant:
                    self.assertFalse(
                        any(key.startswith("val-accuracy/") for key in metrics)
                    )
                else:
                    self.assertEqual(metrics["val-accuracy/overall"], 0.5)
                    self.assertAlmostEqual(metrics["val-accuracy/hard/1_hint"], 1 / 3)
                    self.assertEqual(metrics["val-accuracy/easy/0_hints"], 1)
                    self.assertNotIn("val-accuracy/easy/1_hint", metrics)

    def test_rejects_misaligned_or_invalid_hint_metadata(self):
        for levels, variants in (
            ([0, 1], ["Easy"]),
            ([None], ["Easy"]),
            ([-1], ["Easy"]),
            ([0.5], ["Easy"]),
            ([True], ["Easy"]),
        ):
            with (
                self.subTest(levels=levels, variants=variants),
                self.assertRaises(ValueError),
            ):
                accuracy_by_hint_level([True], levels, variants, "accuracy")
        self.assertEqual(accuracy_by_hint_level([], [], [], "accuracy"), {})
