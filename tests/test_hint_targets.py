import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from omegaconf import OmegaConf

from pipeline.commands.hint_targets import METADATA_KEY, annotate_val, relink_best_hint_acc
from pipeline.core.hint_targets import (
    build_hint_targets,
    optimal_hint_level,
    reference_success_rates,
    select_hint_acc,
)
from verl.trainer.ppo.metric_utils import hint_target_metrics, update_pareto_front
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def eval_results(correct, n=4, counts=True, **config):
    """correct: {source: [n_correct per hint level]}."""
    details = []
    for source, per_level in correct.items():
        for level, c in enumerate(per_level):
            row = {"index": len(details), "source_index": source, "hint_level": level,
                   "samples": [{"correct": i < c} for i in range(n)]}
            if counts:
                row.update(n_samples=n, n_correct=c)
            details.append(row)
    return {"config": {"num_samples": 10, "max_new_tokens": 2048, **config}, "details": details}


class HintTargetTests(unittest.TestCase):
    def test_optimal_level_is_first_strictly_above_threshold_else_fallback(self):
        self.assertEqual(optimal_hint_level((0.9, 1.0)), (0, False))
        self.assertEqual(optimal_hint_level((0.5, 0.75, 1.0)), (1, False))
        self.assertEqual(optimal_hint_level((0.0, 0.25, 0.5)), (2, True))
        self.assertEqual(optimal_hint_level((0.0, 0.25, 0.5), threshold=0.2), (1, False))

    def test_targets_from_counts_or_samples_with_per_problem_max_level(self):
        for counts in (True, False):
            with self.subTest(counts=counts):
                targets = build_hint_targets(eval_results({7: [3, 4], 9: [0, 1, 2, 1]}, counts=counts))
                self.assertEqual(targets[7].p_correct, (0.75, 1.0))
                self.assertEqual((targets[7].optimal_k, targets[7].fallback, targets[7].max_k), (0, False, 1))
                self.assertEqual((targets[9].optimal_k, targets[9].fallback, targets[9].max_k), (3, True, 3))

    def test_rejects_malformed_reference_evaluations(self):
        results = eval_results({1: [1, 2]})
        bad = []
        gap = json.loads(json.dumps(results)); gap["details"][1]["hint_level"] = 2; bad.append(gap)
        dup = json.loads(json.dumps(results)); dup["details"][1]["hint_level"] = 0; bad.append(dup)
        uneven = json.loads(json.dumps(results)); uneven["details"][1]["n_samples"] = 5; bad.append(uneven)
        bad.append(eval_results({1: [1, 2]}, multi_turn=True))
        for results in bad:
            with self.subTest(results=results), self.assertRaises(ValueError):
                reference_success_rates(results)


def composed_results(groups, n=4):
    """groups: {group: (source_indices, {hinted subset: n_correct})}, K=2."""
    details = []
    for group, (sources, correct) in groups.items():
        for subset, c in correct.items():
            details.append({"index": len(details), "source_index": group, "hint_level": len(subset),
                            "hinted_subparts": list(subset), "source_indices": list(sources),
                            "n_samples": n, "n_correct": c})
    return {"config": {"num_samples": 10, "max_new_tokens": 4096}, "details": details}


class ComposedHintTargetTests(unittest.TestCase):
    def test_level_uses_best_subset_and_single_rows_are_unaffected(self):
        results = composed_results({0: ([5, 9], {(): 1, (1,): 1, (2,): 3, (1, 2): 4}),
                                    1: ([2, 7], {(): 3, (1,): 4, (2,): 4, (1, 2): 4})})
        rates = reference_success_rates(results)
        self.assertEqual(rates, {0: (0.25, 0.75, 1.0), 1: (0.75, 1.0, 1.0)})
        self.assertEqual({s: t.optimal_k for s, t in build_hint_targets(results).items()}, {0: 1, 1: 0})

    def test_rejects_missing_duplicate_or_mixed_subsets(self):
        full = {(): 1, (1,): 1, (2,): 3, (1, 2): 4}
        missing = composed_results({0: ([5, 9], {k: v for k, v in full.items() if k != (2,)})})
        duplicate = composed_results({0: ([5, 9], full)})
        duplicate["details"].append(dict(duplicate["details"][1], index=99))
        mixed = composed_results({0: ([5, 9], full)})
        del mixed["details"][0]["hinted_subparts"]
        for results in (missing, duplicate, mixed):
            with self.subTest(results=results), self.assertRaises(ValueError):
                reference_success_rates(results)


class ComposedAnnotateValTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.eval_path = self.root / "rl_val_k2_10s.json"
        self.eval_path.write_text(json.dumps(composed_results({
            0: ([5, 9], {(): 1, (1,): 1, (2,): 3, (1, 2): 4}),
            1: ([2, 7], {(): 3, (1,): 4, (2,): 4, (1, 2): 4}),
        })))

    def tearDown(self):
        self.directory.cleanup()

    def annotate(self, groups):
        prompts = self.root / "rl_val.parquet"
        pq.write_table(pa.table({"index": list(range(len(groups))), "source_indices": groups}), prompts)
        return annotate_val("math", "sys_2_continue_composed", "ref", data_name="math_o2", compose_k=2,
                            ref_eval_path=self.eval_path, prompts_path=prompts,
                            output_path=self.root / "out.parquet", force=True)

    def test_targets_per_group(self):
        table = pq.read_table(self.annotate([[5, 9], [2, 7]]))
        self.assertEqual(table.column("ref_optimal_k").to_pylist(), [1, 0])
        self.assertEqual(json.loads(table.schema.metadata[METADATA_KEY])["compose_k"], 2)

    def test_rejects_groups_composed_differently_from_the_reference(self):
        with self.assertRaisesRegex(ValueError, "different seeds"):
            self.annotate([[9, 5], [2, 7]])


class AnnotateValTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.eval_path = self.root / "rl_val_10s.json"
        self.eval_path.write_text(json.dumps(eval_results({3: [1, 3, 4], 5: [4, 4, 4]})))

    def tearDown(self):
        self.directory.cleanup()

    def write_prompts(self, rows):
        table = pa.table({
            "index": [i for i, _ in enumerate(rows)],
            "primitive": [{"index": source} for source, _ in rows],
            "prompt": [f"p{source}-{level}" for source, level in rows],
            "source_index": [source for source, _ in rows],
            "hint_level": [level for _, level in rows],
        })
        path = self.root / "rl_val.parquet"
        pq.write_table(table, path)
        return path, table

    def annotate(self, prompts, **kwargs):
        return annotate_val("math", "sys_2_rollback", "ref", data_name="math_o2",
                            ref_eval_path=self.eval_path, prompts_path=prompts,
                            output_path=self.root / "out.parquet", **kwargs)

    def test_appends_targets_and_keeps_base_columns(self):
        prompts, base = self.write_prompts([(3, 0), (3, 1), (3, 2), (5, 0), (5, 1)])
        table = pq.read_table(self.annotate(prompts))
        self.assertTrue(table.select(base.column_names).equals(base))
        self.assertEqual(table.column("ref_run_id").to_pylist(), ["ref"] * 5)
        self.assertEqual(table.column("ref_problem_id").to_pylist(), [3, 3, 3, 5, 5])
        self.assertEqual(table.column("ref_optimal_k").to_pylist(), [1, 1, 1, 0, 0])
        self.assertEqual(table.column("ref_should_abstain").to_pylist(), [True, False, False, False, False])
        self.assertEqual(json.loads(table.column("ref_p_correct")[0].as_py()), [0.25, 0.75, 1.0])
        metadata = json.loads(table.schema.metadata[METADATA_KEY])
        self.assertEqual((metadata["ref_run_id"], metadata["threshold"]), ("ref", 0.5))

    def test_skips_when_up_to_date_and_rebuilds_on_change(self):
        prompts, _ = self.write_prompts([(3, 0), (5, 0)])
        output = self.annotate(prompts)
        created = json.loads(pq.read_schema(output).metadata[METADATA_KEY])["created"]
        self.annotate(prompts)
        self.assertEqual(json.loads(pq.read_schema(output).metadata[METADATA_KEY])["created"], created)
        table = pq.read_table(self.annotate(prompts, threshold=0.8))
        self.assertEqual(table.column("ref_optimal_k").to_pylist(), [2, 0])

    def test_rejects_mismatched_problems_levels_and_config(self):
        for rows, kwargs in (
            ([(3, 0)], {}),
            ([(3, 0), (5, 0), (6, 0)], {}),
            ([(3, 3), (5, 0)], {}),
            ([(3, 0), (5, 0)], {"ref_max_new_tokens": 4096}),
        ):
            with self.subTest(rows=rows, kwargs=kwargs):
                prompts, _ = self.write_prompts(rows)
                with self.assertRaises(ValueError):
                    self.annotate(prompts, force=True, **kwargs)
        with self.assertRaises(FileNotFoundError):
            self.eval_path.unlink()
            self.annotate(prompts)


if __name__ == "__main__":
    unittest.main()


class HintTargetMetricTests(unittest.TestCase):
    def test_fixed_levels_chain_per_sample_like_test_time(self):
        # Problem 1 (target 0), levels 0-1, 2 samples; problem 2 (target 2), levels 0-2, 2 samples.
        rows = [  # (problem, level, correct, abstained) in sample order within each level
            (1, 0, True, 0), (1, 0, False, 1),
            (1, 1, False, 0), (1, 1, False, 1),  # sample 1 abstains at the last level -> wrong
            (2, 0, False, 1), (2, 0, False, 1),
            (2, 1, True, 0), (2, 1, False, 1),
            (2, 2, True, 0), (2, 2, True, 0),
        ]
        problem, level, correct, abstained = map(list, zip(*rows))
        target = [0 if p == 1 else 2 for p in problem]
        metrics, summary = hint_target_metrics(problem, target, correct, hint_level=level, abstained=abstained)
        # Final (hints, correct): p1 -> (0, T), (1, F); p2 -> (1, T), (2, T).
        self.assertEqual(summary["acc"], 0.75)
        self.assertEqual(summary["mean_hints"], 1.0)
        # Model histogram [.25, .5, .25] vs target [.5, 0, .5]: |CDF diff| = .25 + .25.
        self.assertAlmostEqual(summary["distance"], 0.5)
        self.assertEqual(metrics["val/hint_target/exact_rate"], 0.5)
        self.assertEqual(metrics["val/hint_target/over_rate"], 0.25)
        self.assertEqual(metrics["val/hint_target/under_rate"], 0.25)
        self.assertEqual(metrics["val/hint_target/target_pct_2"], 0.5)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            hint_target_metrics([1, 1], [0, 0], [True, True], hint_level=[0, 2], abstained=[0, 0])
        with self.assertRaisesRegex(ValueError, "unequal"):
            hint_target_metrics([1, 1, 1], [0] * 3, [True] * 3, hint_level=[0, 0, 1], abstained=[1, 1, 0])

    def test_interactive_uses_rollout_hint_counts(self):
        _, summary = hint_target_metrics([1, 1, 2, 2], [0, 0, 1, 1], [True, False, True, True],
                                         num_hints=[0, 0, 2, 1])
        self.assertEqual((summary["acc"], summary["mean_hints"]), (0.75, 0.75))
        self.assertAlmostEqual(summary["distance"], 0.25)

    def test_pareto_front_keeps_only_non_dominated_points(self):
        front = []
        for step, acc, distance, added in ((25, .5, .3, True), (50, .6, .5, True), (75, .55, .2, True),
                                           (100, .4, .6, False), (125, .55, .2, False)):
            front, was_added = update_pareto_front(front, {"step": step, "acc": acc, "distance": distance})
            self.assertEqual(was_added, added, step)
        self.assertEqual([m["step"] for m in front], [50, 75])

    def test_select_hint_acc_score_floor_and_ties(self):
        front = [{"step": 25, "acc": .30, "distance": .02}, {"step": 50, "acc": .60, "distance": .15},
                 {"step": 75, "acc": .70, "distance": .60}]
        self.assertEqual(select_hint_acc(front, eps=0.1)[0]["step"], 50)  # .55 vs .30 vs .20
        self.assertEqual(select_hint_acc(front, eps=1.0)[0]["step"], 75)
        self.assertEqual(select_hint_acc(front, floor_acc=0.4, eps=0.0, lam=10)[0]["step"], 50)
        self.assertEqual(select_hint_acc(front, floor_acc=0.9), (front[1], False))
        tie = [{"step": 25, "acc": .5, "distance": .05}, {"step": 50, "acc": .5, "distance": .01}]
        self.assertEqual(select_hint_acc(tie)[0]["step"], 50)

    def test_relink_best_hint_acc_records_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            front = [{"step": s, "acc": a, "distance": d, "mean_hints": 0.5, "path": f"hint_pareto/global_step_{s}"}
                     for s, a, d in ((25, .3, .0), (50, .6, .15))]
            for member in front:
                (run / member["path"]).mkdir(parents=True)
            (run / "hint_pareto.json").write_text(json.dumps({"front": front, "floor_acc": .2}))
            relink_best_hint_acc(run)
            self.assertEqual((run / "best_hint_acc").readlink(), Path("hint_pareto/global_step_50"))
            relink_best_hint_acc(run, eps=0.0, lam=10)
            self.assertEqual((run / "best_hint_acc").readlink(), Path("hint_pareto/global_step_25"))
            selected = json.loads((run / "hint_pareto.json").read_text())["selected"]
            self.assertEqual((selected["step"], selected["eps"], selected["lam"]), (25, 0.0, 10))


class HintParetoCheckpointTests(unittest.TestCase):
    def test_trainer_keeps_best_and_front_and_strips_old_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = RayPPOTrainer.__new__(RayPPOTrainer)
            trainer.config = OmegaConf.create({"trainer": {
                "default_local_dir": directory, "save_best": True, "save_hint_pareto": True,
                "best_ckpt_metric": "auto"}})

            def save():
                actor = root / f"global_step_{trainer.global_steps}" / "actor"
                actor.mkdir(parents=True)
                for name in ("model", "optim", "extra_state"):
                    (actor / f"{name}_world_size_1_rank_0.pt").touch()
                trainer._last_saved_step = trainer.global_steps
                trainer._prune_best_checkpoints()

            trainer._save_checkpoint = save
            for step, acc, distance in ((25, .5, .3), (50, .6, .5), (75, .55, .2), (100, .4, .6)):
                trainer.global_steps = step
                trainer.hint_target_summary = {"acc": acc, "distance": distance, "mean_hints": 1.0}
                trainer._maybe_save_best_checkpoint({"val-core/math/reward/mean@4": acc})

            pareto = json.loads((root / "hint_pareto.json").read_text())
            self.assertEqual([m["step"] for m in pareto["front"]], [50, 75])
            self.assertEqual([m["step"] for m in pareto["history"]], [25, 50, 75, 100])
            self.assertEqual((pareto["floor_acc"], pareto["floor_step"]), (.5, 25))
            self.assertEqual(json.loads((root / "best_checkpoint.json").read_text())["step"], 50)
            self.assertEqual(sorted(p.name for p in root.glob("global_step_*")),
                             ["global_step_50", "global_step_75"])
            self.assertEqual(sorted(p.name for p in (root / "global_step_50/actor").iterdir()),
                             ["model_world_size_1_rank_0.pt"])
            self.assertEqual(len(list((root / "global_step_75/actor").iterdir())), 3)

            trainer.hint_target_summary = None
            trainer.global_steps = 125
            with self.assertRaisesRegex(KeyError, "annotated"):
                trainer._maybe_save_best_checkpoint({"val-core/math/reward/mean@4": .7})
