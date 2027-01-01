"""sys_1_joint_composed: before thinking, answer every subpart or request one unsolved subpart's
solution with <request>i</request>."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.commands.chaining import chain_results
from pipeline.commands.data import create_prompts
from pipeline.core.io import load_json, save_json
from pipeline.core.method import Method
from pipeline.tasks import get_task

REPO = Path(__file__).resolve().parents[1]
TAG = "<request>i</request>"
ANSWER = "<think>x</think>\n<answer_1>12</answer_1>\n<answer_2>6</answer_2>"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def math_gt(hinted=()):
    return {"num_subparts": 2, "hinted_subparts": list(hinted),
            "subproblems": [{"problem": "p", "answer": "12"}, {"problem": "q", "answer": "6"}]}


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.abstain = load("verl/recipe/shared/abstain_reward.py", "s1jc_abstain_reward")
        cls.composed = load("verl/recipe/shared/composed_reward.py", "s1jc_composed_reward")

    def score(self, response, hinted=()):
        return self.abstain.compute_score_abstain(
            "math", response, math_gt(hinted), {},
            abstain_base_path=str(REPO / "verl/recipe/shared/composed_reward.py"),
            abstain_position_allowed="before_think", abstain_score=0.5, abstain_tag=TAG,
            base_reward_path=str(REPO / "verl/recipe/math/reward_function.py"), compose_aggregate="mean")

    def flags(self, result):
        return (result["score"], bool(result["correct"]), result["abstained"], result["misplaced_abstain"],
                result["requested_subpart"])

    def test_valid_requests_name_an_unsolved_subpart(self):
        self.assertEqual(self.flags(self.score("<request>1</request>")), (0.5, False, 1.0, 0.0, 1.0))
        self.assertEqual(self.flags(self.score(" <request>2</request>\n", hinted=[1])), (0.5, False, 1.0, 0.0, 2.0))

    def test_invalid_requests_score_zero(self):
        for response, hinted in (("<request>1</request>", [1]), ("<request>3</request>", []),
                                 ("<request>1</request>", [1, 2]), ("<request></request>", []),
                                 ("<request>1</request> then more", []), ("<think>x <request>1</request>", [])):
            with self.subTest(response=response, hinted=hinted):
                self.assertEqual(self.flags(self.score(response, hinted)), (0.0, False, 0.0, 1.0, 0.0))

    def test_answers_use_the_composed_score(self):
        self.assertEqual(self.flags(self.score(ANSWER)), (1.0, True, 0.0, 0.0, 0.0))
        partial = self.score(ANSWER.replace(">6<", ">7<"), hinted=[1])
        self.assertEqual(partial["correct"], False)
        self.assertGreater(partial["score"], 0.0)
        self.assertLess(partial["score"], 1.0)

    def test_answer_without_opening_think_is_malformed(self):
        result = self.score(ANSWER.removeprefix("<think>"))
        self.assertEqual((result["score"], result["malformed"]), (0.0, True))

    def test_the_marker_needs_subpart_fields(self):
        with self.assertRaises(ValueError):
            self.abstain.apply_abstain({"correct": False}, "<request>1</request>", "before_think", 0.5, TAG)

    def test_batch_scorer_applies_the_same_abstention(self):
        seen = []

        def fake_batch(data_sources, texts, ground_truths, extra_infos=None, **kwargs):
            seen.extend(texts)
            return [{"score": 1.0, "correct": True, "malformed": False} for _ in texts]

        with patch.object(self.composed, "compute_score_batch", fake_batch):
            results = self.composed.compute_score_abstain(
                ["leetcode"] * 3, ["<request>2</request>", ANSWER, "<request>2</request>"],
                [math_gt(), math_gt(), math_gt([2])], abstain_position_allowed="before_think",
                abstain_score=0.5, abstain_tag=TAG)
        self.assertEqual(seen[1], ANSWER.removeprefix("<think>"))
        self.assertEqual([(r["score"], r["correct"], r["requested_subpart"]) for r in results],
                         [(0.5, 0.0, 2.0), (1.0, 1.0, 0.0), (0.0, 0.0, 0.0)])


class HintLoopTests(unittest.TestCase):
    def ingest(self, text):
        from verl.workers.rollout.hint_loop import Generation, HintLoop, HintLoopConfig, RolloutState

        def tokenizer(t, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in t]}

        loop = HintLoop(engine=None, tokenizer=tokenizer,
                        config=HintLoopConfig(max_hints=0, abstain_tag=TAG, opens_think=True))
        st = RolloutState(index=0, prompt_ids=[1], hints=[])
        more = loop.ingest(st, Generation(text=text, token_ids=[ord(c) for c in text]))
        return more, st

    def test_subpart_request_ends_the_rollout_without_a_hint(self):
        more, st = self.ingest("<request>2</request>")
        self.assertEqual((more, st.completed, st.num_hints, st.malformed), (False, True, 0, False))


def countdown_problems(n):
    return [{"index": i, "numbers": [i, 1], "target": i + 1, "answer": f"({i} + 1)",
             "hint_exprs": [f"({i} + 1)"], "variant": "2_operands"} for i in range(n)]


class PromptTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.data_root = Path(temp_dir.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.data_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_every_solved_subset_is_a_prompt(self):
        save_json(self.data_root / "countdown" / "problems" / "eval.json", countdown_problems(4))
        output = create_prompts("countdown", method_name="sys_1_joint_composed", split_name="eval", compose_k=2)
        records = load_json(output)
        self.assertEqual(output.name, "eval__sys_1_joint_composed__k2.json")
        self.assertEqual(len(records), 8)
        by_source = {}
        for r in records:
            self.assertEqual(r["ground_truth"]["hinted_subparts"], r["hinted_subparts"])
            self.assertEqual(r["hint_level"], len(r["hinted_subparts"]))
            self.assertNotEqual(r["prompt"][-1]["role"], "assistant")
            by_source.setdefault(r["source_index"], []).append(tuple(r["hinted_subparts"]))
        for subsets in by_source.values():
            self.assertEqual(sorted(subsets), [(), (1,), (1, 2), (2,)])
        solved = next(r for r in records if r["hinted_subparts"] == [2])
        content = solved["prompt"][-1]["content"]
        self.assertIn("<request>i</request>", content)
        self.assertIn(solved["ground_truth"]["subproblems"][1]["answer"], solved["hint_sequence"])


def subset_eval(generations_by_subset, source=3):
    """An eval with one row per solved subset; generations_by_subset maps subset -> [(generation, correct)]."""
    details = []
    for n, (subset, samples) in enumerate(generations_by_subset.items()):
        details.append({
            "index": source * 10 + n, "source_index": source, "hinted_subparts": list(subset),
            "hint_level": len(subset), "variant": "composed_k2", "level": 1,
            "ground_truth": {"num_subparts": 2, "hinted_subparts": list(subset)},
            "samples": [{"generation": g, "correct": c, "token_count": 1, "finish_reason": "stop"}
                        for g, c in samples],
        })
    return {"config": {"num_samples": 2, "multi_turn": False}, "details": details}


class ChainTests(unittest.TestCase):
    def test_requests_move_to_the_row_with_that_subpart_solved(self):
        results = subset_eval({
            (): [("<request>2</request>", False), ("<request>1</request>", False)],
            (1,): [(ANSWER, False), ("<request>2</request>", False)],
            (2,): [(ANSWER, True), (ANSWER, False)],
            (1, 2): [(ANSWER, True), ("<request>1</request>", False)],
        })
        chained = chain_results(results, Method.load("sys_1_joint_composed", "math"))
        first, second = chained["details"][0]["samples"]
        self.assertEqual([t["hinted_subparts"] for t in first["chain"]], [[], [2]])
        self.assertEqual((first["num_hints"], first["correct"], first["abstained"]), (1, True, False))
        self.assertEqual([t["hinted_subparts"] for t in second["chain"]], [[], [1], [1, 2]])
        # A request once every subpart is solved is invalid, so the chain ends there, incorrect.
        self.assertEqual((second["num_hints"], second["correct"], second["abstained"]), (2, False, False))
        self.assertTrue(second["chain"][-1]["misplaced_abstain"])

    def test_max_hints_caps_the_chain(self):
        results = subset_eval({
            (): [("<request>1</request>", False)] * 2,
            (1,): [("<request>2</request>", False)] * 2,
            (2,): [(ANSWER, True)] * 2,
            (1, 2): [(ANSWER, True)] * 2,
        })
        chained = chain_results(results, Method.load("sys_1_joint_composed", "math"), max_hints=1)
        sample = chained["details"][0]["samples"][0]
        self.assertEqual((sample["num_hints"], sample["abstained"], sample["stop_reason"]), (1, True, "max_hints"))

    def test_missing_subsets_are_rejected(self):
        results = subset_eval({(): [(ANSWER, True)] * 2, (1,): [(ANSWER, True)] * 2})
        with self.assertRaises(ValueError):
            chain_results(results, Method.load("sys_1_joint_composed", "math"))


class HintTargetTests(unittest.TestCase):
    def test_validation_chains_over_solved_subsets(self):
        from verl.trainer.ppo.metric_utils import hint_target_metrics

        # One problem (target 1), two samples per solved set, rows: (), (1,), (2,), (1, 2).
        subsets = [(), (), (1,), (1,), (2,), (2,), (1, 2), (1, 2)]
        abstained = [1, 1, 0, 1, 0, 0, 0, 0]
        requested = [1, 2, 0, 2, 0, 0, 0, 0]
        correct = [False, False, True, False, False, True, True, True]
        metrics, summary = hint_target_metrics(
            problem_ids=[0] * 8, target_k=[1] * 8, correct=correct, hint_level=None,
            abstained=abstained, hinted_subparts=subsets, requested_subpart=requested)
        # Sample 0: () -> (1,) answers correctly with 1 hint; sample 1: () -> (2,) answers correctly.
        self.assertEqual(summary, {"acc": 1.0, "distance": 0.0, "mean_hints": 1.0})
        self.assertEqual(metrics["val-hint-target/num_samples"] if "val-hint-target/num_samples" in metrics
                         else next(v for k, v in metrics.items() if k.endswith("/num_samples")), 2)


class SftBuilderTests(unittest.TestCase):
    def test_hardest_rows_request_and_the_rest_answer_stitched(self):
        builder = load("scripts/build_sys_1_joint_composed_sft.py", "s1jc_builder")
        problems = countdown_problems(4)
        rows = []
        for source, (a, b) in enumerate(((0, 1), (2, 3))):
            for n, solved in enumerate(([], [1], [2], [1, 2])):
                rows.append({"index": source * 4 + n, "source_index": source, "source_indices": [a, b],
                             "hinted_subparts": solved, "hint_level": len(solved),
                             "hint_sequence": "\n\n".join(f"Solution to Subpart {i}:\n({[a, b][i - 1]} + 1)"
                                                          for i in solved),
                             "ground_truth": {"num_subparts": 2, "hinted_subparts": solved}})
        pass_rates = {0: 0.25, 1: 1.0, 2: 0.75, 3: 0.5}
        task = get_task("countdown")
        probe = [{"index": p["index"], "ground_truth": task.get_ground_truth(p),
                  "pass_rate": pass_rates[p["index"]], "num_samples": 4,
                  "samples": [{"generation": f"work {p['index']}\n</think>\n<answer>({p['index']} + 1)</answer>"
                               if j < pass_rates[p["index"]] * 4 else "bad\n</think>\n<answer>0</answer>",
                               "correct": j < pass_rates[p["index"]] * 4, "token_count": 10} for j in range(4)]}
                 for p in problems]
        graded = []

        def grade(ground_truths, generations):
            graded.extend(generations)
            return [(True, {}) for _ in generations]

        out, missing, stats = builder.build(probe, [], rows, problems, "countdown", {0: 0.75, 1: 0.25}, 0,
                                            grade=grade)
        self.assertEqual(missing, set())
        abstains = [r for r in out if r["abstained"]]
        self.assertEqual(len(abstains), 2)
        for r in abstains:
            # The unsolved subpart with the lowest pass rate is requested.
            unsolved = [n for n in (1, 2) if n not in r["hinted_subparts"]]
            lowest = min(unsolved, key=lambda n: pass_rates[r["source_indices"][n - 1]])
            self.assertEqual(r["generation"], f"<request>{lowest}</request>")
            self.assertEqual(r["requested_subpart"], lowest)
        # Row pass rate = product over unsolved subparts: source 0's (), (2,) are hardest (0.25).
        self.assertEqual({(r["source_index"], tuple(r["hinted_subparts"])) for r in abstains},
                         {(0, ()), (0, (2,))})
        for r in out:
            if not r["abstained"]:
                self.assertTrue(r["generation"].startswith("<think>"))
                self.assertIn("<answer_1>", r["generation"])
                self.assertIn("<answer_2>", r["generation"])


class TrainRlRoutingTests(unittest.TestCase):
    """The RL reward must score the subpart request, not fall through to the plain composed scorer."""

    def resolved(self, task, problems):
        from pipeline.commands.training import train_rl

        class Captured(Exception):
            pass

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch("pipeline.core.method.DATA_ROOT", root):
                for split in ("rl_train", "rl_val"):
                    save_json(root / task / "problems" / f"{split}.json", problems)
                    create_prompts(task, method_name="sys_1_joint_composed", split_name=split, compose_k=2)
                with patch("subprocess.run", side_effect=Captured) as run:
                    with self.assertRaises(Captured):
                        train_rl(task, method_name="sys_1_joint_composed", compose_k=2, run_id="t",
                                 base_model=str(root / "base"), output_path=root / "out", wandb=False,
                                 reward_kwargs_overrides={"abstain_score": "0.3"})
                return run.call_args.args[0]

    def test_per_sample_task_routes_through_abstain_reward(self):
        cmd = self.resolved("countdown", countdown_problems(8))
        self.assertIn(f"custom_reward_function.path={REPO}/verl/recipe/shared/abstain_reward.py", cmd)
        self.assertIn(f"+custom_reward_function.reward_kwargs.abstain_base_path={REPO}/verl/recipe/shared/composed_reward.py", cmd)
        self.assertIn("+method.params.abstain_score=0.3", cmd)
        self.assertFalse(any("method.params.reward_function" in a for a in cmd))

    def test_batch_task_routes_to_composed_abstain(self):
        TC = load(REPO / "tests" / "test_composed.py", "test_composed_for_routing")
        cmd = self.resolved("leetcode", TC.leetcode_problems(8))
        self.assertIn(f"custom_reward_function.path={REPO}/verl/recipe/shared/composed_reward.py", cmd)
        self.assertIn("reward_model.reward_manager=batch", cmd)
        self.assertFalse(any("method.params.reward_function" in a for a in cmd))


if __name__ == "__main__":
    unittest.main()
