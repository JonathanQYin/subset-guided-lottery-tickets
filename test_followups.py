"""Scientific invariants and interruption recovery for the follow-up workflows."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from baseline import ensure
from common import Experiment, read, save
from prune import discover, score_examples
from run_followups import DEFAULTS, plan, run
from run_prac import critical_ids, discover_prac, round_epochs, stable_masks
from select_subset import select
import test_pipeline as fixtures
from train_sparse import train_sparse


class FollowupTest(unittest.TestCase):
    # Reuse only the synthetic dataset setup, not the original test methods.
    setUp = fixtures.PipelineTest.setUp

    def test_learned_only_quota_pairing_and_cache(self):
        ctx = self.ctx
        checkpoint = read(ensure(ctx, 1))
        for c in range(10):
            ids = ctx.train[ctx.images.labels[ctx.train] == c]
            checkpoint["stats"]["learned"][ids] = torch.tensor([False, True, True, True, True])
            checkpoint["stats"]["forgot"][ids] = torch.tensor([0, 4, 3, 2, 0], dtype=torch.int32)
        save(ctx.epoch_path(1), checkpoint)
        # Use a physically possible reference epoch for the sentinel ordering below.
        with patch("select_subset.ensure", return_value=ctx.epoch_path(1)):
            original = read(select(ctx, "forgetting", .4, 10, "hard"))
            learned_path = select(ctx, "forgetting", .4, 10, "hard", exclude_never_learned=True)
            learned = read(learned_path)
        self.assertNotEqual(original["id"], learned["id"])
        self.assertEqual(learned["class_counts"], [2] * 10)
        self.assertTrue(checkpoint["stats"]["learned"][learned["ids"]].all())
        for c in range(10):
            ids = ctx.train[ctx.images.labels[ctx.train] == c]
            self.assertTrue(set(ids[:2].tolist()).issubset(original["ids"]))
            self.assertTrue(set(ids[1:3].tolist()).issubset(learned["ids"]))
        records = read(learned_path.with_name("scores.pt"))
        self.assertTrue(torch.equal(records["raw_forgetting"], checkpoint["stats"]["forgot"][ctx.train]))
        self.assertFalse(set(learned["ids"]) & set(ctx.val.tolist()))
        with patch("select_subset.ensure", side_effect=AssertionError("cache was missed")):
            self.assertEqual(select(ctx, "forgetting", .4, 10, "hard", exclude_never_learned=True), learned_path)
        with self.assertRaisesRegex(ValueError, "only .* learned images"):
            select(ctx, "forgetting", 1., 1, "hard", exclude_never_learned=True)
        with self.assertRaisesRegex(ValueError, "only to forgetting"):
            select(ctx, "random", exclude_never_learned=True)

    def test_prac_selection_and_mask_stopping(self):
        train = torch.tensor([0, 1, 2, 3, 4])
        used = torch.tensor([0, 1, 2])
        stats = {"forgot": torch.tensor([0, 0, 2, 0, 0]),
                 "learned": torch.tensor([False, True, True, False, False])}
        chosen, forgot, disagree = critical_ids(train, used, stats, 0,
                                                 torch.tensor([0, 1, 2, 3, 4]),
                                                 torch.tensor([0, 1, 2, 0, 4]))
        self.assertEqual(forgot.tolist(), [0, 2])  # never learned is retained by native PrAC
        self.assertEqual(disagree.tolist(), [3])  # a dropped image can reenter
        self.assertEqual(chosen.tolist(), [0, 2, 3])
        a, b = {"w": torch.tensor([True, False])}, {"w": torch.tensor([False, True])}
        ds, active, stop, _ = stable_masks(a, a, 2, [], False, .08, 2)
        self.assertFalse(active or stop)
        ds, active, stop, _ = stable_masks(a, b, 2, ds, active, .08, 2)
        self.assertTrue(active)
        ds, active, stop, _ = stable_masks(b, b, 2, ds, active, .08, 2)
        self.assertFalse(stop)
        _, _, stop, _ = stable_masks(b, b, 2, ds, active, .08, 2)
        self.assertTrue(stop)
        self.assertEqual(round_epochs(25, 11250, 45000), 6)
        self.assertEqual(round_epochs(25, 1, 45000), 1)

    def test_prac_resume_exact_mask_and_final_training(self):
        ctx = self.ctx
        original_save = save
        fired = False

        def interrupt(path, obj):
            nonlocal fired
            original_save(path, obj)
            if Path(path).name == "progress.pt" and obj["phase"] == "train" and not fired:
                fired = True
                raise RuntimeError("simulated interruption")

        with patch("run_prac.save", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                discover_prac(ctx, .8, 2, 3, early_stop=False)
        resumed_path = discover_prac(ctx, .8, 2, 3, early_stop=False)
        resumed = read(resumed_path)
        direct_ctx = Experiment(ctx.recipe, self.root / "direct", self.root, "cpu")
        direct = read(discover_prac(direct_ctx, .8, 2, 3, early_stop=False))
        self.assertEqual(resumed["cost"]["discovery_updates"], direct["cost"]["discovery_updates"])
        self.assertEqual(resumed["surviving"], round(resumed["eligible"] * .2))
        for name, mask in resumed["masks"].items():
            self.assertTrue(torch.equal(mask, direct["masks"][name]), name)
        rounds = [read(p) for p in sorted((resumed_path.parent / "rounds").glob("*.pt"))]
        self.assertTrue(torch.equal(rounds[0]["next_ids"], rounds[1]["input_ids"]))
        self.assertEqual(rounds[0]["disagreement_count"], 0)
        for record in rounds:
            self.assertEqual(int(record["stats"]["observations"][ctx.val].sum()), 0)
            self.assertFalse(set(record["next_ids"].tolist()) & set(ctx.val.tolist()))
        for name, mask in rounds[1]["masks"].items():
            self.assertFalse((mask & ~rounds[0]["masks"][name]).any())
        final = read(train_sparse(ctx, resumed_path, 1))
        self.assertEqual(final["pruning"]["method"], "prac")
        self.assertEqual(final["init_id"], resumed["init_id"])
        self.assertEqual(sum(map(sum, final["metrics"]["confusion"])), len(ctx.val))
        with patch("run_prac.ensure", side_effect=AssertionError("cached mask retrained")):
            self.assertEqual(discover_prac(ctx, .8, 2, 3, early_stop=False), resumed_path)

    def test_scoring_counts_cache_and_recorded_ids(self):
        ctx = self.ctx
        subset = read(select(ctx, "random", .8))
        small = score_examples(torch.tensor(subset["ids"]), ctx.images.labels, 10, 0)
        large = score_examples(torch.tensor(subset["ids"]), ctx.images.labels, 30, 0)
        self.assertTrue(set(small.tolist()).issubset(large.tolist()))
        self.assertEqual(len(large), 30)
        for method in ("snip", "grasp"):
            a = read(discover(ctx, subset, method, .8, score_count=10))
            b = read(discover(ctx, subset, method, .8, score_count=30))
            self.assertNotEqual(a["id"], b["id"])
            self.assertEqual(len(b["scoring"]["ids"]), 30)
            self.assertTrue(set(a["scoring"]["ids"]).issubset(b["scoring"]["ids"]))

    def test_followup_plan_and_end_to_end_export(self):
        self.assertEqual(len(plan(DEFAULTS)), 87)
        self.assertEqual(len(plan(DEFAULTS | {"seeds": [0]})), 29)
        for invalid in ({"seeds": [0, 0]}, {"score_examples": [0]}, {"stages": ["typo"]}):
            with self.assertRaises(ValueError):
                plan(DEFAULTS | invalid)
        cfg = DEFAULTS | {"seeds": [0], "batch_size": 10, "baseline_epochs": 2,
                          "final_epochs": 1, "reference_epoch": 1, "stages": ["prac"],
                          "rounds": 2, "prac_base_epochs": 2, "prac_early_stop": False}
        out = run(cfg, self.root, self.root, "cpu")
        self.assertEqual(read(out / "progress.json")["completed"], 1)
        self.assertEqual(read(out / "progress.json")["status"], "complete")
        self.assertTrue((out / "results.csv").exists())
        self.assertEqual(len(read(out / "results.json")), 1)
        with patch("run_prac.train_pass", side_effect=AssertionError("unexpected retraining")):
            run(cfg, self.root, self.root, "cpu")
        self.assertTrue(read(out / "results.json")[0]["reused_final"])


if __name__ == "__main__":
    unittest.main()
