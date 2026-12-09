"""Small regression fixtures for checkpoints, masks, and experiment comparisons."""
import tempfile
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from baseline import ensure
from common import Experiment, Recipe, digest, read, save
from models import Classifier, eligible
from prune import (METHODS as PRUNERS, discover, exact_keep, score_examples, critical_ids,
                   discover_prac, round_epochs, stable_masks)
from report import mask_overlap
from run_experiments import (DEFAULTS, plan, FOLLOWUP_DEFAULTS, plan_followups,
                             run_followups, parse_cli, main as runner_main)
from select_subset import METHODS as SELECTORS, select
from train_sparse import train_sparse


class PipelineTest(unittest.TestCase):
    def setUp(self):
        local = tempfile.TemporaryDirectory()
        self.addCleanup(local.cleanup)
        self.root = Path(local.name)
        rng = np.random.default_rng(8)
        fixture = SimpleNamespace(data=rng.integers(0, 256, (60, 32, 32, 3), dtype=np.uint8),
                                  targets=[i % 10 for i in range(60)])
        mocked = patch.object(Experiment, "dataset", return_value=fixture)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.ctx = Experiment(Recipe(batch_size=10, baseline_epochs=2), self.root, self.root, "cpu")

    def test_checkpoint_resume(self):
        ctx = self.ctx
        ensure(ctx, 1)
        ck = read(ensure(ctx, 2))
        other = Experiment(ctx.recipe, self.root / "direct", self.root, "cpu")
        direct = read(ensure(other, 2))
        self.assertEqual(ck["init_id"], direct["init_id"])
        self.assertTrue(all(torch.equal(t, direct["model"][k]) for k, t in ck["model"].items()))
        self.assertTrue(torch.all(ck["stats"]["observations"][ctx.train] == 2))
        self.assertEqual(int(ck["stats"]["observations"][ctx.val].sum()), 0)

    def test_selectors(self):
        for method in SELECTORS:
            with self.subTest(method=method):
                artifact = read(select(self.ctx, method, .4, 1, "mixed", 2))
                self.assertEqual(artifact["class_counts"], [2] * 10)
                self.assertEqual(len(set(artifact["ids"])), 20)
                self.assertFalse(set(artifact["ids"]).intersection(self.ctx.val.tolist()))
        self.assertEqual(select(self.ctx, "random", .4, 1), select(self.ctx, "random", .4, 2))

    def test_full_magnitude_uses_saved_baseline(self):
        ctx = self.ctx
        dense_path = ensure(ctx, ctx.recipe.baseline_epochs)
        dense = read(dense_path)
        with patch("baseline.train_pass", side_effect=AssertionError("baseline retrained")), \
             patch("prune.train_pass", side_effect=AssertionError("extra discovery training")):
            path = discover(ctx, method="magnitude", sparsity=.9)
        mask = read(path)
        weights = {k: dense["model"][k].abs() for k in eligible(ctx.model())}
        active = {k: torch.ones_like(v, dtype=torch.bool) for k, v in weights.items()}
        target = round(.1 * sum(v.numel() for v in weights.values()))
        expected = exact_keep(weights, active, target)
        self.assertEqual(mask["surviving"], target)
        for k, v in expected.items():
            self.assertTrue(torch.equal(mask["masks"][k], v), k)
        self.assertEqual(mask["cost"]["reference_updates"], dense["updates"])
        self.assertEqual(mask["cost"]["reference_seconds"], dense["seconds"])
        self.assertEqual(mask["cost"]["discovery_updates"], 0)
        self.assertEqual(mask["rounds"], [{"round": 1, "survivors": target, "updates": 0,
                                           "checkpoint": dense_path.name}])
        with patch("prune.ensure", side_effect=AssertionError("cached mask was rebuilt")):
            self.assertEqual(discover(ctx, method="magnitude", sparsity=.9, updates=dense["updates"]), path)

    def test_discovery_trains_for_other_schedules_subsets_and_imp(self):
        ctx = self.ctx
        subset = read(select(ctx, "random", .4))
        full_updates = 10  # 50 training examples, batches of 10, two baseline epochs.
        for method, source, updates in [("magnitude", None, 5), ("magnitude", subset, full_updates),
                                        ("imp", None, full_updates)]:
            with self.subTest(method=method, subset=source is not None, updates=updates):
                mask = read(discover(ctx, source, method, .9, updates=updates, rounds=2))
                self.assertEqual(mask["cost"]["discovery_updates"], updates)
                self.assertNotIn("checkpoint", mask["rounds"][0])
        self.assertFalse(ctx.epoch_path(ctx.recipe.baseline_epochs).exists())

    def test_masks_and_training(self):
        ctx = self.ctx
        source = read(select(ctx, "random", .6))
        for method in PRUNERS:
            with self.subTest(method=method):
                path = discover(ctx, source, method, .8, 2, 2, 20, 2)
                artifact = read(path)
                masks = artifact["masks"]
                count = sum(int(m.sum()) for m in masks.values())
                self.assertEqual(count, round(.2 * artifact["eligible"]))
                self.assertEqual(artifact["surviving"], count)
                self.assertTrue(all(m.dtype == torch.bool for m in masks.values()))
                self.assertEqual(mask_overlap(masks, masks), 1)
                if method == "imp":
                    dest = train_sparse(ctx, path, 1)
                    self.assertEqual(dest, train_sparse(ctx, path, 1))
                    metrics = read(dest)["metrics"]
                    self.assertEqual(sum(map(sum, metrics["confusion"])), len(ctx.val))
                    trained = read(dest.with_name("checkpoint.pt"))["model"]
                    for name, mask in masks.items():
                        self.assertTrue(torch.equal(trained[name + "_mask"].bool(), mask))
                        self.assertTrue(torch.all((trained[name + "_orig"] * mask)[~mask] == 0))

    def test_cutoff_ties_and_sweep_deduplication(self):
        values = {"a": torch.tensor([8., 1., 1.]), "b": torch.ones(4)}
        active = {k: torch.ones_like(v, dtype=torch.bool) for k, v in values.items()}
        active["a"][0] = False
        result = exact_keep(values, active, 3)
        self.assertEqual(sum(int(t.sum()) for t in result.values()), 3)
        self.assertFalse(result["a"][0])
        _, jobs = plan(DEFAULTS | {"reference_epochs": [5, 10, 15], "pruners": ["synflow", "snip"]})
        self.assertEqual(sum(p == "synflow" for _, p, _ in jobs), 1)
        self.assertEqual(sum(s[0] == "random" for s, _, _ in jobs), 1)

    def test_vgg_shape_and_head(self):
        model = Classifier("vgg19").eval()
        with torch.no_grad():
            logits, h = model(torch.zeros(2, 3, 32, 32), return_features=True)
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(h.shape, (2, 512))
        self.assertEqual(len(eligible(model)), 17)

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

        with patch("prune.save", side_effect=interrupt):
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
        with patch("prune.ensure", side_effect=AssertionError("cached mask retrained")):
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
        self.assertEqual(len(plan_followups(FOLLOWUP_DEFAULTS)), 87)
        self.assertEqual(len(plan_followups(FOLLOWUP_DEFAULTS | {"seeds": [0]})), 29)
        for invalid in ({"seeds": [0, 0]}, {"score_examples": [0]}, {"stages": ["typo"]}):
            with self.assertRaises(ValueError):
                plan_followups(FOLLOWUP_DEFAULTS | invalid)
        cfg = FOLLOWUP_DEFAULTS | {"seeds": [0], "batch_size": 10, "baseline_epochs": 2,
                          "final_epochs": 1, "reference_epoch": 1, "stages": ["prac"],
                          "rounds": 2, "prac_base_epochs": 2, "prac_early_stop": False}
        out = run_followups(cfg, self.root, self.root, "cpu")
        self.assertEqual(read(out / "progress.json")["completed"], 1)
        self.assertEqual(read(out / "progress.json")["status"], "complete")
        self.assertTrue((out / "results.csv").exists())
        self.assertEqual(len(read(out / "results.json")), 1)
        with patch("prune.train_pass", side_effect=AssertionError("unexpected retraining")):
            run_followups(cfg, self.root, self.root, "cpu")
        self.assertTrue(read(out / "results.json")[0]["reused_final"])


class RunnerCliTest(unittest.TestCase):
    def test_original_sweep_config_and_dispatch(self):
        config = Path(__file__).parent / "configs" / "smoke.json"
        args, cfg = parse_cli(["--config", str(config), "--dry-run"])
        self.assertEqual(args.workflow, "sweep")
        self.assertEqual(cfg, DEFAULTS | read(config))
        with patch("run_experiments.run") as runner, patch("run_experiments.run_followups") as followups:
            runner_main(["--config", str(config), "--dry-run"])
        self.assertEqual(runner.call_args.args[0], cfg)
        self.assertTrue(runner.call_args.args[-1])
        followups.assert_not_called()
        _, overridden = parse_cli(["--subset-fraction", ".2", ".25", "--sparsity", ".8", ".9",
                                    "--score-examples", "4096", "--exclude-never-learned"])
        self.assertEqual(overridden["fractions"], [.2, .25])
        self.assertEqual(overridden["sparsities"], [.8, .9])
        self.assertEqual(overridden["score_examples"], 4096)
        self.assertTrue(overridden["exclude_never_learned"])

    def test_followup_defaults_keep_existing_manifest_identity(self):
        args, cfg = parse_cli(["--workflow", "followups", "--status"])
        self.assertEqual(cfg, FOLLOWUP_DEFAULTS)
        self.assertEqual(digest(["followups-v1", cfg, False]), "0733a45cf7350dcb09ad")
        self.assertEqual(len(plan_followups(cfg)), 87)
        config = Path(__file__).parent / "configs" / "followups_resnet32.json"
        auto, auto_cfg = parse_cli(["--config", str(config), "--status"])
        self.assertEqual(auto.workflow, "followups")
        self.assertEqual(auto_cfg, cfg)
        with patch("run_experiments.run_followups") as runner:
            runner_main(["--workflow", "followups", "--seeds", "0", "--status"])
        self.assertTrue(runner.call_args.args[-1])
        self.assertEqual(digest(["followups-v1", runner.call_args.args[0], False]), "92e95c8eb9a57665138d")

    def test_scoring_and_prac_workflow_options(self):
        _, cfg = parse_cli(["--workflow", "followups", "--stages", "scoring", "--seeds", "1",
                            "--subset-fraction", ".2", "--score-examples", "256", "4096", "all"])
        self.assertEqual(cfg["score_examples"], [256, 4096, "all"])
        self.assertEqual(len(plan_followups(cfg)), 18)
        _, prac = parse_cli(["--workflow", "prac", "--seed", "0", "--arch", "resnet32", "--sparsity", ".95",
                             "--base-epochs", "12", "--final-epochs", "200", "--no-dynamic-epochs"])
        self.assertEqual(prac["stages"], ["prac"])
        self.assertEqual(prac["sparsity"], .95)
        self.assertEqual(prac["prac_base_epochs"], 12)
        self.assertFalse(prac["prac_dynamic_epochs"])
        self.assertEqual(len(plan_followups(prac)), 1)

    def test_prac_discovery_only_skips_final_and_dense_training(self):
        with patch("run_experiments.Experiment") as context, \
             patch("run_experiments.discover_prac", return_value=Path("mask.pt")) as discover_only, \
             patch("run_experiments.run_followups") as followups, \
             patch("run_experiments.dense_metrics") as dense, \
             patch("run_experiments.train_sparse") as final:
            self.assertEqual(runner_main(["--workflow", "prac", "--seeds", "0", "--discovery-only"]), [Path("mask.pt")])
        discover_only.assert_called_once()
        followups.assert_not_called()
        dense.assert_not_called()
        final.assert_not_called()
        with patch("run_experiments.Experiment", side_effect=AssertionError("dry run loaded data")), \
             patch("run_experiments.run_followups") as runner:
            runner_main(["--workflow", "prac", "--discovery-only", "--dry-run"])
        self.assertTrue(runner.call_args.args[-2])

    def test_incompatible_or_invalid_cli_options_fail_before_training(self):
        cases = [["--workflow", "sweep", "--status"],
                 ["--workflow", "followups", "--subset-fraction", ".2", ".25"],
                 ["--workflow", "followups", "--score-examples", "0"],
                 ["--workflow", "prac", "--discovery-only", "--status"],
                 ["--workflow", "prac", "--discovery-only", "--test"],
                 ["--workflow", "prac", "--stages", "scoring"]]
        for argv in cases:
            with self.subTest(argv=argv), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                parse_cli(argv)


if __name__ == "__main__":
    unittest.main()
