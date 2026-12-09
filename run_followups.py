"""Run the PrAC, learned-only forgetting, and SNIP/GraSP sample-size experiments."""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from baseline import dense_metrics
from common import HOME, Experiment, Recipe, digest, fraction, integer, lock, read, save
from prune import discover
from run_prac import discover_prac
from select_subset import select
from train_sparse import train_sparse

DEFAULTS = {
    "arch": "resnet32", "seeds": [0, 1, 2], "split_seed": 260,
    "batch_size": 128, "baseline_epochs": 200, "final_epochs": 200,
    "reference_epoch": 10, "subset_fraction": .25, "sparsity": .9,
    "rounds": 8, "discovery_updates": 14080, "full_discovery_updates": 70400,
    "stages": ["prac", "forgetting", "scoring"], "include_controls": True,
    "score_examples": [256, 1024, 4096, "all"],
    "prac_base_epochs": 25, "prac_forgetting_threshold": 0,
    "prac_eb_epsilon": .08, "prac_eb_patience": 5,
    "prac_early_stop": True, "prac_dynamic_epochs": True, "prac_use_disagreement": True,
}


def plan(cfg):
    unknown = set(cfg) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    Recipe(cfg["arch"], 0, cfg["split_seed"], cfg["batch_size"], cfg["baseline_epochs"])
    if (not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"])
            or any(type(s) is not int or s < 0 for s in cfg["seeds"])):
        raise ValueError("Supply unique nonnegative integer seeds")
    if not 0 < cfg["subset_fraction"] <= 1 or not 0 <= cfg["sparsity"] < 1:
        raise ValueError("Invalid subset fraction or sparsity")
    if not 1 <= cfg["reference_epoch"] <= cfg["baseline_epochs"]:
        raise ValueError("Reference epoch must be within the baseline schedule")
    if not cfg["stages"] or set(cfg["stages"]) - {"prac", "forgetting", "scoring"}:
        raise ValueError("Unknown/empty stages")
    for key in ("rounds", "final_epochs", "discovery_updates", "full_discovery_updates",
                "prac_base_epochs", "prac_eb_patience"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if min(cfg["discovery_updates"], cfg["full_discovery_updates"]) < cfg["rounds"]:
        raise ValueError("IMP needs at least one update per round")
    if cfg["prac_forgetting_threshold"] < 0 or not 0 < cfg["prac_eb_epsilon"] < 1:
        raise ValueError("Invalid PrAC threshold or epsilon")
    if not cfg["score_examples"] or any(v != "all" and (type(v) is not int or v < 1)
                                        for v in cfg["score_examples"]):
        raise ValueError("score_examples must contain positive integers or 'all'")
    jobs = []
    for seed in cfg["seeds"]:
        if "prac" in cfg["stages"]:
            jobs.append({"seed": seed, "stage": "prac", "source": "adaptive", "pruner": "prac"})
        if "forgetting" in cfg["stages"]:
            sources = ["full", "random", "forgetting_hard"] if cfg["include_controls"] else []
            for source in sources + ["forgetting_learned_only"]:
                jobs.append({"seed": seed, "stage": "forgetting", "source": source, "pruner": "imp"})
        if "scoring" in cfg["stages"]:
            for count in dict.fromkeys(cfg["score_examples"]):
                for source in ("random", "forgetting_hard", "forgetting_easy"):
                    for pruner in ("snip", "grasp"):
                        jobs.append({"seed": seed, "stage": "scoring", "source": source,
                                     "pruner": pruner, "score_examples": count})
    return jobs


def source_subset(ctx, job, cfg):
    source = job["source"]
    if source == "full":
        return None
    method = "random" if source == "random" else "forgetting"
    difficulty = "easy" if source == "forgetting_easy" else "hard"
    return read(select(ctx, method, cfg["subset_fraction"], cfg["reference_epoch"], difficulty,
                       exclude_never_learned=source == "forgetting_learned_only"))


def write_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def export_results(out, results):
    save(out / "results.json", results)
    rows, groups = [], defaultdict(list)
    for entry in results:
        r, job = entry["result"], entry["job"]
        cost = r["cost"]
        row = {"seed": job["seed"], "stage": job["stage"], "selector": job["source"],
               "pruner": job["pruner"], "score_examples_requested": job.get("score_examples"),
               "score_examples_effective": r["pruning"].get("score_examples"),
               "subset_fraction": (r["subset_spec"] or {}).get("fraction"),
               "sparsity": r["actual_sparsity"], "partition": r["partition"],
               "final_epochs": r["epochs"], "accuracy_pct": 100 * r["metrics"]["accuracy"],
               "discovery_updates": cost["discovery_updates"],
               "reference_updates": cost["reference_updates"],
               "discovery_seconds_including_selection": sum(cost[k] for k in
                   ("reference_seconds", "scoring_seconds", "selection_seconds", "discovery_seconds")),
               "final_seconds": cost["final_seconds"], "total_seconds": cost["total_seconds"],
               "discovery_hardware": r["hardware"], "reused_final": entry["reused_final"],
               "run": r["run"], "mask": r["mask"]}
        for name, metrics in r["metrics"]["per_class"].items():
            row[name + "_accuracy_pct"] = 100 * metrics["accuracy"] if metrics["accuracy"] is not None else None
        rows.append(row)
        key = (job["stage"], job["source"], job["pruner"], job.get("score_examples"))
        groups[key].append(row)
    write_table(out / "results.csv", rows)
    aggregates = []
    for (stage, source, pruner, count), group in groups.items():
        values = [r["accuracy_pct"] for r in group]
        aggregates.append({"stage": stage, "selector": source, "pruner": pruner,
                           "score_examples_requested": count, "seeds": len(group),
                           "accuracy_mean_pct": statistics.mean(values),
                           "accuracy_sd_pp": statistics.stdev(values) if len(values) > 1 else None})
    write_table(out / "summary.csv", aggregates)


def run(cfg, root, data_dir, device="auto", test=False, dry_run=False, status_only=False):
    jobs = plan(cfg)
    # Stage/seed overrides intentionally have separate progress manifests; masks/finals still share caches.
    out = Path(root).resolve() / "followups" / digest(["followups-v1", cfg, test])
    print(f"{len(jobs)} experiment entries | seeds {cfg['seeds']} | stages {cfg['stages']}", flush=True)
    print(f"Progress and tables: {out}", flush=True)
    if dry_run:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {json.dumps(job)}")
        return out
    if status_only:
        status = read(out / "progress.json") if (out / "progress.json").exists() else {"status": "not started"}
        print(json.dumps(status, indent=2))
        return out
    with lock(out / "runner"):
        save(out / "config.json", {**cfg, "evaluate_test": test})
        save(out / "plan.json", jobs)
        results = []
        state = {"status": "running", "completed": 0, "total": len(jobs), "current": None}
        save(out / "progress.json", state)
        contexts = {}
        try:
            for i, job in enumerate(jobs, 1):
                state["current"] = job
                save(out / "progress.json", state)
                print(f"\n[{i}/{len(jobs)}] {json.dumps(job)}", flush=True)
                seed = job["seed"]
                if seed not in contexts:
                    # Release the previous dataset from GPU; execute seeds sequentially.
                    contexts.clear()
                    ctx = Experiment(Recipe(cfg["arch"], seed, cfg["split_seed"], cfg["batch_size"],
                                            cfg["baseline_epochs"]), root, data_dir, device)
                    contexts[seed] = ctx
                    save(out / f"dense-seed{seed}.json", dense_metrics(ctx, test))
                ctx = contexts[seed]
                begin = time.perf_counter()
                if job["pruner"] == "prac":
                    mask = discover_prac(ctx, cfg["sparsity"], cfg["rounds"], cfg["prac_base_epochs"],
                                         cfg["prac_forgetting_threshold"], cfg["prac_eb_epsilon"],
                                         cfg["prac_eb_patience"], cfg["prac_early_stop"],
                                         cfg["prac_dynamic_epochs"], cfg["prac_use_disagreement"])
                else:
                    subset = source_subset(ctx, job, cfg)
                    count = job.get("score_examples", 256)
                    if count == "all":
                        count = len(subset["ids"]) if subset else len(ctx.train)
                    updates = cfg["full_discovery_updates"] if subset is None else cfg["discovery_updates"]
                    print(f"Discovering {job['pruner']} mask; scoring count {count}", flush=True)
                    mask = discover(ctx, subset, job["pruner"], cfg["sparsity"], updates, cfg["rounds"], count)
                final_id = digest([mask.parent.name, cfg["final_epochs"]])
                partition = "test" if test else "validation"
                reused = (ctx.root / "final" / final_id / f"{partition}.json").exists()
                result_path = train_sparse(ctx, mask, cfg["final_epochs"], test)
                result = read(result_path)
                results.append({"job": job, "result": result, "reused_final": reused,
                                "invocation_seconds": time.perf_counter() - begin})
                export_results(out, results)
                state["completed"] = i
                state["last_result"] = str(result_path.relative_to(Path(root).resolve()))
                save(out / "progress.json", state)
                print(f"DONE {i}/{len(jobs)}: accuracy {100 * result['metrics']['accuracy']:.2f}% "
                      f"({'cached' if reused else 'new'})", flush=True)
            state.update(status="complete", current=None)
            save(out / "progress.json", state)
        except Exception as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            save(out / "progress.json", state)
            raise
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HOME / "configs" / "followups_resnet32.json")
    p.add_argument("--seeds", type=lambda s: integer(s, 0), nargs="+")
    p.add_argument("--stages", choices=("prac", "forgetting", "scoring"), nargs="+")
    p.add_argument("--subset-fraction", type=fraction)
    p.add_argument("--sparsity", type=float)
    p.add_argument("--score-examples", nargs="+", help="Counts, or 'all', overriding the configured list")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--root", type=Path, default=HOME / "runs")
    p.add_argument("--data-dir", type=Path, default=HOME / "data")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--test", action="store_true", help="Evaluate only after the comparison is locked")
    args = p.parse_args()
    cfg = DEFAULTS | json.loads(args.config.read_text(encoding="utf-8-sig"))
    for key in ("seeds", "stages", "subset_fraction", "sparsity"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.score_examples is not None:
        cfg["score_examples"] = ["all" if v == "all" else integer(v) for v in args.score_examples]
    run(cfg, args.root, args.data_dir, args.device, args.test, args.dry_run, args.status)


if __name__ == "__main__":
    main()
