"""Run sweeps, follow-up comparisons, or PrAC through --workflow; use JSON configs for settings."""
import argparse
import csv
import statistics
from collections import defaultdict
import itertools
import json
import math
import time
from pathlib import Path

from baseline import dense_metrics
from common import HOME, Experiment, Recipe, digest, fraction, integer, lock, read, save
from prune import METHODS as PRUNERS, discover, discover_prac
from report import coverage, summarize
from select_subset import METHODS as SELECTORS, SCORES, select
from train_sparse import train_sparse

DEFAULTS = {
    "architectures": ["resnet32"], "seeds": [0, 1, 2], "split_seed": 260,
    "batch_size": 128, "baseline_epochs": 200, "final_epochs": 200,
    "reference_epochs": [10], "selectors": ["random", "feature_cluster", "gradient_cluster"],
    "difficulties": ["hard"], "fractions": [0.2], "cluster_iterations": 15,
    "pruners": ["magnitude", "imp"], "sparsities": [0.8], "rounds": 8,
    "discovery_full_epochs": 40, "discovery_updates": None, "full_discovery_updates": None,
    "score_examples": 256, "synflow_iterations": 100, "include_full": True,
    "coverage": False, "coverage_epoch": 10,
    "exclude_never_learned": False,
}


def plan(cfg):
    recipes = [Recipe(a, s, cfg["split_seed"], cfg["batch_size"], cfg["baseline_epochs"])
               for a, s in itertools.product(cfg["architectures"], cfg["seeds"])]
    if len(set(recipes)) != len(recipes) or not recipes:
        raise ValueError("Specify unique architecture/seed pairs")
    jobs = []
    for pruner in cfg["pruners"]:
        if pruner not in PRUNERS:
            raise ValueError(f"Unknown pruner {pruner}")
        sources = []
        if pruner == "synflow":
            sources.append(("data-free", None, None, None))
        else:
            if cfg["include_full"]:
                sources.append(("full", None, None, None))
            for method in cfg["selectors"]:
                if method not in SELECTORS:
                    raise ValueError(f"Unknown selector {method}")
                epochs = [None] if method == "random" else cfg["reference_epochs"]
                difficulties = cfg["difficulties"] if method in SCORES else [None]
                for f, e, d in itertools.product(cfg["fractions"], epochs, difficulties):
                    if not 0 < f <= 1 or (e is not None and not 1 <= e <= cfg["baseline_epochs"]):
                        raise ValueError("Invalid subset fraction or reference epoch")
                    if d not in (None, "easy", "hard", "mixed"):
                        raise ValueError(f"Unknown difficulty {d}")
                    sources.append((method, f, e, d))
        for source, sparsity in itertools.product(sources, cfg["sparsities"]):
            if not 0 <= sparsity < 1:
                raise ValueError("Sparsity must be in [0, 1)")
            jobs.append((source, pruner, sparsity))
    if not jobs:
        raise ValueError("Sweep contains no configurations")
    return recipes, list(dict.fromkeys(jobs))


def run(cfg, root, data_dir, device="auto", test=False, dry_run=False):
    recipes, jobs = plan(cfg)
    n = len(recipes)
    unique_subsets = {src for src, _, _ in jobs if src[0] not in ("full", "data-free")}
    print(f"{n} dense baselines | {n * len(unique_subsets)} subsets | "
          f"{n * len(jobs)} masks and final runs", flush=True)
    if dry_run:
        return
    out = Path(root).resolve() / "sweeps" / digest([cfg, test])
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / "sweep"):
        start = time.perf_counter()
        results, dense, cover, events = [], {}, {}, []
        save(out / "config.json", {**cfg, "evaluate_test": test})
        for recipe in recipes:
            ctx = Experiment(recipe, root, data_dir, device)
            dense[ctx.key] = dense_metrics(ctx, test)
            subsets = {}
            for src, pruner, sparsity in jobs:
                method, fraction, epoch, difficulty = src
                subset = None
                if src in unique_subsets:
                    if src not in subsets:
                        path = select(ctx, method, fraction, epoch or 10, difficulty or "hard", cfg["cluster_iterations"],
                                      cfg["exclude_never_learned"] and method == "forgetting")
                        subsets[src] = read(path)
                    subset = subsets[src]
                    if cfg["coverage"] and subset["id"] not in cover:
                        cover[subset["id"]] = coverage(ctx, subset, cfg["coverage_epoch"])
                steps = cfg["full_discovery_updates"] if method == "full" else cfg["discovery_updates"]
                if subset and steps is None:
                    steps = round(cfg["discovery_full_epochs"] * math.ceil(len(ctx.train) / recipe.batch_size))
                before = time.perf_counter()
                mask = discover(ctx, subset, pruner, sparsity, steps, cfg["rounds"],
                                cfg["score_examples"], cfg["synflow_iterations"])
                final_id = digest([mask.parent.name, cfg["final_epochs"]])
                partition = "test" if test else "validation"
                cached = (ctx.root / "final" / final_id / f"{partition}.json").exists()
                result = train_sparse(ctx, mask, cfg["final_epochs"], test)
                results.append(read(result))
                events.append({"run": final_id, "final_cached": cached, "seconds_prune_and_final": time.perf_counter() - before})
                print(result, flush=True)
        summarize(out, results, dense, Path(root).resolve(), cover)
        save(out / "execution.json", {"wall_seconds": time.perf_counter() - start,
                                      "hardware": str(ctx.device), "runs": events})
    print(out, flush=True)
    return out



FOLLOWUP_DEFAULTS = {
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


def plan_followups(cfg):
    unknown = set(cfg) - FOLLOWUP_DEFAULTS.keys()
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


def run_followups(cfg, root, data_dir, device="auto", test=False, dry_run=False, status_only=False):
    jobs = plan_followups(cfg)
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



def parse_cli(argv=None):
    """Select a workflow without putting CLI routing fields into experiment identities."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--workflow", choices=("sweep", "followups", "prac"))
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args(argv)
    try:
        overrides = json.loads(known.config.read_text(encoding="utf-8-sig")) if known.config else {}
    except (OSError, ValueError) as error:
        pre.error(str(error))
    if not isinstance(overrides, dict):
        pre.error("The configuration must be a JSON object")
    workflow = known.workflow or ("followups" if {"arch", "stages"} & overrides.keys() else "sweep")
    is_sweep = workflow == "sweep"
    config_path = known.config
    if not is_sweep and config_path is None:
        config_path = HOME / "configs" / "followups_resnet32.json"
        try:
            overrides = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            pre.error(str(error))

    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--workflow", choices=("sweep", "followups", "prac"), default=workflow,
                   help="Default: sweep; follow-up JSON configs are detected automatically. Use --workflow NAME --help for its options.")
    p.add_argument("--config", type=Path, default=config_path)
    p.add_argument("--arch", choices=("resnet32", "vgg19"))
    p.add_argument("--seeds", "--seed", type=lambda s: integer(s, 0), nargs="+")
    p.add_argument("--split-seed", type=lambda s: integer(s, 0))
    p.add_argument("--batch-size", type=integer)
    p.add_argument("--baseline-epochs", "--epochs", type=integer)
    p.add_argument("--final-epochs", type=integer)
    p.add_argument("--rounds", type=integer)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--root", type=Path, default=HOME / "runs")
    p.add_argument("--data-dir", type=Path, default=HOME / "data")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--test", action="store_true", help="Evaluate only after the comparison is locked")
    if is_sweep:
        p.add_argument("--subset-fraction", dest="fractions", type=fraction, nargs="+", metavar="F")
        p.add_argument("--sparsity", dest="sparsities", type=float, nargs="+", metavar="S")
        p.add_argument("--score-examples", type=integer, help="SNIP/GraSP scoring sample count")
        p.add_argument("--exclude-never-learned", action="store_true", default=None,
                       help="Exclude never-learned candidates from forgetting selectors")
    else:
        p.add_argument("--subset-fraction", type=fraction)
        p.add_argument("--sparsity", type=float)
        p.add_argument("--reference-epoch", type=integer)
        p.add_argument("--score-examples", nargs="+",
                       type=lambda v: "all" if v == "all" else integer(v),
                       help="SNIP/GraSP scoring counts, or 'all'")
        if workflow == "followups":
            p.add_argument("--stages", choices=("prac", "forgetting", "scoring"), nargs="+")
        p.add_argument("--status", action="store_true", help="Read the matching progress manifest without training")
        p.add_argument("--prac-base-epochs", "--base-epochs", type=integer)
        p.add_argument("--prac-forgetting-threshold", "--forgetting-threshold", type=lambda v: integer(v, 0))
        p.add_argument("--prac-eb-epsilon", "--eb-epsilon", type=float)
        p.add_argument("--prac-eb-patience", "--eb-patience", type=integer)
        p.add_argument("--no-early-stop", dest="prac_early_stop", action="store_false", default=None)
        p.add_argument("--no-dynamic-epochs", dest="prac_dynamic_epochs", action="store_false", default=None)
        p.add_argument("--no-disagreement", dest="prac_use_disagreement", action="store_false", default=None)
        if workflow == "prac":
            p.add_argument("--discovery-only", action="store_true", help="Save only PrAC masks; skip baseline reporting and final training")
    args = p.parse_args(argv)
    defaults = DEFAULTS if is_sweep else FOLLOWUP_DEFAULTS
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        p.error(f"Unrecognized {workflow} settings: {sorted(unknown)}")
    cfg = defaults | overrides
    for key in defaults:
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if args.arch is not None:
        if is_sweep:
            cfg["architectures"] = [args.arch]
        else:
            cfg["arch"] = args.arch
    if workflow == "prac":
        cfg["stages"] = ["prac"]
        if args.discovery_only and args.status:
            p.error("--status reports full workflow progress; omit --discovery-only")
        if args.discovery_only and args.test:
            p.error("--test requires final training; omit --discovery-only")
    try:
        (plan if is_sweep else plan_followups)(cfg)
    except ValueError as error:
        p.error(str(error))
    return args, cfg


def main(argv=None):
    args, cfg = parse_cli(argv)
    if args.workflow == "sweep":
        return run(cfg, args.root, args.data_dir, args.device, args.test, args.dry_run)
    if args.workflow == "prac" and args.discovery_only and not args.dry_run:
        paths = []
        for seed in cfg["seeds"]:
            ctx = Experiment(Recipe(cfg["arch"], seed, cfg["split_seed"], cfg["batch_size"], cfg["baseline_epochs"]),
                             args.root, args.data_dir, args.device)
            path = discover_prac(ctx, cfg["sparsity"], cfg["rounds"], cfg["prac_base_epochs"],
                                 cfg["prac_forgetting_threshold"], cfg["prac_eb_epsilon"],
                                 cfg["prac_eb_patience"], cfg["prac_early_stop"],
                                 cfg["prac_dynamic_epochs"], cfg["prac_use_disagreement"])
            paths.append(path)
            print(path, flush=True)
        return paths
    return run_followups(cfg, args.root, args.data_dir, args.device, args.test, args.dry_run, args.status)


if __name__ == "__main__":
    main()
