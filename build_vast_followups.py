"""Build a portable follow-up ZIP with only the required inputs and cached controls."""
import argparse
import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

from common import HOME, Recipe, digest, read
from run_followups import DEFAULTS, plan


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def build(source, output, config_path, include_data=True):
    cfg = DEFAULTS | json.loads(config_path.read_text(encoding="utf-8-sig"))
    jobs = plan(cfg)
    source = source.resolve()
    roots = source / "runs"
    files, cached, missing = {}, [], []

    def add(file, destination=None):
        file = Path(file)
        if not file.is_file():
            raise FileNotFoundError(f"Required bundle input is missing: {file}")
        relative = destination or file.relative_to(HOME).as_posix()
        if relative in files and files[relative] != file:
            if sha256(files[relative]) != sha256(file):
                raise ValueError(f"Conflicting bundle input: {relative}")
        files[relative] = file

    names = ("baseline.py", "common.py", "models.py", "select_subset.py", "prune.py",
             "train_sparse.py", "run_experiments.py", "report.py", "run_prac.py", "run_followups.py",
             "build_vast_followups.py", "test_pipeline.py", "test_followups.py", "README.md",
             "requirements-vast.txt", "docs/VAST_FOLLOWUPS.md", "docs/PRAC_PROTOCOL.md",
             "third_party/PrAC-LTH-LICENSE.txt")
    for name in names:
        add(HOME / name, name)
    add(config_path, "configs/followups_resnet32.json")
    split_path = roots / "splits" / f"cifar10-{cfg['split_seed']}.json"
    split_id = digest(read(split_path))
    add(split_path, f"runs/splits/{split_path.name}")
    init_ids = {}
    for seed in cfg["seeds"]:
        recipe = Recipe(cfg["arch"], seed, cfg["split_seed"], cfg["batch_size"], cfg["baseline_epochs"])
        key = digest(asdict(recipe))
        base = roots / "baselines" / f"{recipe.arch}-s{seed}-{key}"
        for epoch in sorted({0, cfg["reference_epoch"], cfg["baseline_epochs"]}):
            ck_path = base / f"epoch-{epoch:03d}.pt"
            ck = read(ck_path)
            if ck["recipe"] != asdict(recipe) or ck["split_id"] != split_id or ck["epoch"] != epoch:
                raise ValueError(f"Checkpoint provenance mismatch: {ck_path}")
            if seed in init_ids and ck["init_id"] != init_ids[seed]:
                raise ValueError("Initialization differs across reference epochs")
            init_ids[seed] = ck["init_id"]
            add(ck_path, f"runs/baselines/{base.name}/{ck_path.name}")
        metrics = base / "dense-validation.json"
        if metrics.exists():
            add(metrics, f"runs/baselines/{base.name}/{metrics.name}")

    for job in jobs:
        if job["pruner"] == "prac":
            missing.append(job)
            continue
        seed = job["seed"]
        recipe = Recipe(cfg["arch"], seed, cfg["split_seed"], cfg["batch_size"], cfg["baseline_epochs"])
        key = digest(asdict(recipe))
        # Prefer the explicitly imported 25%/90% sweep over older duplicate full controls.
        preferred = roots / f"{recipe.arch}-s{seed}-sub{round(100 * cfg['subset_fraction'])}-s{round(100 * cfg['sparsity'])}"
        candidates = [preferred, roots]
        subset = None
        subset_id = "full"
        if job["source"] != "full":
            spec = {"method": "random" if job["source"] == "random" else "forgetting",
                    "fraction": cfg["subset_fraction"]}
            if spec["method"] == "forgetting":
                spec.update(reference_epoch=cfg["reference_epoch"],
                            difficulty="easy" if job["source"] == "forgetting_easy" else "hard")
                if job["source"] == "forgetting_learned_only":
                    spec["exclude_never_learned"] = True
            subset_id = digest([key, split_id, spec])
            selected = next((r / "subsets" / subset_id / "subset.json" for r in candidates
                             if (r / "subsets" / subset_id / "subset.json").is_file()), None)
            if selected is None:
                missing.append(job)
                continue
            subset = read(selected)
            if subset["spec"] != spec or subset["recipe"] != asdict(recipe) or subset["split_id"] != split_id:
                raise ValueError("Subset provenance mismatch")
            add(selected, f"runs/subsets/{subset_id}/subset.json")
            if selected.with_name("scores.pt").exists():
                add(selected.with_name("scores.pt"), f"runs/subsets/{subset_id}/scores.pt")
        spec = {"method": job["pruner"], "sparsity": cfg["sparsity"], "subset": subset_id}
        if job["pruner"] == "imp":
            spec.update(updates=cfg["discovery_updates"] if subset else cfg["full_discovery_updates"],
                        rounds=cfg["rounds"])
        else:
            count = job["score_examples"]
            size = len(subset["ids"]) if subset else len(read(split_path)["train"])
            spec["score_examples"] = size if count == "all" else min(count, size)
        mask_id = digest([key, split_id, spec])
        final_id = digest([mask_id, cfg["final_epochs"]])
        existing = next((r for r in candidates if (r / "masks" / mask_id / "mask.pt").is_file()
                         and (r / "final" / final_id / "validation.json").is_file()), None)
        if existing is None:
            missing.append(job)
            continue
        mask_path = existing / "masks" / mask_id / "mask.pt"
        final_path = existing / "final" / final_id / "validation.json"
        mask, final = read(mask_path), read(final_path)
        if (mask["id"] != mask_id or mask["spec"] != spec or mask["init_id"] != init_ids[seed]
                or mask["recipe"] != asdict(recipe) or mask["split_id"] != split_id
                or final["run"] != final_id or final["mask"] != mask_id or final["pruning"] != spec
                or final["init_id"] != init_ids[seed] or final["recipe"] != asdict(recipe)
                or final["split_id"] != split_id or final["epochs"] != cfg["final_epochs"]
                or final["partition"] != "validation"):
            raise ValueError(f"Cached control provenance mismatch: {job}")
        add(mask_path, f"runs/masks/{mask_id}/mask.pt")
        if mask_path.with_name("summary.json").exists():
            add(mask_path.with_name("summary.json"), f"runs/masks/{mask_id}/summary.json")
        add(final_path, f"runs/final/{final_id}/validation.json")
        cached.append({"job": job, "mask": mask_id, "run": final_id,
                       "accuracy_pct": 100 * final["metrics"]["accuracy"],
                       "source": existing.relative_to(source).as_posix(),
                       "hardware": final["hardware"]})
    if include_data:
        archive = source / "data" / "cifar-10-python.tar.gz"
        # torchvision's canonical CIFAR-10 archive checksum.
        md5 = hashlib.md5()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                md5.update(block)
        if md5.hexdigest() != "c58f30108f718f92721af3b95e74349a":
            raise ValueError("CIFAR-10 archive checksum mismatch")
        add(archive, "data/cifar-10-python.tar.gz")
    manifest = {"bundle_version": 1, "config": cfg, "planned_entries": len(jobs),
                "cached_entries": len(cached), "new_entries": len(missing),
                "cached_controls": cached, "new_experiments": missing,
                "notes": ["Only completed validation metrics are included for cached sparse controls; "
                          "their large final-training checkpoints remain in the original local runs.",
                          "A later --test run needs those original final checkpoints to avoid retraining controls."],
                "files": [{"path": relative, "bytes": file.stat().st_size, "sha256": sha256(file)}
                          for relative, file in sorted(files.items())]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for relative, file in sorted(files.items()):
            compression = zipfile.ZIP_STORED if relative.endswith(".tar.gz") else zipfile.ZIP_DEFLATED
            archive.write(file, "cs260d-followups/" + relative, compress_type=compression)
        archive.writestr("cs260d-followups/BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(output) as archive:
        failure = archive.testzip()
        if failure:
            raise RuntimeError(f"ZIP integrity failure: {failure}")
    print(json.dumps({"zip": str(output.resolve()), "size_mib": round(output.stat().st_size / 2**20, 2),
                      "files": len(files) + 1, "planned": len(jobs), "cached": len(cached),
                      "new": len(missing)}, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HOME, help="Project containing runs/ and data/")
    p.add_argument("--output", type=Path, default=HOME / "cs260d-followups.zip")
    p.add_argument("--config", type=Path, default=HOME / "configs" / "followups_resnet32.json")
    p.add_argument("--no-data", action="store_true")
    args = p.parse_args()
    build(args.source, args.output, args.config, not args.no_data)


if __name__ == "__main__":
    main()
