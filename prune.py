"""Discover a global, unstructured mask over convolutional and linear weights."""
import argparse
import math
import sys
from dataclasses import asdict

import torch
from torch.nn import functional as F

from baseline import ensure
from common import (Experiment, common_args, digest, evaluate, from_args, generator, install_mask,
                    integer, lock, optimizer, read, save, set_lr, train_pass)
from models import eligible

METHODS = ("magnitude", "imp", "snip", "grasp", "synflow")


def exact_keep(scores, masks, target):
    """Select the exact global survivor count; resolve cutoff ties in parameter order."""
    values = torch.cat([scores[k].detach()[masks[k]].flatten() for k in masks])
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite pruning scores")
    if target == len(values):
        return masks
    cutoff = values.kthvalue(len(values) - target + 1).values
    remaining = target - int((values > cutoff).sum())
    new = {}
    for key, mask in masks.items():
        score = scores[key].detach()
        keep = mask & (score > cutoff)
        if remaining:
            ties = torch.where((mask & (score == cutoff)).flatten())[0][:remaining]
            keep.flatten()[ties] = True
            remaining -= len(ties)
        new[key] = keep
    return new


def score_examples(ids, labels, count, seed):
    if count < 1:
        raise ValueError("Scoring budget must be positive")
    n = min(count, len(ids))
    groups = []
    # The training and selected partitions have equal class quotas.
    for c in range(10):
        pool = ids[labels[ids] == c]
        order = torch.randperm(len(pool), generator=generator(seed + c))
        groups.append(pool[order[:n // 10 + int(c < n % 10)]])
    result = torch.cat(groups)
    return result[torch.randperm(len(result), generator=generator(seed + 31))]


def data_scores(ctx, model, ids, method):
    # BatchNorm uses batch statistics for the data-based saliency objective.
    model.train()
    params = tuple(model.parameters())
    accumulated = [torch.zeros_like(p) for p in params]
    batch = min(ctx.recipe.batch_size, 64)
    temperature = 200.0 if method == "grasp" else 1.0

    def gradients(group, second=False):
        x, y = ctx.images.batch(group)
        loss = F.cross_entropy(model(x) / temperature, y, reduction="sum") / len(ids)
        return torch.autograd.grad(loss, params, create_graph=second)

    for group in ids.split(batch):
        for total, grad in zip(accumulated, gradients(group)):
            total.add_(grad.detach())
    if method == "grasp":
        hv = [torch.zeros_like(p) for p in params]
        for group in ids.split(batch):
            grads = gradients(group, True)
            dot = sum((g * total).sum() for g, total in zip(grads, accumulated))
            for total, v in zip(hv, torch.autograd.grad(dot, params)):
                total.add_(v.detach())
        accumulated = hv
    by_id = {id(p): g for p, g in zip(params, accumulated)}
    result = {}
    for name, layer in eligible(model).items():
        value = layer.weight.detach() * by_id[id(layer.weight)]
        # GraSP's published removal score is -w*Hg. Here higher always means KEEP.
        result[name] = value.abs() if method == "snip" else value
    return result


def discover(ctx, subset=None, method="magnitude", sparsity=.8, updates=None,
             rounds=8, score_count=256, synflow_iterations=100):
    if method not in METHODS or not 0 <= sparsity < 1 or min(rounds, score_count, synflow_iterations) < 1:
        raise ValueError("Invalid pruning configuration")
    if method == "synflow":
        subset = None
    ids = ctx.train
    if subset:
        if subset["recipe"] != asdict(ctx.recipe) or subset["split_id"] != ctx.split_id:
            raise ValueError("Subset and run recipe/split differ")
        ids = torch.tensor(subset["ids"])
        if (digest(subset["ids"]) != subset["ids_digest"] or not len(ids)
                or len(ids.unique()) != len(ids) or not torch.isin(ids, ctx.train).all()):
            raise ValueError("Invalid subset image IDs")
    tag = subset["id"] if subset else ("data-free" if method == "synflow" else "full")
    spec = {"method": method, "sparsity": sparsity, "subset": tag}
    count = 1
    use_baseline = False
    if method in ("magnitude", "imp"):
        batches_per_epoch = math.ceil(len(ctx.train) / ctx.recipe.batch_size)
        if updates is None:
            updates = (40 if subset else ctx.recipe.baseline_epochs) * batches_per_epoch
        count = rounds if method == "imp" else 1
        if updates < count:
            raise ValueError("Each magnitude-pruning round needs at least one optimizer update")
        spec.update(updates=updates, rounds=count)
        use_baseline = (method == "magnitude" and subset is None
                        and updates == ctx.recipe.baseline_epochs * batches_per_epoch)
    elif method == "synflow":
        count = synflow_iterations
        spec["iterations"] = count
    else:
        spec["score_examples"] = min(len(ids), score_count)
    identity = digest([ctx.key, ctx.split_id, spec])
    path = ctx.root / "masks" / identity / "mask.pt"
    with lock(path):
        if path.exists():
            return path
        ck = read(ensure(ctx, 0))
        if use_baseline:
            init_id = ck["init_id"]
            reference_path = ensure(ctx, ctx.recipe.baseline_epochs)
            ck = read(reference_path)
            if (ck["recipe"] != asdict(ctx.recipe) or ck["split_id"] != ctx.split_id
                    or ck["init_id"] != init_id or ck["epoch"] != ctx.recipe.baseline_epochs
                    or ck["updates"] != updates):
                raise ValueError("Dense checkpoint does not match the full-data magnitude configuration")
            print(f"Full-data magnitude uses {reference_path.name} "
                  f"({updates:,} reference updates, 0 new discovery updates).", file=sys.stderr, flush=True)
        begin = ctx.stamp()
        model = ctx.model()
        model.load_state_dict(ck["model"])
        layers = eligible(model)
        masks = {k: torch.ones_like(v.weight, dtype=torch.bool) for k, v in layers.items()}
        total = sum(m.numel() for m in masks.values())
        goal = max(1, round(total * (1 - sparsity)))
        history = []
        scoring_record = None
        if method == "synflow":
            model.double().eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.abs_()
        for step in range(1, count + 1):
            per_round = 0
            if use_baseline:
                scores = {k: layer.weight.detach().abs() for k, layer in layers.items()}
            elif method in ("magnitude", "imp"):
                model = ctx.model()
                model.load_state_dict(ck["model"])
                install_mask(model, masks)
                opt = optimizer(model)
                per_round = updates // count + int(step <= updates % count)
                done = epoch = 0
                while done < per_round:
                    set_lr(opt, done / per_round)
                    result = train_pass(model, opt, ctx, ids, ctx.recipe.seed + epoch + 1,
                                        max_updates=per_round - done)
                    done += result["updates"]
                    epoch += 1
                scores = {k: v.weight_orig.detach().abs() for k, v in eligible(model).items()}
            elif method == "synflow":
                model.zero_grad(set_to_none=True)
                x = torch.ones(1, 3, 32, 32, dtype=torch.float64, device=ctx.device)
                model(x).sum().backward()
                scores = {k: (v.weight.detach() * v.weight.grad).abs() for k, v in layers.items()}
            else:
                batch_ids = score_examples(ids, ctx.images.labels, score_count, ctx.recipe.seed)
                scoring_record = {"ids": batch_ids.tolist(), "ids_digest": digest(batch_ids.tolist()),
                                  "count": len(batch_ids), "microbatch_size": min(ctx.recipe.batch_size, 64),
                                  "passes": 2 if method == "grasp" else 1,
                                  "class_counts": ctx.images.labels[batch_ids].bincount(minlength=10).tolist()}
                scores = data_scores(ctx, model, batch_ids, method)
            target = round(total * (goal / total) ** (step / count)) if step < count else goal
            masks = exact_keep(scores, masks, target)
            if method == "synflow":
                with torch.no_grad():
                    for k, v in layers.items():
                        v.weight.mul_(masks[k])
            history.append({"round": step, "survivors": target, "updates": per_round})
        masks = {k: v.cpu() for k, v in masks.items()}
        per_layer = {k: {"eligible": v.numel(), "surviving": int(v.sum())} for k, v in masks.items()}
        surviving = sum(x["surviving"] for x in per_layer.values())
        if surviving != goal:
            raise RuntimeError("Global mask count mismatch")
        costs = {k: subset[k] if subset else 0 for k in
                 ("reference_seconds", "reference_updates", "scoring_seconds", "selection_seconds")}
        if use_baseline:
            costs.update(reference_seconds=ck["seconds"], reference_updates=ck["updates"])
            history[0]["checkpoint"] = reference_path.name
        costs.update(discovery_seconds=ctx.stamp() - begin, discovery_updates=sum(r["updates"] for r in history))
        meta = {"id": identity, "recipe": asdict(ctx.recipe), "split_id": ctx.split_id,
                "init_id": ck["init_id"], "spec": spec, "subset_spec": subset["spec"] if subset else None,
                "hardware": torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "cpu",
                "per_layer": per_layer, "rounds": history, "eligible": total, "surviving": surviving,
                "actual_sparsity": 1 - surviving / total, "cost": costs}
        if scoring_record is not None:
            meta["scoring"] = scoring_record
        save(path.with_name("summary.json"), meta)
        save(path, {**meta, "masks": masks})
    return path


# Adapted PrAC discovery; see docs/PRAC_PROTOCOL.md and the upstream license.
PRAC_VERSION = 1
UPSTREAM_COMMIT = "c65fd67b06da3e870ac4087d3820ad07a23e1405"


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def new_stats(n):
    return {name: torch.zeros(n, dtype=dtype) for name, dtype in (
        ("margin", torch.float32), ("observations", torch.int32), ("forgot", torch.int32),
        ("previous", torch.bool), ("learned", torch.bool))}


def round_epochs(base_epochs, subset_size, train_size):
    """Released PrAC code scales epochs AND trains those epochs on the subset."""
    return max(1, math.floor(base_epochs * subset_size / train_size))


def stable_masks(previous, current, remaining, distances, activated, epsilon, patience):
    """Consecutive mask distances, normalized by weights alive BEFORE this round.

    Like upstream, do not stop at the initially stable random mask: recording
    starts only after a distance has first exceeded epsilon.
    """
    if previous is None:
        return [], activated, False, None
    distance = sum(int((previous[k] != current[k]).sum()) for k in current) / remaining
    activated = activated or distance > epsilon
    distances = (distances + [distance])[-patience:] if activated else distances
    stop = len(distances) == patience and max(distances) < epsilon
    return distances, activated, stop, distance


@torch.no_grad()
def predictions(ctx, model):
    """Unaugmented predictions in ctx.train order; no validation/test images."""
    model.eval()
    return torch.cat([model(ctx.images.batch(ids)[0]).argmax(1).cpu()
                      for ids in ctx.train.split(ctx.recipe.batch_size)])


def critical_ids(train, used, stats, threshold, dense_predictions=None, sparse_predictions=None):
    # Upstream forget_times assigns a very large score to never-learned images.
    forgetting = used[(stats["forgot"][used] > threshold) | ~stats["learned"][used]]
    disagreement = torch.empty(0, dtype=torch.long)
    if dense_predictions is not None and sparse_predictions is not None:
        disagreement = train[dense_predictions != sparse_predictions]
    selected = torch.cat((forgetting, disagreement)).unique(sorted=True)
    return selected, forgetting, disagreement


def discover_prac(ctx, sparsity=.9, rounds=8, base_epochs=25, threshold=0,
                  eb_epsilon=.08, eb_patience=5, early_stop=True, dynamic_epochs=True,
                  use_disagreement=True):
    if not 0 <= sparsity < 1 or min(rounds, base_epochs, eb_patience) < 1:
        raise ValueError("Invalid PrAC sparsity, rounds, epochs or patience")
    if threshold < 0 or not 0 < eb_epsilon < 1:
        raise ValueError("Invalid forgetting threshold or Early Bird epsilon")
    spec = {"method": "prac", "subset": "adaptive", "sparsity": sparsity,
            "rounds": rounds, "base_epochs": base_epochs, "forgetting_threshold": threshold,
            "eb_epsilon": eb_epsilon, "eb_patience": eb_patience, "early_stop": early_stop,
            "dynamic_epochs": dynamic_epochs, "use_disagreement": use_disagreement,
            "implementation_version": PRAC_VERSION, "upstream_commit": UPSTREAM_COMMIT}
    identity = digest([ctx.key, ctx.split_id, spec])
    path = ctx.root / "masks" / identity / "mask.pt"
    folder = path.parent
    progress_path = folder / "progress.pt"
    with lock(path):
        if path.exists():
            print(f"PrAC cached mask: {identity}", flush=True)
            return path
        init = read(ensure(ctx, 0))
        if init["recipe"] != asdict(ctx.recipe) or init["split_id"] != ctx.split_id:
            raise ValueError("Initialization recipe/split mismatch")
        model = ctx.model()
        total = sum(v.weight.numel() for v in eligible(model).values())
        goal = max(1, round(total * (1 - sparsity)))
        if progress_path.exists():
            state = read(progress_path)
            if (state["id"] != identity or state["init_id"] != init["init_id"]
                    or state["split_id"] != ctx.split_id):
                raise ValueError("PrAC resume provenance mismatch")
            print(f"Resuming PrAC round {state['round']}/{rounds}, phase {state['phase']}", flush=True)
        else:
            state = {"id": identity, "init_id": init["init_id"], "split_id": ctx.split_id,
                     "round": 1, "phase": "between", "ids": ctx.train.clone(),
                     "masks": {k: torch.ones_like(v.weight, dtype=torch.bool, device="cpu")
                               for k, v in eligible(model).items()},
                     "rounds": [], "dense_predictions": None,
                     "training_seconds": 0., "selection_seconds": 0., "monitoring_seconds": 0.,
                     "updates": 0, "training_examples_seen": 0,
                     "disagreement_examples_evaluated": 0, "validation_examples_evaluated": 0,
                     "hardware_history": []}
        hardware = torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "cpu"
        if hardware not in state["hardware_history"]:
            state["hardware_history"].append(hardware)
        while state["round"] <= rounds:
            step, ids = state["round"], state["ids"]
            if not len(ids) or len(ids.unique()) != len(ids) or not torch.isin(ids, ctx.train).all():
                raise ValueError("PrAC produced an empty/invalid training subset; stopping without a fallback")
            masks = {k: v.to(ctx.device) for k, v in state["masks"].items()}
            remaining = sum(int(v.sum()) for v in masks.values())
            target = round(total * (goal / total) ** (step / rounds)) if step < rounds else goal
            epochs = round_epochs(base_epochs, len(ids), len(ctx.train)) if dynamic_epochs else base_epochs
            model = ctx.model()
            model.load_state_dict(init["model"])
            install_mask(model, masks)
            opt = optimizer(model)
            if state["phase"] == "between":
                state["training"] = {"epoch": 0, "stats": new_stats(len(ctx.images.labels)),
                                     "history": [], "best_accuracy": -1., "best_model": None,
                                     "distances": [], "activated": False, "last_mask": None,
                                     "stopped": False, "updates": 0}
                state["phase"] = "train"
            else:
                model.load_state_dict(state["training"]["model"])
                opt.load_state_dict(state["training"]["optimizer"])
            tr = state["training"]
            print(f"PrAC round {step}/{rounds}: {len(ids):,}/{len(ctx.train):,} images; "
                  f"epoch limit {epochs}; target survivors {target:,}", flush=True)
            while tr["epoch"] < epochs and not tr["stopped"]:
                epoch = tr["epoch"] + 1
                begin = ctx.stamp()
                set_lr(opt, (epoch - 1) / epochs)
                result = train_pass(model, opt, ctx, ids, ctx.recipe.seed + epoch, stats=tr["stats"])
                state["training_seconds"] += ctx.stamp() - begin
                state["updates"] += result["updates"]
                tr["updates"] += result["updates"]
                state["training_examples_seen"] += len(ids)
                begin = ctx.stamp()
                val = evaluate(model, ctx.images, ctx.val, ctx.recipe.batch_size)
                state["validation_examples_evaluated"] += len(ctx.val)
                # The released code uses best-validation trained checkpoints for PIE predictions.
                if val["accuracy"] > tr["best_accuracy"]:
                    tr["best_accuracy"], tr["best_model"] = val["accuracy"], cpu_state(model)
                scores = {k: v.weight_orig.detach().abs() for k, v in eligible(model).items()}
                candidate = {k: v.cpu().clone() for k, v in exact_keep(scores, masks, target).items()}
                distances, activated, stop, distance = stable_masks(
                    tr["last_mask"], candidate, remaining, tr["distances"], tr["activated"],
                    eb_epsilon, eb_patience)
                tr.update(epoch=epoch, distances=distances, activated=activated,
                          last_mask=candidate, stopped=bool(early_stop and stop))
                tr["history"].append({"epoch": epoch, "train": result, "val_accuracy": val["accuracy"],
                                      "mask_distance": distance, "early_stop": tr["stopped"]})
                state["monitoring_seconds"] += ctx.stamp() - begin
                tr.update(model=cpu_state(model), optimizer=opt.state_dict())
                save(progress_path, state)
                print(f"  PrAC round {step}/{rounds}, epoch {epoch}/{epochs}: "
                      f"val {100 * val['accuracy']:.2f}%, mask distance {distance}, "
                      f"early stop {tr['stopped']}", flush=True)

            begin = ctx.stamp()
            dense_prediction, sparse_prediction = state["dense_predictions"], None
            # First round has no trained sparse checkpoint yet, matching the official code.
            if use_disagreement:
                model.load_state_dict(tr["best_model"])
                current_prediction = predictions(ctx, model)
                state["disagreement_examples_evaluated"] += len(ctx.train)
                if step == 1:
                    state["dense_predictions"] = current_prediction
                else:
                    sparse_prediction = current_prediction
            next_ids, forgotten, disagree = critical_ids(
                ctx.train, ids, tr["stats"], threshold, dense_prediction, sparse_prediction)
            # Compute/save the final selected set for analysis too, even though it is not trained next.
            state["selection_seconds"] += ctx.stamp() - begin
            record = {"round": step, "survivors": target, "input_count": len(ids),
                      "input_fraction": len(ids) / len(ctx.train), "next_count": len(next_ids),
                      "next_fraction": len(next_ids) / len(ctx.train),
                      "input_ids_digest": digest(ids.tolist()), "next_ids_digest": digest(next_ids.tolist()),
                      "epochs_limit": epochs, "epochs_trained": tr["epoch"],
                      "updates": tr["updates"], "early_stopped": tr["stopped"],
                      "forgetting_count": len(forgotten), "disagreement_count": len(disagree),
                      "never_learned_count": int((~tr["stats"]["learned"][ids]).sum()),
                      "input_class_counts": ctx.images.labels[ids].bincount(minlength=10).tolist(),
                      "next_class_counts": ctx.images.labels[next_ids].bincount(minlength=10).tolist(),
                      "history": tr["history"]}
            round_path = folder / "rounds" / f"round-{step:02d}"
            save(round_path.with_suffix(".pt"), {**record, "train_ids": ctx.train, "input_ids": ids,
                 "next_ids": next_ids, "forgetting_ids": forgotten, "disagreement_ids": disagree,
                 "stats": tr["stats"], "masks": tr["last_mask"]})
            save(round_path.with_suffix(".json"), record)
            state["rounds"].append(record)
            state.update(round=step + 1, phase="between", ids=next_ids, masks=tr["last_mask"])
            del state["training"]
            save(progress_path, state)
            print(f"PrAC round {step}/{rounds} complete; next subset {len(next_ids):,}", flush=True)
        surviving = sum(int(v.sum()) for v in state["masks"].values())
        if surviving != goal:
            raise RuntimeError("PrAC final survivor count mismatch")
        cost = {"reference_seconds": 0., "reference_updates": 0, "scoring_seconds": 0.,
                "selection_seconds": state["selection_seconds"],
                "discovery_seconds": state["training_seconds"] + state["monitoring_seconds"],
                "discovery_updates": state["updates"]}
        meta = {"id": identity, "recipe": asdict(ctx.recipe), "split_id": ctx.split_id,
                "init_id": init["init_id"], "spec": spec, "subset_spec": {"method": "prac"},
                "hardware": hardware, "hardware_history": state["hardware_history"],
                "rounds": state["rounds"], "eligible": total, "surviving": surviving,
                "actual_sparsity": 1 - surviving / total, "cost": cost,
                "per_layer": {k: {"eligible": v.numel(), "surviving": int(v.sum())}
                              for k, v in state["masks"].items()},
                "accounting": {k: state[k] for k in ("training_seconds", "monitoring_seconds",
                               "training_examples_seen", "disagreement_examples_evaluated",
                               "validation_examples_evaluated")}}
        save(folder / "summary.json", meta)
        save(path, {**meta, "masks": state["masks"]})
        return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p, inherited=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--subset")
    group.add_argument("--full-data", action="store_true")
    p.add_argument("--method", choices=METHODS, default="magnitude")
    p.add_argument("--sparsity", type=float, default=.8)
    p.add_argument("--discovery-updates", type=integer)
    p.add_argument("--rounds", type=integer, default=8)
    p.add_argument("--score-examples", type=integer, default=256)
    p.add_argument("--synflow-iterations", type=integer, default=100)
    args = p.parse_args()
    if args.method != "synflow" and not (args.subset or args.full_data):
        p.error("Choose --subset or --full-data")
    subset = read(args.subset) if args.subset else None
    recipe = from_args(args, subset["recipe"] if subset else None)
    ctx = Experiment(recipe, args.root, args.data_dir, args.device)
    print(discover(ctx, subset, args.method, args.sparsity, args.discovery_updates,
                   args.rounds, args.score_examples, args.synflow_iterations))


if __name__ == "__main__":
    main()
