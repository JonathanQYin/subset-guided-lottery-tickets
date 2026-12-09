"""PrAC adapted to this project's models, split, initialization, and exact IMP targets.

Selection, epoch scaling and Early Bird logic follow VITA-Group/PrAC-LTH.
See docs/PRAC_PROTOCOL.md for the deliberate differences from the original.
"""
import argparse
import math
from dataclasses import asdict

import torch

from baseline import ensure
from common import (Experiment, common_args, digest, evaluate, from_args, install_mask,
                    integer, lock, optimizer, read, save, set_lr, train_pass)
from models import eligible
from prune import exact_keep
from train_sparse import train_sparse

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
    common_args(p)
    p.add_argument("--sparsity", type=float, default=.9)
    p.add_argument("--rounds", type=integer, default=8)
    p.add_argument("--base-epochs", type=integer, default=25,
                   help="Full-data epoch limit per round, before adaptive scaling/early stop")
    p.add_argument("--forgetting-threshold", type=lambda v: integer(v, 0), default=0)
    p.add_argument("--eb-epsilon", type=float, default=.08)
    p.add_argument("--eb-patience", type=integer, default=5)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--no-dynamic-epochs", action="store_true")
    p.add_argument("--no-disagreement", action="store_true", help="Optional adaptive-forgetting-only ablation")
    p.add_argument("--final-epochs", type=integer, default=200)
    p.add_argument("--discovery-only", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    ctx = Experiment(from_args(args), args.root, args.data_dir, args.device)
    path = discover_prac(ctx, args.sparsity, args.rounds, args.base_epochs, args.forgetting_threshold,
                         args.eb_epsilon, args.eb_patience, not args.no_early_stop,
                         not args.no_dynamic_epochs, not args.no_disagreement)
    print(path, flush=True)
    if not args.discovery_only:
        print(train_sparse(ctx, path, args.final_epochs, args.test), flush=True)


if __name__ == "__main__":
    main()
