# PrAC comparison protocol

This is an adaptation of Zhang et al., *Efficient Lottery Ticket Finding: Less Data is More* (ICML 2021), not an exact reproduction of the paper's published accuracy.

- Paper: https://proceedings.mlr.press/v139/zhang21c/zhang21c.pdf
- Official implementation: https://github.com/VITA-Group/PrAC-LTH
- Implementation inspected: commit `c65fd67b06da3e870ac4087d3820ad07a23e1405`.
- License/attribution: `third_party/PrAC-LTH-LICENSE.txt`.

## What is held constant

ResNet-32, CIFAR-10, stratified 45,000/5,000 training/validation split (split seed 260), model seeds 0/1/2, batch size 128, augmentation and normalization from `common.py`, SGD with momentum 0.9 and weight decay 0.0005, cosine learning rate starting at 0.1, and global pruning of convolutional and linear weights. BatchNorm and biases remain trainable.

Every method resets to the same saved epoch-0 weights. The final mask is frozen and trained for 200 epochs on all 45,000 training examples using `train_sparse.py`. Validation accuracy at the final epoch is the default outcome. Test evaluation is optional only after the comparison is locked.

Eight pruning rounds reach exactly the requested integer survivor count. At 90% sparsity, each round removes approximately 25.01% of the remaining weights. This replaces the paper's 20%-per-round schedule to match our existing experiments.

## PrAC discovery

1. Start with the entire training partition and an all-one mask. This first phase trains its own dense discovery model. Our existing 200-epoch dense checkpoint is not substituted for that phase: its schedule and early-stopping state differ.
2. Reset model weights and BatchNorm state to epoch 0 at the start of each round; retain the cumulative mask and start fresh SGD.
3. Train on the current subset. Record per-image correct-to-incorrect transitions during augmented training presentations. Reset these statistics each round, as in the released implementation. Never-learned images are retained as difficult examples in PrAC; the separate learned-only experiment does not change PrAC's rule.
4. After each epoch, form the prospective next magnitude mask. Compare it to the preceding epoch's mask, normalizing the Hamming distance by the number of weights alive before this pruning round. Following the released code, activate the stopping queue only after a distance exceeds epsilon. Stop when all five consecutive recorded distances are below 0.08. No test metrics enter this decision.
5. Apply the final epoch's prospective mask. For the next subset, keep current-pool examples with forgetting count strictly greater than the configured threshold (default zero), plus never-learned examples.
6. From round 2 onward, union these with all training examples whose predicted classes differ between the best-validation dense checkpoint from round 1 and the best-validation trained sparse checkpoint from the current round. Predictions are evaluated without augmentation. As in the released code, the comparison uses the trained sparse model before the next pruning operation; round 1 has no sparse comparison. Previously dropped images can return through this union.
7. Repeat, without enforcing a fixed subset fraction or per-class quota. Save each input set, output set, forgetting counts, learned flags, disagreement IDs, mask, class counts, and training history.

### Discovery training length

The default `prac_base_epochs=25` is a **per-round full-data ceiling**, chosen to match the existing full-data IMP configuration: 70,400 optimizer updates / 8 rounds / 352 batches per epoch = 25 epochs. There is no imposed 14,080-update total cap on PrAC.

The released implementation sets each round's epoch limit to `floor(base_epochs * current_subset_size / 45000)` and trains those epochs on the subset. We follow that implementation, with a minimum of one epoch. This reduces both epochs and batches per epoch; it is not merely holding epochs constant while reducing batches. For a hypothetical 25% current subset the ceiling is 6 epochs. Mask stability may stop training earlier. The cosine schedule is compressed to that round's ceiling.

The paper's equation for iteration scaling can be read differently from this code. We explicitly follow the released epoch-scaling behavior and identify it here rather than claiming an exact implementation of every textual detail. `--no-dynamic-epochs` and `--no-early-stop` are available for later ablations, but are not enabled in the configured experiment.

The original experiments use other architectures, a 182-epoch base schedule, a step learning-rate schedule, convolution-only pruning, and often early weight rewinding. We use our architecture, 25-epoch discovery ceiling, cosine schedule, convolution-plus-linear mask, and epoch-0 reset for consistency with the existing project. All choices are stored in the run provenance or shared recipe. Changing PrAC settings produces a new mask ID.

The optional `--no-disagreement` flag provides an adaptive-forgetting-only ablation. It is not included in the default experiment plan. If selection ever yields an empty subset before another round, execution stops with an explicit error rather than silently replacing it with another selection rule. A one-epoch minimum also prevents zero-epoch rounds.

## Learned-only forgetting experiment

`select_subset.py --method forgetting --difficulty hard --exclude-never-learned` excludes examples never correctly predicted during the first 10 reference epochs. This does not claim they can never be learned, or that they are mislabeled. Rank remaining examples by their unchanged raw forgetting count. Fill 1,125 images per class (25% of each 4,500-image training class), preserving the seeded tie order of the original pool. Fail explicitly if a class has too few eligible images. Compare original high-forgetting, learned-only high-forgetting, random, and full-data IMP at the existing discovery settings.

The original subset/cache identities remain unchanged when the flag is absent. Learned-only selection receives a distinct identity and saves eligibility, raw counts, and learned flags alongside the selected IDs.

## Effective scoring sample experiment

For SNIP and GraSP, compare 256, 1,024, 4,096 and all selected images, using random, hard-forgetting and easy-forgetting pools. At 25%, `all` means 11,250. Counts are capped by actual pool size. Samples are deterministic and class balanced; larger counts contain the smaller scoring samples. BatchNorm's scoring microbatch stays at at most 64 across sizes. SNIP accumulates a gradient over the scoring set; GraSP uses a gradient pass and a Hessian-vector pass. Increasing the sample count therefore changes data coverage, not the scoring microbatch size.

New masks record actual scoring image IDs, counts, class counts, microbatch size and passes. Imported historical masks may lack these extra diagnostics; their unchanged scoring algorithm and original configuration remain recorded.

## Costs, restart behavior, and reporting

- The default plan has 87 entries: 3 PrAC, 12 IMP comparison entries, and 72 SNIP/GraSP entries. Our completed study reused 27 controls at the default settings and added 60 new final trainings (3 PrAC, 3 learned-only IMP, 54 larger-sample SNIP/GraSP).
- Reference training is counted as a standalone cost even when its checkpoint is reused. For learned-only selection it is the same 10-epoch reference as original forgetting. PrAC counts its own initial dense round as discovery.
- PrAC records training time, monitoring/validation time, subset-evaluation time, optimizer updates, training-example exposures, and validation/disagreement evaluation counts. Final training is reported separately. Checkpoint serialization, startup and download time are not included in algorithmic stage timers; the runner also records invocation wall time.
- PrAC checkpoints every epoch and after each round; final training uses the existing five-epoch checkpoints. Restart the identical command to resume. Completed masks and final results are reused. Changing configuration creates different identities.
- Cached measurements retain their historical hardware and timings. Do not interpret time differences across GPUs as algorithmic speedups; use update/exposure counts or rerun timing comparisons on one GPU. Overall accuracy, per-class accuracy, mean and sample standard deviation are exported to JSON/CSV after every completed entry.
- Selection uses training IDs only. Validation is used for PrAC's best-checkpoint choice, as in the released implementation; our existing final outcomes are validation measurements. For the final report, evaluate the locked comparison on held-out test data as well.

## Commands

```bash
# All follow-ups, or restrict stages/seeds.
python -u run_experiments.py --workflow followups --device cuda
python -u run_experiments.py --workflow followups --stages prac forgetting --seeds 0 --device cuda
python -u run_experiments.py --workflow followups --stages scoring --seeds 0 1 2 --device cuda

# Inspect the plan or progress without loading data or starting training.
python run_experiments.py --workflow followups --dry-run
python run_experiments.py --workflow followups --status

# Adapted PrAC alone, including full-data final training.
python -u run_experiments.py --workflow prac --arch resnet32 --seeds 0 --sparsity 0.9 --rounds 8 --base-epochs 25 --device cuda

# Only discover the PrAC mask, without dense-baseline reporting or final training.
python -u run_experiments.py --workflow prac --seeds 0 --discovery-only --device cuda
```

PrAC discovery is implemented in `prune.py`, and all experiment orchestration is in `run_experiments.py`. The follow-up configuration and run/mask identities are unchanged by this file consolidation. `--workflow prac` selects only the `prac` stage of the follow-up configuration. Use the same seeds and settings when checking progress or restarting. With `--discovery-only`, progress is stored with each mask; rerun the same command to resume discovery.
