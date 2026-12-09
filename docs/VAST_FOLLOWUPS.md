# Run the follow-up experiments on Vast.ai

Upload `cs260d-followups.zip`. This bundle has seeds 0, 1 and 2, required reference checkpoints, the CIFAR-10 archive, and the completed comparison controls. No baseline retraining or dataset download should be necessary at the default settings. Use a current PyTorch CUDA image compatible with your rented GPU; keep its preinstalled torch and torchvision.

## Extract and check

If the ZIP appears beside the `workspace` folder in Jupyter, its path is usually `/cs260d-followups.zip`; if uploaded inside that folder it is `/workspace/cs260d-followups.zip`.

```bash
cd /workspace
zip=/workspace/cs260d-followups.zip
if [ ! -f "$zip" ]; then zip=/cs260d-followups.zip; fi
python -m zipfile -e "$zip" /workspace
cd /workspace/cs260d-followups
python -m pip install -r requirements-vast.txt
python -c "import torch, torchvision; print(torch.__version__); print(torch.cuda.get_device_name(0))"
python run_followups.py --dry-run
```

The default plan reports 87 entries; 27 are existing controls included in the bundle, so 60 final trainings are new. Defaults are ResNet-32, seeds 0/1/2, 25% fixed subsets, 90% sparsity, 8 rounds, and 200 final epochs. PrAC chooses its own changing subset size.

## Launch all experiments on one instance

```bash
cd /workspace/cs260d-followups
nohup python -u run_followups.py --device cuda > followups.log 2>&1 < /dev/null &
echo "PID $!"
tail -n 20 followups.log
```

## Alternatively, use one instance per seed

Upload the same ZIP to each instance. Change `seed` to 0, 1, or 2. Each seed has 29 entries, of which 9 are cached and 20 are new.

```bash
cd /workspace/cs260d-followups
seed=0
nohup python -u run_followups.py --seeds "$seed" --device cuda > "followups-seed${seed}.log" 2>&1 < /dev/null &
echo "PID $!"
```

To prioritize the IMP story, add `--stages prac forgetting`; that is 5 entries per seed, with only PrAC and learned-only IMP requiring new final training. Run `--stages scoring` separately later. Do not launch competing writers into the same output root; separate instances are simplest.

## Progress and resume

```bash
tail -n 25 followups.log
python run_followups.py --status
nvidia-smi
```

Use the same `--seeds`, `--stages`, fraction and sparsity overrides with `--status` as with the running command. The log prints each experiment, PrAC's round/epoch and subset size, sparse-training epochs, and `DONE X/Y` after each entry. Cached controls are counted after they are checked. The progress JSON also records the current job and any failure.

If interrupted, ensure the old process has stopped and rerun the identical command. PrAC resumes from its last epoch checkpoint, sparse training from its last five-epoch checkpoint, and completed results are skipped. Resume the extracted directory; do not re-extract the ZIP over a running or resumed experiment.

## Change the settings

```bash
python -u run_followups.py --subset-fraction 0.20 --sparsity 0.95 --seeds 0 --device cuda
python -u run_followups.py --stages scoring --score-examples 256 1024 4096 all --device cuda
```

`all` automatically follows the actual subset size. Existing 25%/90% controls will not match changed settings, so additional controls are trained. All detailed options are in `configs/followups_resnet32.json`; see `docs/PRAC_PROTOCOL.md` before changing discovery schedules. The PrAC per-round ceiling defaults to 25 full-data epochs, scales with the current subset, and can stop earlier through mask stability. It does not have a fixed total update cap.

## Download after completion

```bash
cd /workspace/cs260d-followups
tar -czf /workspace/cs260d-followups-results.tar.gz runs
```

Download that archive before destroying the instance. Results tables and progress are under `runs/followups/<configuration-id>/`; masks and PrAC per-round selection records under `runs/masks/`; final checkpoints/metrics under `runs/final/`; static selections under `runs/subsets/`. Keep the masks, checkpoints, and selected IDs for later analysis. Copying or downloading only the log does not preserve the experiment.

`BUNDLE_MANIFEST.json` lists exactly which historical results and reference checkpoints were included, with file checksums. Do not mix cached timing measurements from different GPUs when claiming speedups.
