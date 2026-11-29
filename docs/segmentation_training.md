# Segmentation training details

Segmentation is configured in `configs/segmentation.yaml`: dataset, encoder, decoder, input modalities (RGB or RGB-D), hyperparameters and W&B logging. Options and best practices: [segmentation_models.md](segmentation_models.md).

## Training details

Start a run as shown in the main [README](../README.md#-how-to-run-the-training). At start the script checks `data/processed/<dataset>/index.jsonl` and the files it lists. If something is missing, it runs `data/scripts/collect_data.py` for that dataset (download, verify, extract, prepare; resumable, needs ~40 GB free space). Only `sunrgbd` is supported.

Early stopping: `training.early_stopping_patience: 10` (in `configs/segmentation.yaml`) stops after 10 validations without a val mIoU gain; 0 turns it off. The best checkpoint is kept either way.

Checkpoints go to `checkpoints/<experiment.name>/` (`best.pt` by validation mIoU, `last.pt`, `config.yaml`). Validation uses the `val` split of `index.jsonl` (SUN RGB-D: 528 images, a fixed seeded 10 % of the official train set, set by `[split] val_ratio` in `data/config.toml`); training uses the remaining 4757 `train` images. The test split is only used by the test script.

After successful training, the run logs a W&B artifact of type `model`, named `segmentation-<run_id>`, containing `best.pt`, `last.pt` and `config.yaml`. Find it in the run's **Artifacts** tab; its metadata includes the model specification, best validation mIoU and best epoch. Both checkpoints include the weights, model specification, class names and configuration needed to rebuild the network. With `logging.mode: online` the artifact is uploaded; `offline` stages it for later `wandb sync`, and `disabled` keeps only the local checkpoints. Existing checkpoints are not uploaded retroactively.

## W&B dashboard sections

The W&B dashboard of a training run has fixed sections (`src/latent_crew/utils/wandb_sections.py`):

| Section | Content |
|---|---|
| `loss/` | mean training loss per epoch and validation loss, and both together on one chart (`loss/train_vs_val`) |
| `metrics/` | validation mIoU, pixel accuracy, mean class accuracy, per-class IoU bar chart, learning rate at the end of each epoch |
| `samples/` | the same `logging.num_sample_images` validation images every epoch: RGB, depth, ground truth, prediction, ground-truth overlay, prediction overlay |
| `optim/` | per-iteration training loss and learning rate per parameter group |

## Experiments

`configs/experiments/*.yaml` change one thing each against the baseline `configs/segmentation.yaml` (they inherit it with `base:` and only list the change); each gets its own `experiment.name`, so checkpoints and W&B runs stay separate. Train one like the baseline, e.g. `scripts/train_segmentation.sh configs/experiments/dice_ce.yaml`.

| Config | Change |
|---|---|
| `configs/segmentation.yaml` | baseline: CE loss, AMP (bf16) on, scale 0.5–2.0, colour jitter 0.2 |
| `configs/experiments/class_weighting.yaml` | median-frequency class weights in the CE loss |
| `configs/experiments/dice_ce.yaml` | `training.loss: dice_ce` (cross-entropy + soft Dice) |
| `configs/experiments/strong_aug.yaml` | scale 0.5–2.5, colour jitter 0.4 |
| `configs/experiments/weight_decay.yaml` | `training.weight_decay: 5e-4` |
| `configs/experiments/l1.yaml` | L1 penalty on the weights, `training.l1_lambda: 1e-5` |
| `configs/experiments/elastic_net.yaml` | L1 + weight decay together (elastic net) |
| `configs/experiments/dropout.yaml` | dropout 0.1 in the segmentation head |
| `configs/experiments/label_smoothing.yaml` | `training.label_smoothing: 0.1` |
| `configs/experiments/encoder_lr.yaml` | encoder learning rate 0.01 × the decoder learning rate |
| `configs/experiments/early_stopping.yaml` | early-stopping patience 20 instead of 10 |
| `configs/experiments/resnet34.yaml` | smaller ResNet-34 encoder |
| `configs/experiments/combined.yaml` | strong augmentation + label smoothing + weight decay |
| `configs/experiments/copy_paste.yaml` | rare-class copy-paste, `copy_paste_prob: 0.5` |
| `configs/experiments/rare_sampling.yaml` | rare-class crop (`rare_crop_prob: 0.5`) + repeat-factor sampling (`repeat_factor_threshold: 0.1`) |
| `configs/experiments/rare_class_aug.yaml` | both of the above |

## Rare-class augmentation

Implemented in `src/latent_crew/data/rare_classes.py`; all switches are under `augmentation:`, off in the baseline. Weak classes such as bag, paper or box are small objects, so instead of flipping the few images that show them again, they are shown in new contexts. The rare classes are the `rare_classes` (12) classes with the smallest pixel share in the train split, measured once and cached as `class_pixels_train.npz` in the dataset root.

- `copy_paste_prob`: chance per training sample to paste 1..`copy_paste_max_objects` rare objects (one connected component each, cut from another training image) with their RGB, depth and label. The object is moved to the scene depth at the paste position: its depth values and its size are scaled together (pinhole camera), and it occludes what was there.
- `rare_crop_prob`: chance to place the random crop around a rare-class pixel (also hits pasted objects), so the crop does not cut small objects away.
- `repeat_factor_threshold`: repeat-factor sampling (LVIS); images containing a class that appears in fewer than this share of the images are drawn up to sqrt(threshold / frequency) times more often. An epoch still has as many draws as there are images, so the LR schedule stays comparable.

All keys are flat numbers, so they can be swept like the other augmentation keys.

## Hyperparameter sweep

Hyperparameter optimisation runs as one [W&B sweep](https://docs.wandb.ai/guides/sweeps), so all trials sit together under the sweep (table, parallel coordinates, parameter importance) instead of piling up as separate runs. `configs/sweeps/segmentation.yaml` defines it: Bayesian search maximising val mIoU (`metrics/mIoU`, best epoch of a trial), Hyperband early termination at epochs 10 and 30, and the searched ranges (`training.lr`, `encoder_lr_mult`, `weight_decay`, `batch_size`, `loss`, `class_weighting`, `label_smoothing`, `augmentation.color_jitter`, `scale_range`). Sweep parameters are nested like the config sections; every trial trains `configs/sweeps/trial.yaml` (baseline with 40 epochs, patience 10, no model artifact upload) with the sampled values merged in, and writes its checkpoints to `checkpoints/sweeps/<sweep_id>/<run_id>/`.

```bash
# Create the sweep, run 25 trials, then retrain the best trial for the full 100 epochs (prints the sweep path)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/sweep_segmentation.sh configs/sweeps/segmentation.yaml 25
# Continue the same sweep later: pass the sweep path instead of the YAML
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/sweep_segmentation.sh <entity>/latent-crew/<sweep_id> 10
```

Run it in `tmux` (or add `-d` to the compose command) so it survives a closed SSH session. 20–30 trials are a sensible budget for these nine parameters; Hyperband stops the clearly weak ones early. Because trials are shorter than the baseline and may be stopped early, the script chains the final run: after the last trial it writes the best trial's values to `configs/experiments/sweep_best.yaml` (on top of the 100-epoch baseline) and trains it like any other experiment, with its own W&B run and model artifact. `--no-final` (first argument) skips this, e.g. for an extra agent running in parallel on the same sweep, so only one agent starts the final training. Both steps also work by hand:

```bash
docker compose -f docker/docker-compose.yml run --rm latent-crew \
  python -m latent_crew.training.sweep best <entity>/latent-crew/<sweep_id>
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/train_segmentation.sh configs/experiments/sweep_best.yaml
```

Docker keeps W&B artifact staging and its cache under the mounted `outputs/` directory, so they survive container removal. Sync offline Docker runs from the same Compose environment so their stored file paths resolve.

## Visualise and unit tests

Show one sample as the model sees it (RGB, depth, label mask, overlay; `--augment` applies the training augmentation):

```bash
scripts/visualize_segmentation.sh configs/segmentation.yaml --index 0
```

Test a checkpoint as shown in the main [README](../README.md#-evaluation-metrics); the network is rebuilt from the model spec saved in the checkpoint.

Tests: `uv run pytest -q` (includes an end-to-end training run on synthetic data, CPU, W&B off).

## Running on an NVIDIA GPU (DGX Spark)

The base Compose file has no GPU access, so it also runs on machines without an NVIDIA GPU (e.g. macOS). On a GPU machine add `docker/docker-compose.gpu.yml` (needs the NVIDIA Container Toolkit on the host, which DGX OS ships). Without it the container does not see the GPU, and with `hardware.device: cuda` training stops with `CUDA is not available` instead of silently training on the CPU.

**1. GPU check (run this first).** The locked `torch` has a Linux aarch64 wheel built against CUDA 13, but whether it contains kernels for the Spark's GB10 GPU (Blackwell, compute capability 12.1) is not verified yet. Expected: `True`, the GB10 device name and `(12, 1)`, without a warning about unsupported compute capability:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

If it prints `False`, a CUDA error or an unsupported-capability warning, install torch from the PyTorch CUDA index instead (configure it in `pyproject.toml` via `[tool.uv.index]` / `[tool.uv.sources]`, limited to Linux so macOS still resolves).

**Before the first training run:**

- **Weights & Biases:** copy `.env.example` to `.env` in the repository root and fill in `WANDB_API_KEY` (`.env` is gitignored, never commit it). Docker Compose passes it into the container (`env_file`), and the train/test scripts load it for local runs too. Without it, the container asks for the key interactively and forgets it when it is removed. Without W&B: `logging.mode: disabled` (or `offline`, sync later with `wandb sync`).
- **Data:** the first run downloads SUN RGB-D (~7 GB) and prepares it (~11 min); at least 40 GB of free disk space is needed (the collector checks it). Later runs reuse `data/processed/` and download nothing.
- **Working directory:** run every command from the repository root; `dataset.root` in the config is relative to it.
- **Shared memory:** Compose gives the container `shm_size: 8gb`, because DataLoader workers pass batches through `/dev/shm` and Docker's 64 MB default fails with `unable to allocate shared memory(shm) ... No space left on device`. With plain `docker run`, add `--shm-size=8g`.
- **Pretrained weights:** the ImageNet encoder weights are downloaded on first use. Locally they are cached; in Docker there is no cache volume yet, so every container run downloads them again (slower start, not an error).
