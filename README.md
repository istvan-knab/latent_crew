<p align="center">
  <img src="https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white" alt="Python 3.14">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/PyTorch-DeepLabV3%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch DeepLabV3+">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26-111F68?logo=ultralytics&logoColor=white" alt="Ultralytics YOLO26">
  <img src="https://img.shields.io/badge/W%26B-tracked-FFBE00?logo=weightsandbiases&logoColor=black" alt="Weights & Biases">
  <br>
  <img src="https://img.shields.io/badge/dataset-SUN%20RGB--D-6f42c1" alt="SUN RGB-D">
  <img src="https://img.shields.io/badge/camera-Intel%20RealSense%20D435i-0071C5?logo=intel&logoColor=white" alt="Intel RealSense D435i">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20DGX%20Spark-76B900?logo=nvidia&logoColor=white" alt="NVIDIA DGX Spark">
  <img src="https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

<p align="center">
  <img alt="Latent Crew: letters shown as detection boxes and segmentation masks" src="assets/banner-light.png" width="100%">
</p>

## 👥 Team

<table align="center">
  <tr>
    <td align="center" width="200">
      <a href="https://github.com/istvan-knab"><img src="https://github.com/istvan-knab.png?size=200" width="100" alt="István Gellért Knáb"><br><b>István Gellért Knáb</b></a><br>
      <sub>Neptun: BWKUGQ</sub>
    </td>
    <td align="center" width="200">
      <a href="https://github.com/veressboti"><img src="https://github.com/veressboti.png?size=200" width="100" alt="Botond Veress"><br><b>Botond Veress</b></a><br>
      <sub>Neptun: H2J0GS</sub>
    </td>
    <td align="center" width="200">
      <a href="https://github.com/hnotsoga"><img src="https://github.com/hnotsoga.png?size=200" width="100" alt="Ágoston Horváth"><br><b>Ágoston Horváth</b></a><br>
      <sub>Neptun: GI41M1</sub>
    </td>
  </tr>
</table>

## 🎯 Goal of the project

The goal of the team is to develop deep learning based computer vision methods that recognise given objects and locate them in 2D, determining both their position and their extent in the image. We approach this task in two complementary ways: with **object detection**, which describes each object by a class label and a bounding box, and with **semantic segmentation**, which assigns a class label to every pixel.

The methods are trained and evaluated on the indoor RGB-D dataset **SUN RGB-D** (37 classes), with **NYU Depth V2** as an additional test set. The models start from pretrained backbones (transfer learning) to keep the computational cost low, and are improved step by step with training-optimisation techniques (loss functions, regularisation, augmentation, hyperparameter sweeps) measured against a common baseline. Finally, the performance of the trained neural networks is evaluated on a real Intel RealSense D435i depth camera, running live on its RGB-D stream, to show how well they transfer from the dataset to real-world scenes.

| | |
|---|---|
| **Data** | SUN RGB-D (RGB + depth, 37 classes); NYU Depth V2 as extra test set |
| **Segmentation model** | DeepLabV3+ with a ResNet-50 encoder (`segmentation-models-pytorch`), 4-channel RGB-D input |
| **Training** | NVIDIA DGX Spark, bf16 AMP, experiments and sweeps tracked in Weights & Biases |
| **Real-world evaluation** | Live inference on an Intel RealSense D435i RGB-D camera |

## 🗺️ Project plan

<p align="center">
  <img alt="Project plan: create repo, prepare data, then basic and hyperparameter-optimised segmentation and detection in parallel, merged into deploy to camera" src="assets/roadmap-light.png" width="90%">
</p>

| Milestone | Content | Where | Status |
| --- | --- | --- | --- |
| 1 | Data sources and download scripts, data exploration and visualisation, train/validation/test data preparation | [`docs/milestones/milestone_1.ipynb`](docs/milestones/milestone_1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/istvan-knab/latent_crew/blob/main/docs/milestones/milestone_1.ipynb)<br>Data code and description: [`data/`](data/README.md) | ✅ Done |
| 2 | Segmentation baseline, training-optimisation experiments and hyperparameter sweep | [`configs/experiments/`](configs/experiments), [Segmentation](#-segmentation) | ✅ Done |

## ⚡ How to run the training

Both trainings run in one of two ways, with the same scripts and configs. Run every command from the repository root.

| | Where | When to use |
|---|---|---|
| **Docker** (recommended) | `latent-crew` Compose service, plus `docker/docker-compose.gpu.yml` for GPU access | GPU training, e.g. on the DGX Spark; reproducible reference environment |
| **uv** | local Python 3.14 environment from `uv.lock` | quick local runs and debugging (CPU or a local GPU) |

Once, before the first run:

```bash
cp .env.example .env                                     # fill in WANDB_API_KEY (or set logging.mode: disabled)
docker compose -f docker/docker-compose.yml build        # Docker
uv sync                                                  # or: uv
```

The first run downloads and prepares SUN RGB-D automatically (~7 GB download, 40 GB free space needed).

**Semantic segmentation** (DeepLabV3+ ResNet-50, RGB-D), config `configs/segmentation.yaml`:

```bash
# Docker + GPU (DGX Spark)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/train_segmentation.sh configs/segmentation.yaml
# uv
scripts/train_segmentation.sh configs/segmentation.yaml
```

**2D object detection** (YOLO26, RGB), config `configs/detection.yaml`:

```bash
# Docker + GPU (DGX Spark)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/train_detection.sh configs/detection.yaml
# uv
scripts/train_detection.sh configs/detection.yaml
```

Any experiment config works in place of the baseline (e.g. `configs/experiments/dice_ce.yaml`). Checkpoints land in `checkpoints/<experiment.name>/`, metrics in Weights & Biases. Details: [Getting started](#-getting-started) and [Segmentation](#-segmentation).

## 📏 Evaluation metrics

Both models are evaluated on the held-out `test` split of SUN RGB-D; the `val` split is used during training for model selection (best checkpoint, early stopping).

**Semantic segmentation** (computed from a confusion matrix over all test pixels, `src/latent_crew/evaluation/metrics.py`):

- **mIoU** (mean Intersection over Union): for each class, the overlap between the predicted and the ground-truth pixels divided by their union, TP / (TP + FP + FN), averaged over the classes present in the ground truth. The main metric: it is used for model selection and to compare experiments.
- **Per-class IoU**: the same IoU for every class separately, showing which objects the model handles well and which it misses (e.g. small, rare classes).
- **Pixel accuracy**: share of all pixels that get the correct class. Easy to read, but dominated by large classes such as wall and floor.
- **Mean class accuracy**: per-class pixel accuracy (recall) averaged over the classes, so rare classes count as much as frequent ones.

**2D object detection** (Ultralytics validator, `src/latent_crew/evaluation/test_detection.py`):

- **mAP@0.5:0.95**: mean Average Precision averaged over IoU thresholds 0.50 to 0.95 (step 0.05), so it also rewards tight, well-placed boxes. The main detection metric (COCO standard).
- **mAP@0.5**: mean Average Precision where a predicted box counts as correct if it overlaps a ground-truth box of the same class with IoU ≥ 0.5.
- **Precision**: share of the predicted boxes that are correct (few false alarms).
- **Recall**: share of the ground-truth objects that are found (few missed objects).

Run the evaluation on a trained checkpoint:

```bash
# Segmentation: prints the table, writes <checkpoint>_test_metrics.json, logs a W&B run tagged `evaluation`
scripts/test_segmentation.sh configs/segmentation.yaml checkpoints/sunrgbd_rgbd_resnet50_deeplabv3plus/best.pt
# Detection: prints the metrics, writes checkpoints/<experiment.name>/metrics_test.json
scripts/test_detection.sh configs/detection.yaml checkpoints/sunrgbd_yolo26n_2d/weights/best.pt test
```

In Docker, prefix the same commands with `docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew`.

## 🚀 Getting started

**Environment:** Python 3.14 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/) as package manager, dependencies declared in `pyproject.toml` and locked in `uv.lock`. The Docker image built from `docker/Dockerfile` is the reference environment. Every command below runs either locally with uv or in the `latent-crew` Compose service; run them from the repository root.

```bash
uv sync                                                  # local
docker compose -f docker/docker-compose.yml build        # Docker
```

Put your Weights & Biases key in `.env` (`cp .env.example .env`, then fill in `WANDB_API_KEY`; `.env` is gitignored), or log in once with `uv run wandb login`. To train without W&B set `logging.mode: disabled`.

<details>
<summary><b>Running on an NVIDIA GPU (DGX Spark)</b></summary>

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

</details>

<details>
<summary><b>Milestone 1 notebook</b></summary>

Open the notebook in Colab with the button in the milestone table under [Project plan](#%EF%B8%8F-project-plan), or locally:

```bash
pip install -r data/requirements.txt matplotlib ipykernel
python data/scripts/collect_data.py        # download and prepare the data (about 10 GB, 40 GB free space)
python data/scripts/data_evaluation.py     # data checks, writes data/reports/
jupyter notebook docs/milestones/milestone_1.ipynb
```

The notebook shows the stored results of the data pipeline; the data description and options (train/val/test ratio, 3D boxes) are in [`data/README.md`](data/README.md). On Colab the first cell can run the pipeline (`RUN_PIPELINE = True`).

</details>

## 🧩 Segmentation

Segmentation is configured in `configs/segmentation.yaml`: dataset, encoder, decoder, input modalities (RGB or RGB-D), hyperparameters and W&B logging. Options and best practices: [docs/segmentation_models.md](docs/segmentation_models.md).

### Train

```bash
scripts/train_segmentation.sh configs/segmentation.yaml
# on the DGX Spark (GPU)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/train_segmentation.sh configs/segmentation.yaml
```

At start the script checks `data/processed/<dataset>/index.jsonl` and the files it lists. If something is missing, it runs `data/scripts/collect_data.py` for that dataset (download, verify, extract, prepare; resumable, needs ~40 GB free space). Only `sunrgbd` is supported.

Early stopping: `training.early_stopping_patience: 10` (in `configs/segmentation.yaml`) stops after 10 validations without a val mIoU gain; 0 turns it off. The best checkpoint is kept either way.

Checkpoints go to `checkpoints/<experiment.name>/` (`best.pt` by validation mIoU, `last.pt`, `config.yaml`). Validation uses the `val` split of `index.jsonl` (SUN RGB-D: 528 images, a fixed seeded 10 % of the official train set, set by `[split] val_ratio` in `data/config.toml`); training uses the remaining 4757 `train` images. The test split is only used by the test script.

After successful training, the run logs a W&B artifact of type `model`, named `segmentation-<run_id>`, containing `best.pt`, `last.pt` and `config.yaml`. Find it in the run's **Artifacts** tab; its metadata includes the model specification, best validation mIoU and best epoch. Both checkpoints include the weights, model specification, class names and configuration needed to rebuild the network. With `logging.mode: online` the artifact is uploaded; `offline` stages it for later `wandb sync`, and `disabled` keeps only the local checkpoints. Existing checkpoints are not uploaded retroactively.

<details>
<summary><b>W&B dashboard sections</b></summary>

The W&B dashboard of a training run has fixed sections (`src/latent_crew/utils/wandb_sections.py`):

| Section | Content |
|---|---|
| `loss/` | mean training loss per epoch and validation loss, and both together on one chart (`loss/train_vs_val`) |
| `metrics/` | validation mIoU, pixel accuracy, mean class accuracy, per-class IoU bar chart, learning rate at the end of each epoch |
| `samples/` | the same `logging.num_sample_images` validation images every epoch: RGB, depth, ground truth, prediction, ground-truth overlay, prediction overlay |
| `optim/` | per-iteration training loss and learning rate per parameter group |

</details>

### Experiments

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

<details>
<summary><b>Rare-class augmentation</b></summary>

Implemented in `src/latent_crew/data/rare_classes.py`; all switches are under `augmentation:`, off in the baseline. Weak classes such as bag, paper or box are small objects, so instead of flipping the few images that show them again, they are shown in new contexts. The rare classes are the `rare_classes` (12) classes with the smallest pixel share in the train split, measured once and cached as `class_pixels_train.npz` in the dataset root.

- `copy_paste_prob`: chance per training sample to paste 1..`copy_paste_max_objects` rare objects (one connected component each, cut from another training image) with their RGB, depth and label. The object is moved to the scene depth at the paste position: its depth values and its size are scaled together (pinhole camera), and it occludes what was there.
- `rare_crop_prob`: chance to place the random crop around a rare-class pixel (also hits pasted objects), so the crop does not cut small objects away.
- `repeat_factor_threshold`: repeat-factor sampling (LVIS); images containing a class that appears in fewer than this share of the images are drawn up to sqrt(threshold / frequency) times more often. An epoch still has as many draws as there are images, so the LR schedule stays comparable.

All keys are flat numbers, so they can be swept like the other augmentation keys.

</details>

### Hyperparameter sweep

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

### Visualise and test

Show one sample as the model sees it (RGB, depth, label mask, overlay; `--augment` applies the training augmentation):

```bash
scripts/visualize_segmentation.sh configs/segmentation.yaml --index 0
```

Test a checkpoint: evaluates on the test split (mIoU, per-class IoU, pixel accuracy), prints the table, writes `<checkpoint>_test_metrics.json` and logs a W&B run tagged `evaluation`. The network is rebuilt from the model spec saved in the checkpoint.

```bash
scripts/test_segmentation.sh configs/segmentation.yaml checkpoints/sunrgbd_rgbd_resnet50_deeplabv3plus/best.pt
# or in Docker
docker compose -f docker/docker-compose.yml run --rm latent-crew scripts/test_segmentation.sh configs/segmentation.yaml checkpoints/sunrgbd_rgbd_resnet50_deeplabv3plus/best.pt
```

Tests: `uv run pytest -q` (includes an end-to-end training run on synthetic data, CPU, W&B off).

## 📷 Live demo

The `demo/` folder holds everything for the demo (see [`demo/README.md`](demo/README.md)). `demo/realsense_stream.py` shows the RGB and the colourised depth stream of a plugged-in Intel RealSense camera (e.g. D435i) side by side, with FPS; `q` or Esc quits. It runs locally with uv (no Docker):

```bash
demo/realsense_stream.sh
```

- **SDK:** comes from the optional `camera` extra in `pyproject.toml` (`pyrealsense2-macosx` on macOS, `pyrealsense2` on Linux/Windows); plain `uv sync` and Docker leave it out.
- **Supported:** macOS 15+ on Apple Silicon, Linux x86_64 and Windows, Python 3.14. Linux aarch64 (e.g. the DGX Spark) has no wheel; build librealsense from source there.
- **macOS USB access:** if the camera is not found or access is refused, run `demo/realsense_stream.sh --sudo`. It installs the environment as your user and only runs the viewer as root.
- **USB 3:** use a USB 3 capable USB-C port and cable, ideally without a hub; over USB 2 the depth stream fails to start or only runs at low resolution and frame rate.
- Options: `--width`, `--height`, `--fps`, `--max-depth` (metres at the far end of the colour scale).

## 📁 Repository structure

```
assets/     README banner and roadmap images and the scripts that draw them
configs/    YAML configs: segmentation.yaml baseline, experiments/, sweeps/
data/       dataset download, preparation and evaluation (see data/README.md)
demo/       live camera demo (RealSense viewer, demo checkpoints)
docker/     Dockerfile, docker-compose.yml, GPU override
docs/       documentation; docs/milestones/ holds one notebook per milestone
scripts/    entry-point shell scripts (train, test, sweep, visualise)
src/        latent_crew package (data, models, training, evaluation, utils)
tests/      pytest suite
```

---

<table align="center">
  <tr>
    <td align="center">
      <a href="https://forge.coreweave.com/wandb/istvan-knab-hun-ren-sztaki/latent-crew">
        <img src="https://img.shields.io/badge/Weights_%26_Biases-Check_run_results-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black" alt="Check run results on Weights & Biases">
      </a>
      <br>
      <sub>All training runs, sweeps and model artifacts of the project</sub>
    </td>
  </tr>
</table>
