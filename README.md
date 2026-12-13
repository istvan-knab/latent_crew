> [!IMPORTANT]
> **Grading:** our team is going for the **offered grade** (*megajánlott jegy*). We would like to receive the offered grade, not only the signature (*aláírás*).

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
| **Detection model** | Ultralytics YOLO26 (nano, COCO-pretrained), RGB input, 2D boxes from the SUN RGB-D metadata |
| **Training** | NVIDIA DGX Spark, bf16 AMP, experiments and sweeps tracked in Weights & Biases |
| **Real-world evaluation** | Live inference on an Intel RealSense D435i RGB-D camera |

## 🗺️ Project plan

<p align="center">
  <img alt="Project plan: create repo, prepare data, then basic and hyperparameter-optimised segmentation and detection in parallel, merged into deploy to camera" src="assets/roadmap-light.png" width="90%">
</p>

| Milestone | Content | Where | Status |
| --- | --- | --- | --- |
| 1 | Data sources and download scripts, data exploration and visualisation, train/validation/test data preparation | [`docs/milestones/milestone_1.ipynb`](docs/milestones/milestone_1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/istvan-knab/latent_crew/blob/main/docs/milestones/milestone_1.ipynb)<br>Data code and description: [`data/`](data/README.md) | ✅ Done |
| 2 | Efficient data loading, training and evaluation with standard metrics for segmentation and 2D detection; segmentation training-optimisation experiments and hyperparameter sweep | [How to run the training](#-how-to-run-the-training), [Evaluation metrics](#-evaluation-metrics), [`configs/experiments/`](configs/experiments) | ✅ Done |
| 3 | Final submission: working, hyperparameter-optimised object detection and semantic segmentation running live on hardware (Intel RealSense D435i camera) | [`demo/`](demo/README.md) | 🚧 In progress |

<details>
<summary><b>Run the Milestone 1 notebook locally</b></summary>

Open it in Colab with the button in the table above, or run it locally:

```bash
pip install -r data/requirements.txt matplotlib ipykernel
python data/scripts/collect_data.py        # download and prepare the data (about 10 GB, 40 GB free space)
python data/scripts/data_evaluation.py     # data checks, writes data/reports/
jupyter notebook docs/milestones/milestone_1.ipynb
```

The notebook shows the stored results of the data pipeline; the data description and options (train/val/test ratio, 3D boxes) are in [`data/README.md`](data/README.md). On Colab the first cell can run the pipeline (`RUN_PIPELINE = True`).

</details>

## ⚡ How to run the training

Environment: Python 3.14 (`.python-version`), dependencies in `pyproject.toml`, locked in `uv.lock`. Both trainings run in one of two ways, with the same scripts and configs. Run every command from the repository root.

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

On the DGX Spark, check the GPU once before the first run: see [GPU setup](docs/segmentation_training.md#running-on-an-nvidia-gpu-dgx-spark).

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

Checkpoints land in `checkpoints/<experiment.name>/`, metrics and curves in Weights & Biases.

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

## 🧩 Segmentation

Baseline config: `configs/segmentation.yaml` (DeepLabV3+ ResNet-50, RGB-D input, CE loss, bf16 AMP). The best checkpoint by val mIoU is saved to `checkpoints/<experiment.name>/best.pt` and uploaded to W&B as a model artifact; early stopping stops after 10 epochs without val mIoU gain.

**Experiments.** Each config in `configs/experiments/` changes one thing against the baseline; train it like the baseline (e.g. `scripts/train_segmentation.sh configs/experiments/dice_ce.yaml`).

| Group | Configs |
|---|---|
| Loss | `class_weighting`, `dice_ce`, `label_smoothing` |
| Regularisation | `weight_decay`, `l1`, `elastic_net`, `dropout`, `early_stopping` |
| Augmentation | `strong_aug`, `copy_paste`, `rare_sampling`, `rare_class_aug` |
| Optimisation / model | `encoder_lr`, `resnet34`, `combined` |

**Hyperparameter optimisation.** One W&B sweep (Bayesian search on val mIoU, Hyperband early termination) defined in `configs/sweeps/segmentation.yaml`; after the trials the best configuration is retrained for the full 100 epochs automatically:

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm latent-crew \
  scripts/sweep_segmentation.sh configs/sweeps/segmentation.yaml 25
```

Details (checkpoints and artifacts, W&B dashboard, every experiment, rare-class augmentation, sweep options, DGX GPU setup): [`docs/segmentation_training.md`](docs/segmentation_training.md).

## 📦 Detection

Baseline config: `configs/detection.yaml` (YOLO26 nano, COCO-pretrained, 640 px, 20 epochs). On the first run the script builds a YOLO-format dataset from the SUN RGB-D 2D boxes into `data/processed/sunrgbd_yolo/` (the most frequent classes, same train/val/test split as segmentation) and reuses it afterwards. Weights, curves, confusion matrix and `results.csv` go to `checkpoints/<experiment.name>/`.

## 📷 Live demo

Live RGB + depth view of a plugged-in Intel RealSense D435i (runs locally with uv, no Docker; `q` or Esc quits):

```bash
demo/realsense_stream.sh            # add --sudo on macOS if the camera is not found
```

Requirements, supported platforms and options: [`demo/README.md`](demo/README.md).

## 📁 Repository structure

```
assets/     README banner and roadmap images and the scripts that draw them
configs/    YAML configs: segmentation.yaml and detection.yaml baselines, experiments/, sweeps/
data/       dataset download, preparation and evaluation (see data/README.md)
demo/       live camera demo (RealSense viewer, demo checkpoints)
docker/     Dockerfile, docker-compose.yml, GPU override
docs/       documentation (segmentation training details, model notes); docs/milestones/ holds one notebook per milestone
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
