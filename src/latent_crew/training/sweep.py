"""Hyperparameter optimisation as one W&B sweep: all trials are grouped under a single sweep in W&B.

Works for both tasks (``--task segmentation`` is the default, ``--task detection`` is the YOLO detector).
Three commands (scripts/sweep_segmentation.sh and scripts/sweep_detection.sh wrap all of them):
    python -m latent_crew.training.sweep create configs/sweeps/segmentation.yaml
        registers the sweep in W&B and prints its path (entity/project/sweep_id) as the last line
    python -m latent_crew.training.sweep trial --task <task> --config configs/sweeps/<trial>.yaml
        trains one trial; `wandb agent` runs this (the sweep YAML's `command:`), it is not meant to be run by hand
    python -m latent_crew.training.sweep best entity/project/sweep_id --task <task> [--out <config.yaml>]
        writes the best trial's values as an experiment config on top of the task's baseline (segmentation:
        configs/experiments/sweep_best.yaml, detection: configs/experiments/detection_sweep_best.yaml) for the
        final full-length run (trials are shorter or stopped early by Hyperband)

A trial passes the trial YAML to `wandb.init`, and W&B deep-merges the sampled values into it (sweep parameters are
nested like the config sections, e.g. training.lr). The merged run config is then validated and trained like any
other config, so W&B shows the full config of every trial. Checkpoints go to <output_dir>/sweeps/<sweep_id>/<run_id>/.
"""

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict

import wandb
import yaml

from latent_crew.config import read_yaml


@dataclass(frozen=True)
class SweepTask:
    """What differs between the segmentation and the detection sweep."""

    config_cls: Callable[[], type]  # returns the config class (imported lazily)
    train: Callable[[Any], Path]  # trains one config
    base: str  # baseline config, relative to configs/experiments/, that the best trial is written on top of
    best_name: str  # experiment.name of the final full-length run
    best_out: str  # default path of the exported best config
    extra: Dict[str, Any] = field(default_factory=dict)  # further sections of the exported best config


def _segmentation_config() -> type:
    from latent_crew.config import SegmentationConfig

    return SegmentationConfig


def _train_segmentation(config: Any) -> Path:
    from latent_crew.training.train_segmentation import train

    return train(config)  # init_wandb reuses the trial's run instead of starting a new one


def _detection_config() -> type:
    from latent_crew.detection_config import DetectionConfig

    return DetectionConfig


def _train_detection(config: Any) -> Path:
    """Trains one detection trial and stores its best val mAP50-95 as the run summary the sweep ranks by.

    The ultralytics W&B callback logs into the trial's run every epoch, but the summary would keep the last epoch's
    value; the sweep should rank a trial by its best epoch (as ultralytics' best.pt does), so it is set here.
    """
    from latent_crew.training.train_detection import train

    run_dir = train(config)
    metric = "metrics/mAP50-95(B)"
    results = run_dir / "results.csv"
    if wandb.run is not None and results.exists():
        with open(results, newline="", encoding="utf-8") as f:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]
        values = [float(row[metric]) for row in rows if row.get(metric)]
        if values:
            wandb.run.summary[metric] = max(values)
    wandb.finish()  # ultralytics does not finish a run it did not start
    return run_dir


TASKS: Dict[str, SweepTask] = {
    "segmentation": SweepTask(
        config_cls=_segmentation_config,
        train=_train_segmentation,
        base="../segmentation.yaml",
        best_name="sunrgbd_rgbd_resnet50_deeplabv3plus_sweep_best",
        best_out="configs/experiments/sweep_best.yaml",
        extra={"logging": {"tags": ["sweep_best"]}},
    ),
    "detection": SweepTask(
        config_cls=_detection_config,
        train=_train_detection,
        base="../detection.yaml",
        best_name="sunrgbd_yolo26n_2d_sweep_best",
        best_out="configs/experiments/detection_sweep_best.yaml",
    ),
}


def create_sweep(sweep_path: str | Path) -> str:
    """Registers the sweep defined in `sweep_path` and returns its full path for `wandb agent`."""
    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep = yaml.safe_load(f)
    entity, project = sweep.get("entity"), sweep["project"]
    sweep_id = wandb.sweep(sweep, entity=entity, project=project)
    return f"{entity or wandb.Api().default_entity}/{project}/{sweep_id}"


def trial_config(task: SweepTask, run_config: Dict[str, Any], sweep_id: str, run_id: str) -> Any:
    """Turns the W&B run config (trial YAML + sampled values) into a validated config with its own output dir.

    Only the sections of the trial YAML are kept: W&B's `_wandb` key and the flat keys ultralytics adds to the run
    config are dropped.
    """
    raw = {key: run_config[key] for key in config_sections(run_config) if not key.startswith("_")}
    experiment = raw["experiment"]
    raw["experiment"] = {**experiment, "name": run_id,
                         "output_dir": str(Path(experiment["output_dir"]) / "sweeps" / sweep_id)}
    return task.config_cls().from_dict(raw)


def config_sections(run_config: Dict[str, Any]) -> list:
    """Keys of the run config that are config sections (nested dicts, e.g. `training:`)."""
    return [key for key, value in run_config.items() if isinstance(value, dict)]


def swept_values(parameters: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """Picks the swept keys out of a run config, keeping the nesting of the sweep's `parameters:` block."""
    out = {}
    for key, spec in parameters.items():
        if "parameters" in spec:  # nested section, e.g. training: {parameters: {lr: ...}}
            out[key] = swept_values(spec["parameters"], values[key])
        else:
            out[key] = values[key]
    return out


def export_best(task: SweepTask, sweep_path: str, dest: str | Path) -> Path:
    """Writes the best finished trial of a sweep (by the sweep metric) as an experiment config on the baseline.

    Only the swept values are written, so everything else, including the 100 epochs, comes from the baseline.
    """
    sweep = wandb.Api().sweep(sweep_path)
    best = sweep.best_run()
    if best is None:
        raise RuntimeError(f"Sweep {sweep_path} has no finished trial with metric {sweep.config['metric']['name']}")
    metric = sweep.config["metric"]["name"]
    raw = {
        "base": task.base,
        "experiment": {"name": task.best_name},
        **swept_values(sweep.config["parameters"], best.config),
        **task.extra,
    }
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Experiment: best trial of W&B sweep {sweep_path} (run {best.id}, {metric} "
              f"{best.summary.get(metric)}), generated by `python -m latent_crew.training.sweep best`.\n"
              f"# Only the swept values are listed; the rest, including the full epoch count, comes from the base.\n")
    dest.write_text(header + yaml.dump(raw, default_flow_style=False, sort_keys=False), encoding="utf-8")
    return dest


def run_trial(task_name: str, config_path: str | Path) -> Path:
    """One sweep trial: starts the W&B run with the sampled values, then trains; returns the task's train output."""
    task = TASKS[task_name]
    base = read_yaml(config_path)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    # Entity, project and sweep id come from the agent's environment
    tags = base.get("logging", {}).get("tags", ["sweep"])
    run = wandb.init(config=base, job_type=task_name, tags=tags, dir="outputs")
    config = trial_config(task, run.config.as_dict(), run.sweep_id or "no_sweep", run.id)
    run.config.update({"experiment": config.to_dict()["experiment"]}, allow_val_change=True)
    return task.train(config)


def main() -> None:
    """Command-line entry point: `create <sweep.yaml>`, `trial --config <trial.yaml>` or `best <sweep path>`."""
    parser = argparse.ArgumentParser(description="W&B hyperparameter sweep (segmentation or detection).")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Register a sweep in W&B and print its path")
    create.add_argument("sweep", help="Sweep definition, e.g. configs/sweeps/segmentation.yaml")
    trial = commands.add_parser("trial", help="Train one trial (run by `wandb agent`)")
    trial.add_argument("--config", required=True, help="Trial base config, e.g. configs/sweeps/trial.yaml")
    trial.add_argument("--task", choices=TASKS, default="segmentation", help="Which model the trial trains")
    best = commands.add_parser("best", help="Write the best trial's values as an experiment config")
    best.add_argument("sweep", help="Sweep path entity/project/sweep_id (printed by `create`)")
    best.add_argument("--task", choices=TASKS, default="segmentation", help="Which model the sweep trained")
    best.add_argument("--out", default=None, help="Where to write the config (default: the task's best_out)")
    args = parser.parse_args()

    if args.command == "create":
        print(create_sweep(args.sweep))
    elif args.command == "trial":
        run_trial(args.task, args.config)
    else:
        task = TASKS[args.task]
        print(f"Wrote {export_best(task, args.sweep, args.out or task.best_out)}")


if __name__ == "__main__":
    main()
