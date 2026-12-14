"""DataEvaluator: statistics and quality report for the prepared datasets."""
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import PIL
import scipy.io
from PIL import Image
from tqdm import tqdm

from .config import load_config
from .data_collector import PATH_KEYS
from .extractors import sun_key
from .utils import get_logger, human_size, sha256_of
from .validators import ValidationError

log = get_logger(__name__)

# Fixed seed, so --sample-limit picks the same samples on every run
SEED = 0
# PIL image mode -> numpy dtype of the pixel values
MODE_DTYPES = {"RGB": "uint8", "L": "uint8", "I;16": "uint16", "I": "int32", "F": "float32"}
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
# Thresholds for suspicious RGB images, on the 0-1 scale
RGB_DARK_MEAN = 0.1
RGB_BRIGHT_MEAN = 0.9
RGB_LOW_STD = 0.02
# Depth PNGs: uint16 millimetres, 0 = no measurement
DEPTH_NEAR_MM = 100     # closer than 0.1 m is physically implausible for these sensors
DEPTH_FAR_MM = 10000    # beyond 10 m is outside the indoor sensor range
DEPTH_MIN_VALID = 0.5   # flag samples whose raw depth has fewer measured pixels than this
DEPTH_DIFF_MM = 10      # raw vs. filled differences above this count as changed
# A class is rare below this share of labelled pixels or in fewer images than this
RARE_PIXEL_RATIO = 0.001
RARE_IMAGES = 10
TOP_CLASSES = 10
# RGB-depth alignment: depth edges are relative depth jumps above DEPTH_EDGE between
# neighbouring pixels, RGB edges the strongest RGB_EDGE_SHARE of the gradients.
# The best of all shifts up to MAX_SHIFT px is searched; a sample is flagged when it
# is more than SHIFT_FLAG px away and matches SHIFT_GAIN times better than no shift.
DEPTH_EDGE = 0.05
RGB_EDGE_SHARE = 0.1
MAX_SHIFT = 6
SHIFT_FLAG = 2
SHIFT_GAIN = 2.0
MIN_DEPTH_EDGES = 500
# Near duplicates: 256-bit difference hashes (16x16) at most this many bits apart
HASH_SIZE = 16
NEAR_DUP_BITS = 10
# Issue kinds that mean broken data (exit code 1); all other kinds are warnings
ERROR_KINDS = {"missing", "unreadable", "bad_format", "bad_channels", "bad_values",
               "size_mismatch", "duplicate_id", "duplicate_path", "unknown_split"}
# Sample ids listed per issue in the report (all of them go to self.problems)
EXAMPLES = 10


def _hist_stats(hist: np.ndarray, scale: float = 255, digits: int = 4) -> dict:
    """Exact statistics from a histogram whose bin i holds the count of value i.

    Values are divided by scale: 255 gives the 0-1 range for uint8, 1 keeps raw values.
    """
    n = hist.sum()
    if n == 0:
        return {}
    v = np.arange(len(hist)) / scale
    mean = (v * hist).sum() / n
    std = np.sqrt(((v - mean) ** 2 * hist).sum() / n)
    nonzero = np.flatnonzero(hist)
    cdf = np.cumsum(hist) / n

    def pct(p: float) -> float:
        """Value at the p-th percentile, read from the cumulative histogram."""
        return round(int(np.searchsorted(cdf, p / 100)) / scale, digits)

    return {
        "mean": round(float(mean), digits),
        "std": round(float(std), digits),
        "min": round(float(nonzero[0]) / scale, digits),
        "max": round(float(nonzero[-1]) / scale, digits),
        "median": pct(50),
        "percentiles": {str(p): pct(p) for p in PERCENTILES},
    }


def _summary(values: list[float]) -> dict:
    """Min, mean and max of a list of per-sample values."""
    if not values:
        return {}
    return {"min": round(float(min(values)), 4), "mean": round(float(np.mean(values)), 4),
            "max": round(float(max(values)), 4)}


def _split_table(rows: list[dict], key: str) -> dict:
    """Train/test counts per value of an index field, and values seen in one split only."""
    table: dict[str, Counter] = {}
    for r in rows:
        table.setdefault(r.get(key, "unknown"), Counter())[r["split"]] += 1
    order = sorted(table, key=lambda v: -sum(table[v].values()))
    return {
        "values": len(table),
        "counts": {v: {"train": table[v]["train"], "val": table[v]["val"], "test": table[v]["test"]}
                   for v in order},
        "train_only": [v for v in order if not table[v]["test"]],
        "test_only": [v for v in order if not (table[v]["train"] or table[v]["val"])],
    }


def _best_shift(gray: np.ndarray, depth: np.ndarray) -> tuple | None:
    """Shift (dy, dx) at which depth edges fall best on RGB edges.

    Returns ((dy, dx), match without shift, best match), or None if the depth map
    has too few edges to tell.
    """
    valid = depth > 0
    edges = np.zeros(depth.shape, bool)
    for a, b in ((depth[:, 1:], depth[:, :-1]), (depth[1:, :], depth[:-1, :])):
        ok = (a > 0) & (b > 0)
        jump = np.abs(a - b) > DEPTH_EDGE * np.minimum(a, b)
        edges[:a.shape[0], :a.shape[1]] |= ok & jump
    edges &= valid
    grad = np.zeros(gray.shape, np.float32)
    grad[:, :-1] = np.abs(np.diff(gray, axis=1))
    grad[:-1, :] = np.maximum(grad[:-1, :], np.abs(np.diff(gray, axis=0)))
    rgb_edges = grad > np.quantile(grad, 1 - RGB_EDGE_SHARE)

    m = MAX_SHIFT
    ys, xs = np.nonzero(edges[m:-m, m:-m])
    if len(ys) < MIN_DEPTH_EDGES:
        return None
    ys, xs = ys + m, xs + m
    # Smaller shifts first, so ties keep the smallest one
    candidates = sorted(((dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1)),
                        key=lambda s: (max(abs(s[0]), abs(s[1])), abs(s[0]) + abs(s[1])))
    best_shift, best = (0, 0), -1.0
    for dy, dx in candidates:
        score = float(rgb_edges[ys + dy, xs + dx].mean())
        if dy == dx == 0:
            score0 = score
        if score > best:
            best_shift, best = (dy, dx), score
    return best_shift, score0, best


def _near_duplicates(hashes: list[np.ndarray], splits: list[str], ids: list[str]) -> dict:
    """Pairs of images whose difference hashes are at most NEAR_DUP_BITS apart."""
    h = np.array(hashes).view(np.uint64) if hashes else np.zeros((0, 1), np.uint64)
    split = np.array(splits)
    pairs = Counter()
    test_with_train, examples = set(), []
    for i in range(len(h) - 1):
        bits = np.bitwise_count(h[i + 1:] ^ h[i]).sum(axis=1)
        close = np.flatnonzero(bits <= NEAR_DUP_BITS) + i + 1
        for j in close:
            kind = (split[i], split[j])
            if kind[0] == kind[1]:
                pairs[f"within_{kind[0]}"] += 1
            else:
                pairs["train_test"] += 1
                test_with_train.add(ids[i] if kind[0] == "test" else ids[j])
                if len(examples) < EXAMPLES:
                    examples.append([ids[i], ids[j]])
    return {
        "near_pairs_within_train": pairs["within_train"],
        "near_pairs_within_test": pairs["within_test"],
        "near_pairs_train_test": pairs["train_test"],
        "test_samples_with_near_train": len(test_with_train),
        "train_test_examples": examples,
    }


class DataEvaluator:
    """Quality checks on the processed datasets: folder structure, RGB, depth, labels and RGB-depth alignment.

    `evaluate` runs every check and returns one result dict; `write_reports` saves it as JSON + Markdown
    (data/reports/) together with the list of problematic samples.
    """

    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)
        self.cfg = load_config(self.data_root)
        with open(self.cfg.manifest, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.sample_limit: int | None = None
        self.problems: list[dict] = []
        self._indexes: dict[str, list[dict]] = {}

    def evaluate(self, datasets: list[str], sample_limit: int | None = None) -> dict:
        """Run every check on each dataset and collect the results."""
        self.sample_limit = sample_limit
        self.problems = []
        start = time.perf_counter()
        result = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "program": self._program_info(),
            "sample_limit": sample_limit,
            "datasets": {},
        }
        for name in datasets:
            log.info("Evaluating %s", name)
            result["datasets"][name] = {
                "structure": self.evaluate_structure(name),
                "rgb": self.evaluate_rgb(name),
                "depth": self.evaluate_depth(name),
                "labels": self.evaluate_labels(name),
                "alignment": self.evaluate_alignment(name),
            }
        result["summary"] = {name: self._dataset_summary(name, parts)
                             for name, parts in result["datasets"].items()}
        result["problematic_samples"] = len(self.problems)
        result["errors"] = sum(s["errors"] for s in result["summary"].values())
        result["runtime_s"] = round(time.perf_counter() - start, 1)
        return result

    def _dataset_summary(self, dataset: str, parts: dict) -> dict:
        """Sample counts and the number of flagged samples, with errors and with warnings."""
        mine = [p for p in self.problems if p["dataset"] == dataset]
        samples = parts["structure"]["samples"]
        return {
            "samples": samples["total"], "train": samples["train"], "val": samples["val"],
            "test": samples["test"],
            "flagged_samples": len({p["id"] for p in mine}),
            "errors": len({p["id"] for p in mine if p["severity"] == "error"}),
            "warnings": len({p["id"] for p in mine if p["severity"] == "warning"}),
        }

    def _program_info(self) -> dict:
        """Code and library versions, so a report can be traced back to its source."""
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=self.data_root,
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
        return {"git_commit": commit, "python": platform.python_version(),
                "numpy": np.__version__, "pillow": PIL.__version__,
                "manifest": self.cfg.manifest.relative_to(self.data_root).as_posix(),
                "manifest_sha256": sha256_of(self.cfg.manifest)}

    def _load_index(self, dataset: str) -> list[dict]:
        """Rows of processed/<dataset>/index.jsonl (cached)."""
        if dataset not in self._indexes:
            index = self.cfg.processed / dataset / "index.jsonl"
            if not index.exists():
                raise ValidationError(
                    f"Missing {index}, run collect_data.py --prepare first")
            with open(index, encoding="utf-8") as fh:
                self._indexes[dataset] = [json.loads(line) for line in fh]
        return self._indexes[dataset]

    def _subset(self, rows: list[dict]) -> list[dict]:
        """At most sample_limit rows, picked at random but reproducibly."""
        if self.sample_limit is None or self.sample_limit >= len(rows):
            return rows
        picked = random.Random(SEED).sample(range(len(rows)), self.sample_limit)
        return [rows[i] for i in sorted(picked)]

    def _problem(self, dataset: str, sample_id: str, check: str, kind: str,
                 message: str) -> None:
        """Records one problem of a sample; its severity (error / warning) follows from the issue kind."""
        severity = "error" if kind in ERROR_KINDS else "warning"
        # Keep messages machine-independent: paths relative to processed/
        # (error texts may quote the path as a repr, with doubled backslashes)
        prefix = str(self.cfg.processed) + os.sep
        for p in (prefix, prefix.encode("unicode_escape").decode()):
            message = message.replace(p, "")
        self.problems.append({"dataset": dataset, "id": sample_id, "check": check,
                              "kind": kind, "severity": severity, "message": message})

    def _flagger(self, dataset: str, check: str, flagged: dict[str, list]) -> Callable[[str, str, str], None]:
        """Returns flag(kind, sample_id, message) for one check: lists the sample under flagged[kind]
        and records it as a problem (shared by the RGB, depth, label and alignment checks)."""
        def flag(kind: str, sample_id: str, message: str) -> None:
            flagged[kind].append(sample_id)
            self._problem(dataset, sample_id, check, kind, message)
        return flag

    def evaluate_structure(self, dataset: str) -> dict:
        """File counts, splits, missing or unreadable files, formats and resolutions."""
        start = time.perf_counter()
        out = self.cfg.processed / dataset
        rows = self._load_index(dataset)
        spec = self.manifest[dataset]
        n = len(rows)

        # Index consistency, checked on the full index
        splits = Counter(r["split"] for r in rows)
        ids = Counter(r["id"] for r in rows)
        paths = Counter(r[k] for r in rows for k in PATH_KEYS if k in r)
        unknown_split = [r["id"] for r in rows if r["split"] not in ("train", "val", "test")]
        for sample_id in unknown_split:
            self._problem(dataset, sample_id, "structure", "unknown_split", "unknown split")
        for sample_id, c in ids.items():
            if c > 1:
                self._problem(dataset, sample_id, "structure", "duplicate_id",
                              f"id used by {c} index rows")
        for r in rows:
            shared = [r[k] for k in PATH_KEYS if k in r and paths[r[k]] > 1]
            if shared:
                self._problem(dataset, r["id"], "structure", "duplicate_path",
                              f"paths shared with other samples: {shared}")

        missing, incomplete = Counter(), 0
        for r in tqdm(rows, desc=f"Checking {dataset} files", unit="sample"):
            gone = [k for k in PATH_KEYS if k in r and not (out / r[k]).exists()]
            missing.update(gone)
            if gone:
                incomplete += 1
                self._problem(dataset, r["id"], "structure", "missing",
                              f"missing files: {gone}")

        # Formats from the file headers only (pixels are decoded in the other checks)
        subset = self._subset(rows)
        files = {}
        unreadable = Counter()
        for r in tqdm(subset, desc=f"Reading {dataset} headers", unit="sample"):
            for k in PATH_KEYS:
                if k not in r or not (out / r[k]).exists():
                    continue
                stats = files.setdefault(
                    k, {"format": Counter(), "dtype": Counter(), "resolution": Counter()})
                try:
                    with Image.open(out / r[k]) as img:
                        stats["format"][img.format] += 1
                        stats["dtype"][MODE_DTYPES.get(img.mode, img.mode)] += 1
                        stats["resolution"][f"{img.width}x{img.height}"] += 1
                except OSError as e:
                    unreadable[k] += 1
                    self._problem(dataset, r["id"], "structure", "unreadable",
                                  f"unreadable {k}: {e}")

        downloads = sum(f["size_bytes"] for f in spec["files"])
        processed_files = [p for p in out.rglob("*") if p.is_file()]
        processed = sum(p.stat().st_size for p in processed_files)
        return {
            "name": spec["name"],
            "version": spec["version"],
            "source_files": [
                {"file": Path(f["download"]).name, "size_bytes": f["size_bytes"],
                 "sha256": f["sha256"]}
                for f in spec["files"]
            ],
            "disk_usage": {
                "downloads_bytes": downloads, "downloads": human_size(downloads),
                "processed_bytes": processed, "processed": human_size(processed),
                "processed_files": len(processed_files),
            },
            "samples": {
                "total": n, "train": splits["train"], "val": splits["val"], "test": splits["test"],
                "train_ratio": round(splits["train"] / n, 3) if n else None,
            },
            "index_issues": {
                "duplicate_ids": sum(c > 1 for c in ids.values()),
                "duplicate_paths": sum(c > 1 for c in paths.values()),
                "unknown_split": len(unknown_split),
            },
            "missing_files": dict(missing),
            "incomplete_samples": incomplete,
            "checked_samples": len(subset),
            "files": files,
            "unreadable_files": dict(unreadable),
            "runtime_s": round(time.perf_counter() - start, 1),
        }

    def evaluate_rgb(self, dataset: str) -> dict:
        """Channel statistics and dark, bright, low-contrast or broken RGB images."""
        start = time.perf_counter()
        out = self.cfg.processed / dataset
        rows = self._subset(self._load_index(dataset))

        # Per-sensor histograms: 3 channels x 256 values, exact for uint8 images
        hists: dict[str, np.ndarray] = {}
        sensor_samples = Counter()
        brightness = []
        flagged = {k: [] for k in ("dark", "bright", "low_contrast", "bad_channels",
                                   "unreadable")}

        flag = self._flagger(dataset, "rgb", flagged)

        for r in tqdm(rows, desc=f"RGB {dataset}", unit="sample"):
            try:
                with Image.open(out / r["rgb"]) as img:
                    a = np.asarray(img)
            except OSError as e:
                flag("unreadable", r["id"], f"unreadable rgb: {e}")
                continue
            if a.ndim != 3 or a.shape[2] != 3:
                flag("bad_channels", r["id"], f"rgb shape {a.shape}, expected (H, W, 3)")
                continue

            px = a.reshape(-1, 3)
            h = hists.setdefault(r["sensor"], np.zeros((3, 256), np.int64))
            for c in range(3):
                h[c] += np.bincount(px[:, c], minlength=256)
            sensor_samples[r["sensor"]] += 1

            mean, std = px.mean() / 255, px.std() / 255
            brightness.append(mean)
            if mean < RGB_DARK_MEAN:
                flag("dark", r["id"], f"dark image (mean {mean:.3f})")
            elif mean > RGB_BRIGHT_MEAN:
                flag("bright", r["id"], f"bright image (mean {mean:.3f})")
            if std < RGB_LOW_STD:
                flag("low_contrast", r["id"], f"low contrast image (std {std:.3f})")

        total = sum(hists.values()) if hists else np.zeros((3, 256), np.int64)
        by_sensor = {}
        for sensor, h in sorted(hists.items()):
            stats = [_hist_stats(h[c]) for c in range(3)]
            by_sensor[sensor] = {
                "samples": sensor_samples[sensor],
                "mean": [s["mean"] for s in stats],
                "std": [s["std"] for s in stats],
            }
        return {
            "checked_samples": len(rows),
            "scale": "0-1 (pixel value / 255)",
            "thresholds": {"dark_mean": RGB_DARK_MEAN, "bright_mean": RGB_BRIGHT_MEAN,
                           "low_contrast_std": RGB_LOW_STD},
            "channels": {name: _hist_stats(total[c]) for c, name in enumerate("RGB")},
            "brightness": _summary(brightness),
            "by_sensor": by_sensor,
            "flagged": {k: {"count": len(ids), "examples": ids[:EXAMPLES]}
                        for k, ids in flagged.items()},
            "runtime_s": round(time.perf_counter() - start, 1),
        }

    def evaluate_depth(self, dataset: str) -> dict:
        """Depth statistics, invalid and implausible pixels, raw vs. filled depth."""
        start = time.perf_counter()
        out = self.cfg.processed / dataset
        rows = self._subset(self._load_index(dataset))
        fields = [k for k in ("depth", "depth_raw") if rows and k in rows[0]]

        # One histogram per field: bin i counts the pixels at i mm, exact for uint16
        hists = {k: np.zeros(65536, np.int64) for k in fields}
        valid_ratios: dict[str, list[float]] = {k: [] for k in fields}
        # Per sensor, for the filled depth: [sum of valid mm, valid pixels, all pixels]
        sensors: dict[str, np.ndarray] = {}
        # Raw vs. filled: [raw holes, holes filled, both valid, abs diff sum, changed]
        compare = np.zeros(5, np.int64)
        flagged = {k: [] for k in ("unreadable", "bad_format", "empty", "low_valid",
                                   "constant")}

        flag = self._flagger(dataset, "depth", flagged)

        for r in tqdm(rows, desc=f"Depth {dataset}", unit="sample"):
            maps = {}
            for k in fields:
                try:
                    with Image.open(out / r[k]) as img:
                        a = np.asarray(img)
                except OSError as e:
                    flag("unreadable", r["id"], f"unreadable {k}: {e}")
                    continue
                if a.dtype != np.uint16 or a.ndim != 2:
                    flag("bad_format", r["id"], f"{k}: {a.dtype} {a.shape}, expected uint16 (H, W)")
                    continue
                maps[k] = a
                hists[k] += np.bincount(a.ravel(), minlength=65536)
                valid_ratios[k].append(float(np.count_nonzero(a)) / a.size)

            d = maps.get("depth")
            if d is not None:
                valid = d > 0
                ratio = valid.mean()
                if ratio == 0:
                    flag("empty", r["id"], "depth has no valid pixels")
                elif d[valid].min() == d[valid].max():
                        flag("constant", r["id"], f"constant depth ({d[valid][0]} mm)")
                s = sensors.setdefault(r["sensor"], np.zeros(3, np.int64))
                s += (int(d[valid].sum(dtype=np.int64)), int(valid.sum()), d.size)

            # Filled depth is always complete, so judge reliability by the measured pixels
            measured = maps.get("depth_raw") if "depth_raw" in fields else d
            if measured is not None:
                ratio = np.count_nonzero(measured) / measured.size
                if 0 < ratio < DEPTH_MIN_VALID:
                    flag("low_valid", r["id"], f"only {ratio:.1%} measured depth pixels")

            raw = maps.get("depth_raw")
            if d is not None and raw is not None and raw.shape == d.shape:
                holes = raw == 0
                both = ~holes & (d > 0)
                diff = np.abs(d[both].astype(np.int32) - raw[both])
                compare += (holes.sum(), (holes & (d > 0)).sum(), both.sum(),
                            diff.sum(dtype=np.int64), (diff > DEPTH_DIFF_MM).sum())

        result = {
            "checked_samples": len(rows),
            "unit": "mm",
            "scale": "uint16 PNG, 1 = 1 mm, 0 = no measurement",
            "thresholds": {"near_mm": DEPTH_NEAR_MM, "far_mm": DEPTH_FAR_MM,
                           "min_valid_ratio": DEPTH_MIN_VALID, "diff_mm": DEPTH_DIFF_MM},
        }
        for k in fields:
            h = hists[k]
            total = h.sum()
            valid_h = h.copy()
            valid_h[0] = 0
            share = (lambda count: round(float(count) / total, 4)) if total else (lambda count: None)
            result[k] = {
                # Statistics over valid (> 0) pixels only
                "valid_pixels": _hist_stats(valid_h, scale=1, digits=1),
                "pixel_ratios": {
                    "zero": share(h[0]),
                    # uint16 PNGs cannot hold negative, NaN or inf values
                    "negative": 0.0, "nan": 0.0, "inf": 0.0,
                    "invalid": share(h[0]),
                    "near": share(h[1:DEPTH_NEAR_MM].sum()),
                    "far": share(h[DEPTH_FAR_MM + 1:].sum()),
                },
                "valid_ratio_per_sample": _summary(valid_ratios[k]),
            }
        result["by_sensor"] = {
            sensor: {"mean_mm": round(s[0] / s[1], 1) if s[1] else None,
                     "valid_ratio": round(s[1] / s[2], 4) if s[2] else None}
            for sensor, s in sorted(sensors.items())
        }
        holes, filled, both, diff_sum, changed = (int(x) for x in compare)
        result["raw_vs_filled"] = {
            "raw_hole_ratio": round(holes / (holes + both), 4) if holes + both else None,
            "holes_filled_ratio": round(filled / holes, 4) if holes else None,
            "mean_abs_diff_mm": round(diff_sum / both, 1) if both else None,
            "changed_ratio": round(changed / both, 4) if both else None,
        } if "depth_raw" in fields else "not available"
        result["flagged"] = {k: {"count": len(ids), "examples": ids[:EXAMPLES]}
                             for k, ids in flagged.items()}
        result["runtime_s"] = round(time.perf_counter() - start, 1)
        return result

    def evaluate_labels(self, dataset: str) -> dict:
        """Class and instance statistics, background ratio, rare classes and boxes."""
        start = time.perf_counter()
        out = self.cfg.processed / dataset
        rows = self._subset(self._load_index(dataset))
        classes = json.loads((out / "classes.json").read_text(encoding="utf-8"))
        n_cls = len(classes)

        pixels = np.zeros(n_cls, np.int64)      # pixels per class
        images = np.zeros(n_cls, np.int64)      # images containing the class
        instances = np.zeros(n_cls, np.int64)   # objects per class
        per_image = {"classes": [], "instances": [], "background_ratio": []}
        sizes = {}  # source folder -> (H, W), for the box checks
        flagged = {k: [] for k in ("unreadable", "bad_format", "bad_values", "unlabeled",
                                   "bad_box_2d", "bad_box_3d")}

        flag = self._flagger(dataset, "labels", flagged)

        for r in tqdm(rows, desc=f"Labels {dataset}", unit="sample"):
            maps = {}
            for k in ("semantic", "instance"):
                try:
                    with Image.open(out / r[k]) as img:
                        maps[k] = np.asarray(img)
                except OSError as e:
                    flag("unreadable", r["id"], f"unreadable {k}: {e}")
            sem, inst = maps.get("semantic"), maps.get("instance")
            if sem is None:
                continue
            if sem.ndim != 2 or sem.dtype.kind != "u":
                flag("bad_format", r["id"], f"semantic: {sem.dtype} {sem.shape}")
                continue
            if sem.max() >= n_cls:
                flag("bad_values", r["id"], f"label {sem.max()} >= {n_cls} classes")
                continue

            counts = np.bincount(sem.ravel(), minlength=n_cls)
            pixels += counts
            present = counts > 0
            images += present
            per_image["classes"].append(int(present[1:].sum()))
            per_image["background_ratio"].append(counts[0] / sem.size)
            if counts[0] == sem.size:
                flag("unlabeled", r["id"], "no labelled pixels")
            if "source" in r:
                sizes[r["source"]] = sem.shape

            # An object is one (class, instance id) pair; 0 means none in both maps
            if inst is not None and inst.shape == sem.shape:
                mask = (sem > 0) & (inst > 0)
                pairs = np.unique(sem[mask].astype(np.int64) * 65536 + inst[mask])
                instances += np.bincount(pairs // 65536, minlength=n_cls)
                per_image["instances"].append(len(pairs))

        labelled = int(pixels[1:].sum())
        total = int(pixels.sum())
        per_class = [
            {"id": k, "name": classes[k], "pixels": int(pixels[k]),
             "labelled_ratio": round(int(pixels[k]) / labelled, 6) if labelled else None,
             "images": int(images[k]), "instances": int(instances[k])}
            for k in range(1, n_cls)
        ]
        seen = [c for c in per_class if c["images"] > 0]
        rare = [c["name"] for c in seen
                if c["labelled_ratio"] < RARE_PIXEL_RATIO or c["images"] < RARE_IMAGES]
        by_pixels = sorted(seen, key=lambda c: c["pixels"], reverse=True)
        cum = np.cumsum([c["pixels"] for c in by_pixels]) / labelled if labelled else []

        result = {
            "checked_samples": len(rows),
            "thresholds": {"rare_pixel_ratio": RARE_PIXEL_RATIO, "rare_images": RARE_IMAGES},
            "num_classes": n_cls - 1,
            "class_names": classes,
            "background_ratio": round(int(pixels[0]) / total, 4) if total else None,
            "per_image": {
                "classes": _summary(per_image["classes"]),
                "instances": _summary(per_image["instances"]),
                "background_ratio": _summary(per_image["background_ratio"]),
            },
            "imbalance": {
                "classes_seen": len(seen),
                "classes_never_seen": [c["name"] for c in per_class if c["images"] == 0],
                "rare_classes": rare,
                "top_classes": [{"name": c["name"], "labelled_ratio": c["labelled_ratio"]}
                                for c in by_pixels[:TOP_CLASSES]],
                "max_min_pixel_ratio": round(by_pixels[0]["pixels"] / by_pixels[-1]["pixels"], 1)
                if by_pixels else None,
                "classes_for_90pct_pixels": int(np.searchsorted(cum, 0.9)) + 1 if labelled else None,
            },
            "per_class": per_class,
        }
        if dataset == "sunrgbd":
            result["boxes"] = self._sun_boxes(dataset, rows, sizes, flag)
        else:
            result["boxes"] = "not available"
        # Box issues are per box, so one sample can be listed several times
        result["flagged"] = {k: {"count": len(ids), "examples": list(dict.fromkeys(ids))[:EXAMPLES]}
                             for k, ids in flagged.items()}
        result["runtime_s"] = round(time.perf_counter() - start, 1)
        return result

    def _sun_boxes(self, dataset: str, rows: list[dict], sizes: dict, flag) -> dict:
        """2D and 3D bounding box statistics from the SUN metadata files."""
        meta = self.cfg.raw / "sunrgbd" / "metadata"
        ids = {r["source"]: r["id"] for r in rows}
        result = {}
        for kind, file, var, field in (
            ("2d", "SUNRGBDMeta2DBB_v2.mat", "SUNRGBDMeta2DBB", "groundtruth2DBB"),
            ("3d", "SUNRGBDMeta3DBB_v2.mat", "SUNRGBDMeta", "groundtruth3DBB"),
        ):
            log.info("Reading %s", file)
            mat = scipy.io.loadmat(meta / file, variable_names=[var],
                                   squeeze_me=True, struct_as_record=False)
            per_image, names, dims, bad = [], Counter(), [], 0
            # 2D boxes slightly past the border (a few px) are kept, only counted
            outside, overshoot = 0, 0.0
            for m in np.atleast_1d(mat[var]):
                key = sun_key(m.sequenceName)
                if key not in ids:
                    continue
                boxes = np.atleast_1d(getattr(m, field))
                boxes = [b for b in boxes if hasattr(b, "classname")]
                per_image.append(len(boxes))
                for b in boxes:
                    names[str(b.classname)] += 1
                    if kind == "2d":
                        x, y, w, h = np.asarray(b.gtBb2D, np.float64).ravel()[:4]
                        img_h, img_w = sizes.get(key, (np.inf, np.inf))
                        problem = not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0
                        if not problem:
                            dims.append((w, h, w * h / (img_w * img_h)))
                            past = max(-x, -y, x + w - img_w, y + h - img_h)
                            if past > 1:
                                outside += 1
                                overshoot = max(overshoot, past)
                    else:
                        size = 2 * np.asarray(b.coeffs, np.float64).ravel()
                        centre = np.asarray(b.centroid, np.float64).ravel()
                        problem = (len(size) != 3 or not np.isfinite(size).all()
                                   or (size <= 0).any() or not np.isfinite(centre).all())
                        if not problem:
                            dims.append(tuple(size))
                    if problem:
                        bad += 1
                        flag(f"bad_box_{kind}", ids[key], f"invalid {kind.upper()} box "
                             f"'{b.classname}'")
            dims = np.array(dims) if dims else np.zeros((0, 3))
            labels = (("width_px", "height_px", "area_ratio") if kind == "2d"
                      else ("size_x_m", "size_y_m", "size_z_m"))
            result[kind] = {
                "images": len(per_image),
                "boxes": int(sum(per_image)),
                "per_image": _summary(per_image),
                "invalid": bad,
                **({"outside_image": outside, "max_overshoot_px": round(overshoot, 1)}
                   if kind == "2d" else {}),
                "sizes": {name: _summary(dims[:, i].tolist()) for i, name in enumerate(labels)},
                "distinct_names": len(names),
                "top_names": dict(names.most_common(TOP_CLASSES)),
            }
        return result

    def evaluate_alignment(self, dataset: str) -> dict:
        """Scene and sensor balance, per-sample alignment, duplicates and overlaps."""
        start = time.perf_counter()
        out = self.cfg.processed / dataset
        all_rows = self._load_index(dataset)
        rows = self._subset(all_rows)
        fields = [k for k in PATH_KEYS if k in all_rows[0]] if all_rows else []
        flagged = {k: [] for k in ("unreadable", "size_mismatch", "misaligned",
                                   "duplicate")}

        flag = self._flagger(dataset, "alignment", flagged)

        shifts, scores, hashes, dhashes, splits, ids = Counter(), [], {}, [], [], []
        sensor_dist: dict[str, Counter] = {}
        no_edges = 0
        for r in tqdm(rows, desc=f"Alignment {dataset}", unit="sample"):
            try:
                sizes = {}
                for k in fields:
                    with Image.open(out / r[k]) as img:
                        sizes[k] = img.size
                rgb_bytes = (out / r["rgb"]).read_bytes()
                with Image.open(out / r["rgb"]) as img:
                    gray = img.convert("L")
                    small = np.asarray(gray.resize((HASH_SIZE + 1, HASH_SIZE),
                                                   Image.Resampling.BILINEAR),
                                       np.int16)
                    gray = np.asarray(gray, np.float32)
                with Image.open(out / r["depth"]) as img:
                    depth = np.asarray(img, np.float32)
            except OSError as e:
                flag("unreadable", r["id"], f"unreadable file: {e}")
                continue
            if len(set(sizes.values())) > 1:
                flag("size_mismatch", r["id"], f"resolutions differ: {sizes}")
                continue

            # Exact duplicates by file content, near duplicates by difference hash
            digest = hashlib.sha256(rgb_bytes).hexdigest()
            if digest in hashes:
                flag("duplicate", r["id"], f"same RGB file as {hashes[digest]}")
            else:
                hashes[digest] = r["id"]
            bits = (small[:, 1:] > small[:, :-1]).ravel()
            dhashes.append(np.packbits(bits))
            # val is part of the official train set, so it counts as train here
            splits.append("test" if r["split"] == "test" else "train")
            ids.append(r["id"])

            shift = _best_shift(gray, depth)
            if shift is None:
                no_edges += 1
                continue
            (dy, dx), score0, best = shift
            shifts[(dy, dx)] += 1
            sensor_dist.setdefault(r.get("sensor", "unknown"), Counter())[
                max(abs(dy), abs(dx))] += 1
            scores.append(score0)
            if max(abs(dy), abs(dx)) > SHIFT_FLAG and best > SHIFT_GAIN * score0:
                flag("misaligned", r["id"], f"depth edges match RGB best at shift "
                     f"dy={dy}, dx={dx} px ({best:.2f} vs. {score0:.2f} unshifted)")

        checked = sum(shifts.values())
        distance = Counter()
        for (dy, dx), c in shifts.items():
            distance[max(abs(dy), abs(dx))] += c
        result = {
            "checked_samples": len(rows),
            "thresholds": {"depth_edge": DEPTH_EDGE, "rgb_edge_share": RGB_EDGE_SHARE,
                           "max_shift_px": MAX_SHIFT, "flag_shift_px": SHIFT_FLAG,
                           "flag_gain": SHIFT_GAIN, "near_duplicate_bits": NEAR_DUP_BITS},
            "scenes": _split_table(all_rows, "scene"),
            "sensors": _split_table(all_rows, "sensor"),
            "rgb_depth_alignment": {
                "checked": checked,
                "too_few_depth_edges": no_edges,
                "best_shift_px": {str(d): c for d, c in sorted(distance.items())},
                "unshifted_ratio": round(shifts[(0, 0)] / checked, 4) if checked else None,
                "edge_match_unshifted": _summary(scores),
                "best_shift_px_per_sensor": {
                    s: {str(d): c for d, c in sorted(dist.items())}
                    for s, dist in sorted(sensor_dist.items())},
            },
            "duplicates": {
                "exact_rgb": len(flagged["duplicate"]),
                **_near_duplicates(dhashes, splits, ids),
            },
        }
        if dataset == "sunrgbd":
            result["nyu_overlap"] = self._nyu_in_sun(all_rows)
        result["flagged"] = {k: {"count": len(v), "examples": v[:EXAMPLES]}
                             for k, v in flagged.items()}
        # All checks of this dataset have run: summarise the samples to exclude
        mine = [p for p in self.problems if p["dataset"] == dataset]
        by_check = Counter()
        for check in {(p["id"], p["check"]) for p in mine}:
            by_check[check[1]] += 1
        result["exclude_candidates"] = {"samples": len({p["id"] for p in mine}),
                                        "by_check": dict(by_check)}
        result["runtime_s"] = round(time.perf_counter() - start, 1)
        return result

    def _nyu_in_sun(self, rows: list[dict]) -> dict:
        """SUN RGB-D includes the NYU labelled set; check that the splits agree."""
        sun = {int(r["source"].rsplit("NYU", 1)[1]): r for r in rows
               if "/NYUdata/NYU" in r.get("source", "")}
        result = {"sun_samples_from_nyu": len(sun)}
        if not (self.cfg.processed / "nyu_depth_v2" / "index.jsonl").exists():
            result["split_check"] = "nyu_depth_v2 not prepared"
            return result
        nyu = {int(r["id"].rsplit("_", 1)[1]): r for r in self._load_index("nyu_depth_v2")}
        common = sun.keys() & nyu.keys()
        differ = [sun[i]["id"] for i in sorted(common) if sun[i]["split"] != nyu[i]["split"]]
        result.update({"matched": len(common), "split_differs": len(differ),
                       "split_differs_examples": differ[:EXAMPLES]})
        return result

    def write_reports(self, result: dict, output_dir: Path | None = None) -> None:
        """Write the JSON report, the Markdown summary and problematic_samples.jsonl."""
        out = Path(output_dir) if output_dir else self.cfg.reports
        out.mkdir(parents=True, exist_ok=True)
        _write_text(out / "data_evaluation.json", json.dumps(result, indent=2))
        _write_text(out / "data_evaluation.md", _markdown(result))
        _write_text(out / "problematic_samples.jsonl",
                    "".join(json.dumps(p) + "\n" for p in self.problems))
        log.info("Reports written to %s", out)


def _write_text(path: Path, text: str) -> None:
    """Write via a temp file, so a report is never half-written."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _table(header: list, rows: list[list]) -> list[str]:
    """Markdown table lines."""
    lines = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return lines + [""]


def _pct(value: float | None) -> str:
    """Ratio as a percent string for the Markdown report ("-" when missing)."""
    return "-" if value is None else f"{100 * value:.1f} %"


def _flag_rows(parts: dict) -> list[list]:
    """One row per flagged issue kind with a non-zero count."""
    rows = []
    for part, values in parts.items():
        for kind, v in values.get("flagged", {}).items():
            if v["count"]:
                severity = "error" if kind in ERROR_KINDS else "warning"
                rows.append([part, kind, severity, v["count"], ", ".join(v["examples"][:3])])
    return rows


def _markdown(result: dict) -> str:
    """Human-readable summary of the report; the JSON holds every detail."""
    prog = result["program"]
    lines = ["# Data evaluation", "",
             f"Created {result['created']}, git commit `{prog['git_commit']}`, "
             f"Python {prog['python']}, numpy {prog['numpy']}, Pillow {prog['pillow']}.  ",
             f"Manifest `{prog['manifest']}` SHA-256 `{prog['manifest_sha256']}`.  ",
             f"Samples checked: {result['sample_limit'] or 'all'}. "
             f"Runtime {result['runtime_s']} s. Full details: `data_evaluation.json`; "
             f"flagged samples: `problematic_samples.jsonl`.", ""]
    lines += ["## Summary", ""]
    lines += _table(["dataset", "samples", "train", "val", "test", "flagged samples", "errors",
                     "warnings"],
                    [[name, s["samples"], s["train"], s["val"], s["test"], s["flagged_samples"],
                      s["errors"], s["warnings"]] for name, s in result["summary"].items()])

    for name, parts in result["datasets"].items():
        st, rgb, dep = parts["structure"], parts["rgb"], parts["depth"]
        lab, al = parts["labels"], parts["alignment"]
        lines += [f"## {st['name']} ({name})", "",
                  f"Version {st['version']}. Downloads {st['disk_usage']['downloads']}, "
                  f"processed {st['disk_usage']['processed']} in "
                  f"{st['disk_usage']['processed_files']} files. "
                  f"Train ratio {st['samples']['train_ratio']}.", ""]

        lines += ["### Files", ""]
        lines += _table(["field", "format", "dtype", "resolutions", "missing", "unreadable"],
                        [[k, ", ".join(v["format"]), ", ".join(v["dtype"]),
                          ", ".join(f"{r} ({c})" for r, c in v["resolution"].items()),
                          st["missing_files"].get(k, 0), st["unreadable_files"].get(k, 0)]
                         for k, v in st["files"].items()])
        issues = st["index_issues"]
        lines += [f"Index: {issues['duplicate_ids']} duplicate ids, "
                  f"{issues['duplicate_paths']} duplicate paths, "
                  f"{issues['unknown_split']} unknown splits; "
                  f"{st['incomplete_samples']} incomplete samples.", ""]

        lines += ["### RGB (0-1 scale)", ""]
        lines += _table(["channel", "mean", "std", "min", "p1", "median", "p99", "max"],
                        [[c, v["mean"], v["std"], v["min"], v["percentiles"]["1"],
                          v["median"], v["percentiles"]["99"], v["max"]]
                         for c, v in rgb["channels"].items()])

        lines += [f"### Depth ({dep['unit']}, valid pixels)", ""]
        rows = []
        for field in ("depth", "depth_raw"):
            if field not in dep:
                continue
            v, r = dep[field]["valid_pixels"], dep[field]["pixel_ratios"]
            rows.append([field, v["min"], v["percentiles"]["1"], v["median"], v["mean"],
                         v["std"], v["percentiles"]["99"], v["max"], _pct(r["invalid"]),
                         _pct(dep[field]["valid_ratio_per_sample"]["mean"])])
        lines += _table(["field", "min", "p1", "median", "mean", "std", "p99", "max",
                         "invalid pixels", "valid per sample (mean)"], rows)

        lines += ["### Labels", ""]
        imb = lab["imbalance"]
        lines += [f"{lab['num_classes']} classes ({imb['classes_seen']} seen), "
                  f"unlabelled pixels {_pct(lab['background_ratio'])}, "
                  f"{lab['per_image']['classes']['mean']:.1f} classes and "
                  f"{lab['per_image']['instances']['mean']:.1f} instances per image (mean). "
                  f"{imb['classes_for_90pct_pixels']} classes cover 90 % of labelled pixels; "
                  f"{len(imb['rare_classes'])} rare classes.", ""]
        lines += _table(["class", "share of labelled pixels"],
                        [[c["name"], _pct(c["labelled_ratio"])] for c in imb["top_classes"]])
        if isinstance(lab["boxes"], dict):
            lines += _table(["boxes", "images", "boxes", "per image (mean)", "invalid",
                             "distinct names"],
                            [[k.upper(), b["images"], b["boxes"],
                              b["per_image"].get("mean", "-"), b["invalid"],
                              b["distinct_names"]] for k, b in lab["boxes"].items()])

        lines += ["### Consistency", ""]
        for key in ("sensors", "scenes"):
            tab = al[key]
            lines += _table([key[:-1], "train", "val", "test"],
                            [[v, c["train"], c["val"], c["test"]] for v, c in tab["counts"].items()])
            if tab["train_only"] or tab["test_only"]:
                lines += [f"Only in train: {', '.join(tab['train_only']) or '-'}. "
                          f"Only in test: {', '.join(tab['test_only']) or '-'}.", ""]
        shift = al["rgb_depth_alignment"]
        per_sensor = shift["best_shift_px_per_sensor"]
        dists = sorted({d for v in per_sensor.values() for d in v}, key=int)
        lines += ["Best RGB-depth shift (px), samples per sensor:", ""]
        lines += _table(["sensor"] + dists,
                        [[s] + [v.get(d, 0) for d in dists] for s, v in per_sensor.items()])
        dup = al["duplicates"]
        lines += [f"Duplicates: {dup['exact_rgb']} exact RGB copies; near duplicates "
                  f"{dup['near_pairs_within_train']} within train, "
                  f"{dup['near_pairs_within_test']} within test, "
                  f"{dup['near_pairs_train_test']} across train/test.", ""]
        if "nyu_overlap" in al:
            ov = al["nyu_overlap"]
            lines += [f"Overlap with NYU Depth V2: {ov['sun_samples_from_nyu']} samples, "
                      f"split differs for {ov.get('split_differs', '-')}.", ""]

        lines += ["### Flagged samples", ""]
        flags = _flag_rows(parts)
        lines += (_table(["check", "issue", "severity", "samples", "examples"], flags)
                  if flags else ["None.", ""])
    return "\n".join(lines)
