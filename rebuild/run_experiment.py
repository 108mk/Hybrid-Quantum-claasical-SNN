#!/usr/bin/env python3
"""Run the experiment: one (dataset, seed) pair per task, results as CSV.

For every dataset and seed:
  1. train the spiking network on 5,000 training images of the dataset's five classes;
  2. freeze its spiking layer and train each head on the same images;
  3. test the network and every head on the official test images of those
     classes, clean and under the 71 noise conditions of the 2023 notebooks.

The runs that produced rebuild/results:
    python rebuild/run_experiment.py --jobs 4
    python rebuild/run_experiment.py --jobs 4 --head-epochs 200 --out rebuild/results/raw_long --datasets mnist
    python rebuild/run_experiment.py --jobs 4 --head-epochs 200 --out rebuild/results/raw_long \
        --runs fashionmnist:6 kmnist:3
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from qsnn import data, heads, train  # noqa: E402


def run_task(task: tuple[str, int, str, str, dict]) -> str:
    dataset, seed, data_dir, out_dir, overrides = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = train.Config(**overrides)
    started = time.time()

    arrays = data.load(dataset, data_dir)
    run_seed = train.derive_seed(seed, data.DATASETS.index(dataset))
    rng = np.random.default_rng(train.derive_seed(run_seed, 0))

    classes = data.TASK_CLASSES[dataset]
    train_x, train_y = data.select_classes(arrays["train_x"], arrays["train_y"], classes)
    train_x, train_y = data.subsample(train_x, train_y, cfg.n_train, rng)
    test_x, test_y = data.select_classes(arrays["test_x"], arrays["test_y"], classes)

    backbone, curve = train.pretrain_backbone(train_x, train_y, len(classes), cfg, run_seed)
    curves = [{"model": heads.SNN, **row} for row in curve]

    trained = {}
    for name in heads.HEADS:
        trained[name], curve = train.train_head(name, backbone, train_x, train_y, cfg, run_seed)
        curves.extend({"model": name, **row} for row in curve)

    rows = train.evaluate(backbone, trained, test_x, test_y, cfg, run_seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset}_seed{seed}"
    with open(out / f"{stem}_accuracy.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["dataset", "seed", "model", "noise", "level", "accuracy", "n_test"],
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({"dataset": dataset, "seed": seed, **row,
                             "accuracy": f"{row['accuracy']:.6f}", "level": f"{row['level']:g}"})
    with open(out / f"{stem}_training.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["dataset", "seed", "model", "epoch", "loss", "accuracy"],
                                lineterminator="\n")
        writer.writeheader()
        for row in curves:
            writer.writerow({"dataset": dataset, "seed": seed, **row,
                             "loss": f"{row['loss']:.6f}", "accuracy": f"{row['accuracy']:.6f}"})
    meta = {
        "dataset": dataset, "seed": seed, "classes": list(classes), "config": cfg.as_dict(),
        "n_train": int(len(train_x)), "n_test": int(len(test_x)),
        "seconds": round(time.time() - started),
    }
    with open(out / f"{stem}_meta.json", "w") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return f"{stem}: done in {time.time() - started:.0f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(data.DATASETS), choices=data.DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--runs", nargs="+", metavar="DATASET:SEED",
                        help="run only these pairs, e.g. mnist:3 kmnist:3 (overrides --datasets and --seeds)")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="download and cache directory")
    parser.add_argument("--out", default=str(HERE / "results" / "raw"))
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes (one thread each)")
    parser.add_argument("--backbone-epochs", type=int)
    parser.add_argument("--head-epochs", type=int)
    args = parser.parse_args()

    overrides = {}
    if args.backbone_epochs is not None:
        overrides["backbone_epochs"] = args.backbone_epochs
    if args.head_epochs is not None:
        overrides["head_epochs"] = args.head_epochs

    if args.runs:
        pairs = [(name, int(seed)) for name, seed in (run.split(":") for run in args.runs)]
        unknown = sorted({name for name, _ in pairs} - set(data.DATASETS))
        if unknown:
            parser.error(f"unknown dataset in --runs: {', '.join(unknown)}")
    else:
        pairs = [(name, seed) for name in args.datasets for seed in args.seeds]

    for name in dict.fromkeys(name for name, _ in pairs):      # download once, before any worker starts
        data.load(name, args.data_dir)

    tasks = [(name, seed, args.data_dir, args.out, overrides) for name, seed in pairs]
    if args.jobs > 1:
        with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
            for message in pool.imap_unordered(run_task, tasks):
                print(message, flush=True)
    else:
        for task in tasks:
            print(run_task(task), flush=True)


if __name__ == "__main__":
    main()
