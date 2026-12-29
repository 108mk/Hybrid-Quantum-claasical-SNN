#!/usr/bin/env python3
"""Turn rebuild/results/raw into summary tables, two figures and RESULTS.md.

Every number in RESULTS.md is computed here from the per-run CSV files; nothing
is typed by hand. The result sections of the two README files (between the
"results:start" and "results:end" markers) are rewritten from the same numbers.

    python rebuild/make_report.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from qsnn import data, heads, noise  # noqa: E402

DATASET_NAMES = {"mnist": "MNIST", "fashionmnist": "Fashion-MNIST", "kmnist": "Kuzushiji-MNIST",
                 "cifar10": "CIFAR-10 (grey, 28 px)", "imagenette": "Imagenette (grey, 28 px)"}
GROUP_NAMES = {"clean": "no noise", "snp": "salt and pepper", "gauss": "Gaussian",
               "rayleigh": "Rayleigh", "uniform": "uniform", "perlin": "Perlin"}
MODELS = list(heads.MODELS)                       # snn, classical, quantum_2023, quantum_declared, quantum_mari
QUANTUM = [m for m in MODELS if m.startswith("quantum")]
REFERENCE = "classical"

# Chart colours: three categorical slots for the quantum heads (validated for
# all-pairs separation), a neutral for the classical reference, grey chrome.
SERIES = {
    "quantum_2023": {"color": "#257de0", "marker": "o", "label": "quantum, 2023 circuit"},
    "quantum_declared": {"color": "#f47230", "marker": "s", "label": "quantum, 45 weights in use"},
    "quantum_mari": {"color": "#00b894", "marker": "D", "label": "quantum, Mari et al."},
    "classical": {"color": "#666666", "marker": "^", "label": "classical head"},
    "snn": {"color": "#a3a3a3", "marker": "v", "label": "spiking network's own classifier"},
}
ROW_LABELS = {"snn": "snn", "classical": "classical", "quantum_2023": "quantum_2023",
              "quantum_declared": "quantum_declared", "quantum_mari": "quantum_mari"}
GAP = 5.0   # percentage points; a run counts as "well below" the classical head beyond this
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_raw(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    accuracy = pd.concat([pd.read_csv(p) for p in sorted(raw.glob("*_accuracy.csv"))], ignore_index=True)
    training = pd.concat([pd.read_csv(p) for p in sorted(raw.glob("*_training.csv"))], ignore_index=True)
    meta = [json.loads(p.read_text()) for p in sorted(raw.glob("*_meta.json"))]
    return accuracy, training, meta


def per_seed_group_means(accuracy: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (%) per dataset, seed, model and noise family, averaged over the family's levels."""
    grouped = accuracy.groupby(["dataset", "seed", "model", "noise"], as_index=False)["accuracy"].mean()
    grouped["accuracy"] *= 100
    return grouped


def mean_sd_table(groups: pd.DataFrame) -> pd.DataFrame:
    table = groups.groupby(["dataset", "noise", "model"])["accuracy"].agg(["mean", "std", "count"]).reset_index()
    return table.rename(columns={"std": "sd", "count": "n_seeds"})


def clean_spread(groups: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per dataset and model, the spread of clean accuracy over seeds, and how many runs fall well below the reference."""
    clean = groups[groups.noise == "clean"].pivot_table(index=["dataset", "seed"], columns="model", values="accuracy")
    rows = []
    for dataset, part in clean.groupby(level="dataset"):
        for model in MODELS:
            values = part[model]
            rows.append({"dataset": dataset, "model": model, "mean": values.mean(), "sd": values.std(ddof=1),
                         "median": values.median(), "min": values.min(), "max": values.max(),
                         "runs_well_below_reference": int((part[reference] - values > GAP).sum()),
                         "n_seeds": len(values)})
    return pd.DataFrame(rows)


def paired_differences(groups: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Mean of (model - reference) over seeds, in percentage points, with a 95% t interval."""
    wide = groups.pivot_table(index=["dataset", "noise", "seed"], columns="model", values="accuracy")
    rows = []
    for model in MODELS:
        if model == reference:
            continue
        diff = (wide[model] - wide[reference]).rename("diff").reset_index()
        for (dataset, kind), part in diff.groupby(["dataset", "noise"]):
            rows.append(_interval_row(part["diff"].to_numpy(), dataset=dataset, noise=kind, model=model, reference=reference))
    return pd.DataFrame(rows)


def _interval_row(values: np.ndarray, **labels) -> dict:
    n = len(values)
    mean = float(values.mean())
    half = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {**labels, "mean_diff": mean, "ci_low": mean - half, "ci_high": mean + half, "n_seeds": n}


def pooled_differences(accuracy: pd.DataFrame, reference: str) -> pd.DataFrame:
    """One difference per seed: the mean over all datasets and all 72 conditions."""
    wide = accuracy.pivot_table(index=["dataset", "seed", "noise", "level"], columns="model", values="accuracy") * 100
    rows = []
    for model in MODELS:
        if model == reference:
            continue
        per_seed = (wide[model] - wide[reference]).groupby("seed").mean().to_numpy()
        rows.append({**_interval_row(per_seed, model=model, reference=reference),
                     "seeds_above_zero": int((per_seed > 0).sum())})
    return pd.DataFrame(rows)


def longer_training(raw_long: Path, accuracy: pd.DataFrame, training: pd.DataFrame) -> dict | None:
    """Compare the runs repeated with more head epochs (results/raw_long) with the main runs."""
    if not raw_long.is_dir() or not list(raw_long.glob("*_accuracy.csv")):
        return None
    long_accuracy, long_training, long_meta = load_raw(raw_long)
    epochs_long = {m["config"]["head_epochs"] for m in long_meta}
    epochs_main = int(training[training.model == REFERENCE].epoch.max())
    keys = ["dataset", "seed", "model"]
    heads_only = list(heads.HEADS)

    def clean(frame):
        part = frame[(frame.noise == "clean") & frame.model.isin(heads_only)]
        return part.set_index(keys).accuracy * 100

    def last_loss(frame):
        part = frame[frame.model.isin(heads_only)]
        part = part[part.epoch == part.groupby(keys).epoch.transform("max")]
        return part.set_index(keys).loss

    table = pd.DataFrame({"accuracy_long": clean(long_accuracy), "loss_long": last_loss(long_training)})
    table = table.join(clean(accuracy).rename("accuracy_main")).join(last_loss(training).rename("loss_main")).reset_index()

    # the long run repeats the main run exactly up to the main run's last epoch
    merged = long_training[long_training.epoch <= epochs_main].merge(
        training, on=keys + ["epoch"], suffixes=("_long", "_main"))
    same_start = bool(len(merged) and (merged.loss_long == merged.loss_main).all()
                      and (merged.accuracy_long == merged.accuracy_main).all())

    # the rule the first set of repeated runs was chosen by: some quantum head more than GAP below the
    # reference on the clean test set after the main run
    all_main = accuracy[accuracy.noise == "clean"].pivot_table(index=["dataset", "seed"], columns="model",
                                                               values="accuracy") * 100
    by_rule = {run for run in all_main.index if (all_main.loc[run, REFERENCE] - all_main.loc[run, QUANTUM] > GAP).any()}
    order = lambda run: (data.DATASETS.index(run[0]), run[1])   # noqa: E731
    runs = {(m["dataset"], m["seed"]) for m in long_meta}
    stalled_runs = sorted(runs & by_rule, key=order)

    # the heads that had stalled, before and after
    wide_main = table.pivot_table(index=["dataset", "seed"], columns="model", values="accuracy_main")
    wide_long = table.pivot_table(index=["dataset", "seed"], columns="model", values="accuracy_long")
    gaps_main, gaps_long = [], []
    for model in QUANTUM:
        for run in stalled_runs:
            gap = wide_main.loc[run, REFERENCE] - wide_main.loc[run, model]
            if gap > GAP:
                gaps_main.append(gap)
                gaps_long.append(wide_long.loc[run, REFERENCE] - wide_long.loc[run, model])

    # datasets for which every seed of the main run was repeated: a full comparison at both lengths
    complete = []
    for dataset in data.DATASETS:
        seeds_main = set(accuracy[accuracy.dataset == dataset].seed)
        if seeds_main and seeds_main == {seed for name, seed in runs if name == dataset}:
            part_long = long_accuracy[long_accuracy.dataset == dataset]
            part_main = accuracy[accuracy.dataset == dataset]
            groups_long, groups_main = per_seed_group_means(part_long), per_seed_group_means(part_main)
            complete.append({
                "dataset": dataset, "n_seeds": len(seeds_main),
                "table_long": mean_sd_table(groups_long), "table_main": mean_sd_table(groups_main),
                "diffs_long": paired_differences(groups_long, REFERENCE), "diffs_main": paired_differences(groups_main, REFERENCE),
                "pooled_long": pooled_differences(part_long, REFERENCE), "pooled_main": pooled_differences(part_main, REFERENCE),
            })
    others = runs - by_rule
    return {"table": table, "epochs_long": sorted(epochs_long), "epochs_main": epochs_main, "same_start": same_start,
            "runs": sorted(runs, key=order), "stalled_runs": stalled_runs, "covers_rule": by_rule <= runs,
            "below_main": len(gaps_main), "below_long": int(sum(gap > GAP for gap in gaps_long)),
            "median_gap_main": float(np.median(gaps_main)) if gaps_main else float("nan"),
            "median_gap_long": float(np.median(gaps_long)) if gaps_long else float("nan"),
            "complete": complete,
            "others_explained": bool(others) and all(name in {c["dataset"] for c in complete} for name, _ in others),
            "others": sorted(others, key=order)}


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_runs(groups: pd.DataFrame, datasets: list[str], path: Path, n_seeds: int) -> None:
    """Clean test accuracy of every run: one dot per seed, one row per model, one panel per dataset."""
    clean = groups[groups.noise == "clean"]
    width, height = 2.25 * len(datasets) + 1.9, 3.9
    fig, axes = plt.subplots(1, len(datasets), figsize=(width, height), sharey=True)
    axes = np.atleast_1d(axes)
    seeds = sorted(clean.seed.unique())
    lanes = np.linspace(-0.3, 0.3, len(seeds)) if len(seeds) > 1 else np.zeros(1)
    for ax, dataset in zip(axes, datasets):
        _style(ax)
        ax.grid(axis="y", visible=False)
        for row, model in enumerate(MODELS):
            part = clean[(clean.dataset == dataset) & (clean.model == model)].set_index("seed").reindex(seeds)
            look = SERIES[model]
            ax.plot(part.accuracy, row + lanes, "o", color=look["color"], markersize=6.2,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3, clip_on=False)
            median = part.accuracy.median()
            ax.plot([median, median], [row - 0.44, row + 0.44], color=INK, linewidth=1.3, zorder=2,
                    solid_capstyle="round")
        for boundary in np.arange(0.5, len(MODELS) - 0.5):
            ax.axhline(boundary, color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_yticks(range(len(MODELS)), [ROW_LABELS[m] for m in MODELS])
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.margins(x=0.08)
    axes[0].tick_params(axis="y", labelsize=10, colors=INK)
    left, right = 1.55 / width, 1 - 0.2 / width
    fig.subplots_adjust(left=left, right=right, top=1 - 0.85 / height, bottom=1.0 / height, wspace=0.12)
    fig.text((left + right) / 2, 0.52 / height, "test accuracy without noise (%); each panel has its own scale",
             fontsize=10, color=INK_2, ha="center")
    fig.text(0.15 / width, 1 - 0.3 / height, "Every run: test accuracy without noise", ha="left", fontsize=13,
             color=INK, fontweight="bold")
    fig.text(0.15 / width, 0.12 / height,
             f"One dot per seed ({n_seeds} seeds); a seed keeps its height within a row across panels and models. "
             "Vertical bar: median.", fontsize=9, color=INK_2, ha="left")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_differences(diffs: pd.DataFrame, datasets: list[str], path: Path, n_seeds: int) -> None:
    order = list(GROUP_NAMES)
    width, height = 2.25 * len(datasets) + 1.9, 5.0
    fig, axes = plt.subplots(1, len(datasets), figsize=(width, height), sharey=True)
    axes = np.atleast_1d(axes)
    offsets = np.linspace(0.24, -0.24, len(QUANTUM))
    for ax, dataset in zip(axes, datasets):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=INK_2, linewidth=1.0, zorder=1)
        for offset, model in zip(offsets, QUANTUM):
            part = diffs[(diffs.dataset == dataset) & (diffs.model == model)].set_index("noise").loc[order]
            y = np.arange(len(order)) + offset
            look = SERIES[model]
            ax.hlines(y, part.ci_low, part.ci_high, color=look["color"], linewidth=2, zorder=2, capstyle="round")
            ax.plot(part.mean_diff, y, look["marker"], color=look["color"], markersize=7.5,
                    markeredgecolor="white", markeredgewidth=1.4, zorder=3, label=look["label"])
        ax.set_title(DATASET_NAMES[dataset], fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_yticks(range(len(order)), [GROUP_NAMES[g] for g in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.margins(x=0.08)
        for boundary in np.arange(0.5, len(order) - 0.5):
            ax.axhline(boundary, color=GRID, linewidth=0.8, zorder=0)
    axes[0].tick_params(axis="y", labelsize=10, colors=INK)
    left = 1.55 / width
    fig.subplots_adjust(left=left, right=1 - 0.15 / width, top=1 - 1.15 / height, bottom=1.15 / height, wspace=0.08)
    fig.text((left + 1 - 0.15 / width) / 2, 0.62 / height,
             "accuracy of the quantum head minus accuracy of the classical head (percentage points); "
             "each panel has its own scale",
             fontsize=10, color=INK_2, ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.1 / width, 1 - 0.42 / height), ncol=3,
               frameon=False, fontsize=10, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    fig.text(0.15 / width, 1 - 0.3 / height, "Quantum heads against a classical head of the same shape",
             ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.15 / width, 0.15 / height,
             f"Marker: mean over {n_seeds} seeds of the paired difference, averaged over a family's noise levels. "
             "Bar: 95% confidence interval. Right of zero favours the quantum head.",
             fontsize=9, color=INK_2, ha="left")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_curves(accuracy: pd.DataFrame, datasets: list[str], path: Path, n_seeds: int) -> None:
    kinds = list(noise.NOISE_LEVELS)
    shown = ["classical"] + QUANTUM
    mean = accuracy.groupby(["dataset", "model", "noise", "level"], as_index=False)["accuracy"].mean()
    mean["accuracy"] *= 100
    width, height = 2.45 * len(kinds) + 0.6, 2.05 * len(datasets) + 1.9
    fig, axes = plt.subplots(len(datasets), len(kinds), figsize=(width, height), sharey="row", squeeze=False)
    for row, dataset in enumerate(datasets):
        for col, kind in enumerate(kinds):
            ax = axes[row, col]
            _style(ax)
            for model in shown:
                part = mean[(mean.dataset == dataset) & (mean.model == model) & (mean.noise == kind)].sort_values("level")
                look = SERIES[model]
                x = np.arange(len(part)) if kind == "perlin" else part.level
                ax.plot(x, part.accuracy, color=look["color"], linewidth=1.8, marker=look["marker"], markersize=4.2,
                        markeredgecolor="white", markeredgewidth=0.6, label=look["label"],
                        zorder=3 if model != "classical" else 2, solid_capstyle="round")
            if kind == "perlin":
                ax.set_xticks(range(3), ["1", "7", "14"])
                ax.set_xlim(-0.4, 2.4)
            else:
                ax.set_xscale("log")
                ax.set_xticks([0.01, 0.1, 1.0] if kind != "snp" else [0.01, 0.1, 0.5],
                              ["0.01", "0.1", "1"] if kind != "snp" else ["0.01", "0.1", "0.5"])
                ax.minorticks_off()
            if row == 0:
                unit = {"snp": "probability p", "gauss": "variance", "rayleigh": "scale",
                        "uniform": "upper end", "perlin": "cells per side"}[kind]
                ax.set_title(f"{GROUP_NAMES[kind]}\n({unit})", fontsize=10, color=INK, pad=6)
            if col == 0:
                ax.set_ylabel(f"{DATASET_NAMES[dataset]}\naccuracy (%)", fontsize=9.5, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.1 / width, 1 - 0.42 / height), ncol=4,
               frameon=False, fontsize=10, labelcolor=INK, columnspacing=1.6)
    fig.text(0.15 / width, 1 - 0.3 / height, "Test accuracy against noise level", ha="left", fontsize=13,
             color=INK, fontweight="bold")
    fig.text(0.15 / width, 0.12 / height, f"Mean over {n_seeds} seeds. Noise is added at test time only. "
             "The 'snn' model and the spread over seeds are in the tables of RESULTS.md.",
             fontsize=9, color=INK_2, ha="left")
    fig.subplots_adjust(left=1.2 / width, right=1 - 0.1 / width, top=1 - 1.45 / height, bottom=0.6 / height,
                        wspace=0.07, hspace=0.3)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# RESULTS.md
# ---------------------------------------------------------------------------

def _pm(mean: float, sd: float) -> str:
    return f"{mean:.1f} ± {sd:.1f}"


def _signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "−")


def _interval(row) -> str:
    text = f"{_signed(row.mean_diff)} [{_signed(row.ci_low)}, {_signed(row.ci_high)}]"
    return f"**{text}**" if row.ci_low > 0 or row.ci_high < 0 else text


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_results(out: Path, accuracy, training, meta, table, diffs, diffs_snn, pooled, spread, longer, datasets,
                  n_seeds) -> None:
    cfg = meta[0]["config"]
    lines = [
        "# Results of the 2026 rebuild",
        "",
        "Generated by `rebuild/make_report.py` from the per-run files in `rebuild/results/raw/`. "
        "Do not edit by hand; rerun the script.",
        "",
        "## What was run",
        "",
        f"- {len(datasets)} datasets × {n_seeds} seeds = {len(meta)} runs; each run trains one spiking network and "
        f"{len(heads.HEADS)} heads and tests all {len(MODELS)} models on {len(noise.conditions())} conditions "
        f"(the clean test set and {len(noise.conditions()) - 1} noise settings).",
        f"- Training: {cfg['n_train']} images of five classes, batch {cfg['batch_size']}, Adam (learning rate {cfg['lr']}); "
        f"{cfg['backbone_epochs']} epochs for the spiking network, {cfg['head_epochs']} epochs for each head on the frozen "
        f"spiking layer. Images are presented for {cfg['n_steps']} time steps of {cfg['dt']} s.",
        "- Test: the official test images of the same five classes; noise is added at test time only.",
        "- Accuracies are percentages, mean ± standard deviation over seeds. Differences are in percentage points, "
        "paired within a seed (same spiking network, same noisy inputs, same spikes), with a 95% Student-t interval "
        "over seeds. Bold marks an interval that excludes zero.",
        "",
        "| Dataset | Classes | Training images | Test images |",
        "| --- | --- | --- | --- |",
    ]
    for dataset in datasets:
        first = next(m for m in meta if m["dataset"] == dataset)
        classes = first["classes"]
        lines.append(f"| {DATASET_NAMES[dataset]} | {classes[0]}–{classes[-1]} | {first['n_train']:,} | {first['n_test']:,} |")

    lines += ["", "## Models", "", _md_table(
        ["Model", "Parameters after the spiking layer that can change the output", "What it is"],
        [[f"`{name}`", str(count), text] for name, (count, text) in heads.MODELS.items()]), ""]

    lines += ["## Accuracy without noise", "", _md_table(
        ["Dataset"] + [f"`{m}`" for m in MODELS],
        [[DATASET_NAMES[d]] + [_pm(*table[(table.dataset == d) & (table.noise == "clean") & (table.model == m)][["mean", "sd"]].iloc[0])
                               for m in MODELS] for d in datasets]), ""]

    lines += [
        "### Every run", "",
        "![Every run](figures/clean_accuracy_per_run.png)", "",
        f"Spread over the {n_seeds} seeds. The last column counts the runs in which the model was more than "
        f"{GAP:g} points below the `{REFERENCE}` head trained on the same spiking network.", "",
        _md_table(["Dataset", "Model", "Median", "Lowest", "Highest", f"Runs more than {GAP:g} points below `{REFERENCE}`"],
                  [[DATASET_NAMES[r.dataset], f"`{r.model}`", f"{r['median']:.1f}", f"{r['min']:.1f}", f"{r['max']:.1f}",
                    "" if r.model == REFERENCE else f"{r.runs_well_below_reference} of {r.n_seeds}"]
                   for d in datasets for _, r in spread[spread.dataset == d].iterrows()]), "",
    ]
    lines += ["## Accuracy under noise, averaged over each family's levels", ""]
    for dataset in datasets:
        lines += [f"**{DATASET_NAMES[dataset]}**", "", _md_table(
            ["Noise"] + [f"`{m}`" for m in MODELS],
            [[GROUP_NAMES[g]] + [_pm(*table[(table.dataset == dataset) & (table.noise == g) & (table.model == m)][["mean", "sd"]].iloc[0])
                                 for m in MODELS] for g in GROUP_NAMES if g != "clean"]), ""]

    def difference_section(title: str, frame: pd.DataFrame, models: list[str]) -> list[str]:
        block = [title, ""]
        for dataset in datasets:
            rows = []
            for group in GROUP_NAMES:
                cells = [_interval(frame[(frame.dataset == dataset) & (frame.noise == group) & (frame.model == m)].iloc[0])
                         for m in models]
                rows.append([GROUP_NAMES[group]] + cells)
            block += [f"**{DATASET_NAMES[dataset]}**", "", _md_table(["Noise"] + [f"`{m}`" for m in models], rows), ""]
        return block

    lines += difference_section("## Quantum heads minus the classical head (`classical`)", diffs, QUANTUM)
    lines += ["![Paired differences](figures/differences_vs_classical.png)", ""]

    cells = diffs[diffs.model.isin(QUANTUM)]
    summary_rows = []
    for model in QUANTUM:
        part = cells[cells.model == model]
        pooled_row = pooled[pooled.model == model].iloc[0]
        summary_rows.append([f"`{model}`", str(len(part)), str(int((part.ci_low > 0).sum())),
                             str(int((part.ci_high < 0).sum())), _interval(pooled_row),
                             f"{pooled_row.seeds_above_zero} of {pooled_row.n_seeds}"])
    lines += [
        "### Summary of the comparison with `classical`", "",
        f"Each quantum head is compared in {len(datasets)} datasets × {len(GROUP_NAMES)} noise groups = "
        f"{len(datasets) * len(GROUP_NAMES)} cells. The last column pools everything: for each seed, the mean "
        f"difference over all datasets and all {len(noise.conditions())} conditions, then the interval over seeds.", "",
        _md_table(["Model", "Cells", "Interval above zero (quantum better)", "Interval below zero (quantum worse)",
                   "Pooled difference [95% CI]", "Seeds with pooled difference above zero"], summary_rows), "",
        f"With {len(cells)} intervals at the 95% level, about {0.05 * len(cells):.0f} would exclude zero by chance alone "
        "if there were no difference anywhere; the intervals are not corrected for this.", "",
    ]

    lines += difference_section("## Every head minus the spiking network's own classifier (`snn`)", diffs_snn,
                                [m for m in MODELS if m != "snn"])
    lines += ["## Accuracy against noise level", "", "![Accuracy against noise level](figures/accuracy_vs_noise.png)", ""]

    final = training[training.epoch == training.groupby(["dataset", "seed", "model"]).epoch.transform("max")]
    earlier = training.merge(final[["dataset", "seed", "model", "epoch"]].assign(epoch=lambda f: f.epoch - 5),
                             on=["dataset", "seed", "model", "epoch"])
    change = (final.set_index(["dataset", "seed", "model"]).loss - earlier.set_index(["dataset", "seed", "model"]).loss)
    last = final.groupby(["dataset", "model"])[["loss", "accuracy"]].mean()
    drift = change.groupby(["dataset", "model"]).mean()
    rows = []
    for dataset in datasets:
        for model in MODELS:
            rows.append([DATASET_NAMES[dataset], f"`{model}`", f"{last.loc[(dataset, model), 'loss']:.3f}",
                         f"{100 * last.loc[(dataset, model), 'accuracy']:.1f}",
                         _signed(drift.loc[(dataset, model)]) if abs(drift.loc[(dataset, model)]) >= 0.005 else "0.00"])
    lines += [
        "## Training at the last epoch", "",
        "Mean over seeds. The last column is the change in training loss over the final five epochs; values near "
        "zero mean training had levelled off.", "",
        _md_table(["Dataset", "Model", "Training loss", "Training accuracy (%)", "Loss change, last 5 epochs"], rows), "",
    ]

    if longer is not None:
        lines += longer_section(longer)

    env = json.loads((out / "environment.json").read_text())
    lines += ["## Environment", "", ", ".join(f"{key} {value}" for key, value in env.items()) + ".", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))


def _run_list(runs) -> str:
    return ", ".join(f"{DATASET_NAMES[d]} seed {k}" for d, k in runs)


def longer_section(longer: dict) -> list[str]:
    """The RESULTS.md section on the runs repeated with more head epochs."""
    short, long_ = longer["epochs_main"], " and ".join(str(e) for e in longer["epochs_long"])
    lines = [
        "## Longer training of the heads", "",
        f"{len(longer['runs'])} runs were repeated with {long_} head epochs instead of {short} (`results/raw_long/`). "
        "Everything else is unchanged. "
        + (f"The first {short} epochs of every repeated run reproduce the main run exactly, so the longer run is the "
           "same training continued." if longer["same_start"] else
           f"The first {short} epochs of the repeated runs do not reproduce the main runs exactly."), "",
        "The repeated runs are:", "",
    ]
    if longer["stalled_runs"]:
        which = "every run" if longer["covers_rule"] else "runs"
        lines.append(f"- {which} in which a quantum head was more than {GAP:g} points below the `{REFERENCE}` head on the "
                     f"clean test set after {short} epochs ({len(longer['stalled_runs'])} runs: {_run_list(longer['stalled_runs'])});")
    if longer["others"]:
        if longer["others_explained"]:
            names = " and ".join(DATASET_NAMES[c["dataset"]] for c in longer["complete"])
            lines.append(f"- the other seeds of {names}, so that every seed of {names} exists at both training lengths.")
        else:
            lines.append(f"- {_run_list(longer['others'])}.")
    lines.append("")

    if longer["stalled_runs"]:
        table = longer["table"]
        lines += [
            "### Runs in which a quantum head had stalled", "",
            _md_table(
                ["Dataset", "Seed", "Model", f"Test accuracy, {short} epochs", f"Test accuracy, {long_} epochs",
                 f"Training loss, {short} epochs", f"Training loss, {long_} epochs"],
                [[DATASET_NAMES[r.dataset], str(r.seed), f"`{r.model}`", f"{r.accuracy_main:.1f}", f"{r.accuracy_long:.1f}",
                  f"{r.loss_main:.3f}", f"{r.loss_long:.3f}"]
                 for d, k in longer["stalled_runs"] for m in heads.HEADS
                 for _, r in table[(table.dataset == d) & (table.seed == k) & (table.model == m)].iterrows()]), "",
            f"Test accuracy is on the clean test set. {longer['below_main']} quantum heads were more than {GAP:g} points "
            f"below `{REFERENCE}` after {short} epochs; after {long_} epochs {longer['below_long']} of them still "
            f"{'was' if longer['below_long'] == 1 else 'were'}. The median gap of the {longer['below_main']} fell from "
            f"{longer['median_gap_main']:.1f} to {longer['median_gap_long']:.1f} points.", "",
        ]

    for part in longer["complete"]:
        name = DATASET_NAMES[part["dataset"]]

        def cell(frame, model, noise=None):
            rows = frame[frame.model == model] if noise is None else frame[(frame.model == model) & (frame.noise == noise)]
            return _interval(rows.iloc[0])

        def accuracy_cell(frame, model):
            row = frame[(frame.noise == "clean") & (frame.model == model)].iloc[0]
            return _pm(row["mean"], row["sd"])

        header = ["Noise"] + [f"`{m}`, {e} epochs" for m in QUANTUM for e in (short, long_)]
        rows = [[GROUP_NAMES[g]] + [cell(frame, m, g) for m in QUANTUM for frame in (part["diffs_main"], part["diffs_long"])]
                for g in GROUP_NAMES]
        rows.append([f"all {len(noise.conditions())} conditions"] + [cell(frame, m) for m in QUANTUM
                                             for frame in (part["pooled_main"], part["pooled_long"])])
        lines += [
            f"### {name}: all {part['n_seeds']} seeds at both training lengths", "",
            "Test accuracy without noise (%), mean ± standard deviation over seeds:", "",
            _md_table(["Head epochs"] + [f"`{m}`" for m in MODELS],
                      [[str(short)] + [accuracy_cell(part["table_main"], m) for m in MODELS],
                       [long_] + [accuracy_cell(part["table_long"], m) for m in MODELS]]), "",
            f"Quantum heads minus the `{REFERENCE}` head, mean paired difference [95% CI], percentage points:", "",
            _md_table(header, rows), "",
        ]
    return lines


START = "<!-- results:start (written by rebuild/make_report.py from the raw files; do not edit) -->"
END = "<!-- results:end -->"


def summary_block(table, diffs, pooled, spread, longer, datasets, n_seeds, figures: str, results: str) -> str:
    """The short result section shared by the two README files."""
    cells = diffs[diffs.model.isin(QUANTUM)]
    above, below = int((cells.ci_low > 0).sum()), int((cells.ci_high < 0).sum())
    n_cells = len(cells)
    shape = f"{len(datasets)} datasets × {len(GROUP_NAMES)} noise groups × {len(QUANTUM)} circuits"
    lead = (f"In none of the {n_cells} comparisons ({shape}) was a quantum head more accurate than the classical head "
            "of the same shape." if above == 0 else
            f"In {above} of the {n_cells} comparisons ({shape}) a quantum head was more accurate than the classical "
            "head of the same shape.")
    lines = [
        START, "",
        f"{lead} In {below} it was less accurate; in the other {n_cells - above - below} the 95% interval includes zero. "
        f"Each comparison is a mean over {n_seeds} seeds of the difference between two heads trained on the same "
        "spiking network and tested on the same noisy images.", "",
        _md_table(
            ["Head", "Difference from `classical`, all datasets and conditions [95% CI]", "Comparisons where it is better",
             "Comparisons where it is worse", f"Runs more than {GAP:g} points below `classical`, no noise"],
            [[f"`{m}`", _interval(pooled[pooled.model == m].iloc[0]),
              f"{int((cells[cells.model == m].ci_low > 0).sum())} of {len(cells[cells.model == m])}",
              f"{int((cells[cells.model == m].ci_high < 0).sum())} of {len(cells[cells.model == m])}",
              f"{int(spread[spread.model == m].runs_well_below_reference.sum())} of {int(spread[spread.model == m].n_seeds.sum())}"]
             for m in QUANTUM]), "",
        "Differences are in percentage points of test accuracy; bold marks an interval that excludes zero.", "",
        f"Test accuracy without noise (%), mean ± standard deviation over {n_seeds} seeds:", "",
        _md_table(["Dataset"] + [f"`{m}`" for m in MODELS],
                  [[DATASET_NAMES[d]] + [_pm(*table[(table.dataset == d) & (table.noise == "clean") & (table.model == m)]
                                              [["mean", "sd"]].iloc[0]) for m in MODELS] for d in datasets]), "",
        f"![Test accuracy of every run]({figures}/clean_accuracy_per_run.png)", "",
        f"![Quantum heads minus the classical head]({figures}/differences_vs_classical.png)", "",
    ]
    if longer is not None:
        short, long_ = longer["epochs_main"], " and ".join(str(e) for e in longer["epochs_long"])
        if longer["below_main"]:
            lines += [
                f"**Training length.** The heads were trained for {short} epochs. In {longer['below_main']} runs a quantum "
                f"head ended more than {GAP:g} points below the classical head. Continued to {long_} epochs, "
                f"{longer['below_long']} of the {longer['below_main']} still "
                f"{'was' if longer['below_long'] == 1 else 'were'}, and the median gap of the {longer['below_main']} fell "
                f"from {longer['median_gap_main']:.1f} to {longer['median_gap_long']:.1f} points.", "",
            ]
        for part in longer["complete"]:
            lines += [
                f"{DATASET_NAMES[part['dataset']]} was repeated in full with {long_} head epochs ({part['n_seeds']} seeds). "
                "Difference from `classical` over all conditions [95% CI]:", "",
                _md_table(["Head", f"{short} epochs", f"{long_} epochs"],
                          [[f"`{m}`", _interval(part["pooled_main"][part["pooled_main"].model == m].iloc[0]),
                            _interval(part["pooled_long"][part["pooled_long"].model == m].iloc[0])] for m in QUANTUM]), "",
            ]
    lines += [f"All tables, the accuracy under each noise family and the training curves: [{results}]({results}).", "", END]
    return "\n".join(lines)


def inject(readme: Path, block: str) -> bool:
    """Replace the text between the result markers of a README; return whether the markers were found."""
    if not readme.exists():
        return False
    text = readme.read_text()
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    readme.write_text(head + block + rest.split(END, 1)[1])
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(HERE / "results"))
    args = parser.parse_args()
    out = Path(args.results)
    accuracy, training, meta = load_raw(out / "raw")

    datasets = [d for d in data.DATASETS if d in set(accuracy.dataset)]
    n_seeds = accuracy.seed.nunique()
    groups = per_seed_group_means(accuracy)
    table = mean_sd_table(groups)
    diffs = paired_differences(groups, REFERENCE)
    diffs_snn = paired_differences(groups, heads.SNN)
    pooled = pooled_differences(accuracy, REFERENCE)
    spread = clean_spread(groups, REFERENCE)
    longer = longer_training(out / "raw_long", accuracy, training)

    table.round(4).to_csv(out / "summary_accuracy.csv", index=False)
    pd.concat([diffs, diffs_snn]).round(4).to_csv(out / "paired_differences.csv", index=False)
    pooled.round(4).to_csv(out / "pooled_differences.csv", index=False)
    spread.round(4).to_csv(out / "clean_accuracy_spread.csv", index=False)
    if longer is not None:
        longer["table"].round(4).to_csv(out / "longer_training.csv", index=False)

    import scipy
    import torch
    env = {"Python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
           "platform": platform.platform(terse=True), "machine": platform.machine()}
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")

    (out / "figures").mkdir(exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    figure_runs(groups, datasets, out / "figures" / "clean_accuracy_per_run.png", n_seeds)
    figure_differences(diffs, datasets, out / "figures" / "differences_vs_classical.png", n_seeds)
    figure_curves(accuracy, datasets, out / "figures" / "accuracy_vs_noise.png", n_seeds)
    write_results(out, accuracy, training, meta, table, diffs, diffs_snn, pooled, spread, longer, datasets, n_seeds)
    print(f"wrote {out / 'RESULTS.md'} from {len(meta)} runs ({len(datasets)} datasets, {n_seeds} seeds)")
    if out.resolve() == (HERE / "results").resolve():      # the committed results: refresh the README sections
        for readme, figures, results in ((HERE / "README.md", "results/figures", "results/RESULTS.md"),
                                         (HERE.parent / "README.md", "rebuild/results/figures", "rebuild/results/RESULTS.md")):
            block = summary_block(table, diffs, pooled, spread, longer, datasets, n_seeds, figures, results)
            if inject(readme, block):
                print(f"updated the result section of {readme}")


if __name__ == "__main__":
    main()
