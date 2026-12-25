"""Generate reproducible figures for the extended AMI evaluation."""

import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"

FINAL = RESULTS / "final_extended_evaluation"
GATES = RESULTS / "fusion_gate_analysis"

DEFAULT_OUTPUT = (
    ROOT / "docs/figures/final_extended_evaluation"
)

MODELS = [
    "m1", "m2", "m2pca", "m2b", "m2c",
    "m3", "m4", "m4pca", "m4b", "m4c",
]

NEW_MODELS = [
    "m2pca", "m2b", "m2c",
    "m4pca", "m4b", "m4c",
]

LABELS = {
    "m1": "M1",
    "m2": "M2",
    "m2pca": "M2-PCA",
    "m2b": "M2-B",
    "m2c": "M2-C",
    "m3": "M3",
    "m4": "M4",
    "m4pca": "M4-PCA",
    "m4b": "M4-B",
    "m4c": "M4-C",
}

SEEDS = (42, 43, 44)

CLASS_NAMES = [
    "no_speech",
    "single_speaker",
    "overlap",
]

CLASS_LABELS = [
    "No speech",
    "Single speaker",
    "Overlap",
]

COLORS = {
    "m1": "#8DB5D6",
    "m2": "#4278A8",
    "m2pca": "#1B4F72",
    "m2b": "#608DB3",
    "m2c": "#A1C5E3",
    "m3": "#91C4B4",
    "m4": "#348F83",
    "m4pca": "#155E63",
    "m4b": "#59A69D",
    "m4c": "#AAD5CA",
}

SOURCE_HASHES = {}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.alpha": 0.22,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def track(path):

    path = Path(path)

    SOURCE_HASHES[
        path.relative_to(ROOT).as_posix()
    ] = sha256(path)

    return path


def read_json(path):

    return json.loads(
        track(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_csv(path):

    with track(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        return list(csv.DictReader(f))


def save(fig, output, name):

    fig.savefig(
        output / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        output / f"{name}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"CREATED: {name}.png and .pdf")


def model_bars(
    ax, names, means, errors,
    ylabel, ylim=(0, 1)
):

    x = np.arange(len(names))

    ax.bar(
        x,
        means,
        yerr=errors,
        capsize=3,
        color=[COLORS[m] for m in names],
        edgecolor="#333333",
        linewidth=0.4,
    )

    ax.set_xticks(
        x, [LABELS[m] for m in names],
        rotation=35,
        ha="right",
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="y")


def figure_pca(output):

    report = read_json(
        RESULTS / "ipd_pca_512_fit_report.json"
    )

    variance = report[
        "cumulative_explained_variance"
    ]

    x = sorted(int(k) for k in variance)

    y = [100 * variance[str(k)] for k in x]

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        x, y,
        marker="o",
        linewidth=2,
        color="#1B4F72",
    )

    for n, value in zip(x, y):

        ax.annotate(
            f"{value:.2f}%",
            (n, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )

    ax.set(
        xlabel="Number of PCA components",
        ylabel="Cumulative explained variance (%)",
        xticks=x,
        ylim=(0, 100),
    )

    ax.grid()

    ax.set_title(
        "PCA compression of all-pair IPD features"
    )

    fig.tight_layout()

    save(fig, output, "01_pca_explained_variance")


def development_statistics():

    data = {}

    original = {
        "m2": "m2_4pair64_three_seed_summary.csv",
        "m3": "m3_pyannote_three_seed_summary.csv",
        "m4": "m4_pyannote_ipd_three_seed_summary.csv",
    }

    for model, filename in original.items():

        rows = read_csv(RESULTS / filename)

        require(
            len(rows) == 3
            and {int(r["seed"]) for r in rows}
            == set(SEEDS),
            f"Incomplete seeds: {model}",
        )

        values = [
            float(r["overlap_ap"])
            for r in rows
        ]

        data[model] = (
            statistics.mean(values),
            statistics.stdev(values),
        )

    # Prefer the original full-precision development evaluation.
    original_dev = (
        ROOT / "outputs/evaluation/final_models"
        / "development/seed_summary.csv"
    )

    rows = []

    if original_dev.is_file():

        rows = [
            r for r in read_csv(original_dev)
            if r["model"] == "m1"
        ]

    complete_m1_results = (
        len(rows) == 3
        and {int(r["seed"]) for r in rows}
        == set(SEEDS)
    )

    if complete_m1_results:

        values = [
            float(r["overlap_ap"])
            for r in rows
        ]

        data["m1"] = (
            statistics.mean(values),
            statistics.stdev(values),
        )

    else:

        # The committed M1 report contains rounded statistics.
        report = track(
            ROOT
            / "docs/m1_official_expanded_baseline_results.md"
        ).read_text(encoding="utf-8-sig")

        match = re.search(
            r"\|\s*Overlap AP\s*\|\s*"
            r"\*\*(\d+\.\d+)\s*\u00b1\s*"
            r"(\d+\.\d+)\*\*",
            report,
        )

        require(
            match is not None,
            "M1 development statistics not found",
        )

        data["m1"] = (
            float(match.group(1)),
            float(match.group(2)),
        )

        print(
            "NOTE: M1 development uses the "
            "rounded statistics in its committed report."
        )

    for model in NEW_MODELS:

        values = []

        for seed in SEEDS:

            r = read_json(
                FINAL / "development"
                / model / f"seed{seed}"
                / "result.json"
            )

            require(
                r["development_verified"] is True,
                "Unverified development result",
            )

            values.append(r["overlap_ap"])

        data[model] = (
            statistics.mean(values),
            statistics.stdev(values),
        )

    return data


def figure_development(output):

    stats = development_statistics()

    fig, ax = plt.subplots(figsize=(9, 4.5))

    model_bars(
        ax,
        MODELS,
        [stats[m][0] for m in MODELS],
        [stats[m][1] for m in MODELS],
        "Overlap AP",
    )

    ax.set_title(
        "Development performance across three seeds"
    )

    fig.tight_layout()

    save(fig, output, "02_development_ap")


def figure_test(output):

    rows = read_csv(
        FINAL / "final_ten_model_three_seed_summary.csv"
    )

    require(
        len(rows) == 10
        and {r["model"] for r in rows} == set(MODELS),
        "Incomplete test model results",
    )

    data = {r["model"]: r for r in rows}

    fig, axes = plt.subplots(
        3, 1, figsize=(9, 10),
    )

    for ax, metric, title in zip(
        axes,
        (
            "overlap_ap",
            "overlap_f1",
            "macro_f1",
        ),
        (
            "Overlap AP",
            "Overlap F1",
            "Macro F1",
        ),
    ):

        means = [
            float(data[m][f"{metric}_mean"])
            for m in MODELS
        ]

        errors = [
            float(data[m][f"{metric}_sample_sd"])
            for m in MODELS
        ]

        model_bars(
            ax, MODELS, means, errors, title
        )

    fig.suptitle(
        "Official test-set performance: mean ± SD"
    )

    fig.tight_layout()

    save(fig, output, "03_test_performance")


def interpolated_pr(scores, targets, grid):

    precision, recall, _ = precision_recall_curve(
        targets, scores
    )

    # Sort recall in ascending order.
    recall = recall[::-1]
    precision = precision[::-1]

    # At identical recall, retain the highest precision.
    unique, inverse = np.unique(
        recall, return_inverse=True
    )

    values = np.full(
        len(unique), -np.inf
    )

    np.maximum.at(
        values, inverse, precision
    )

    return np.interp(grid, unique, values)


def figure_precision_recall(output):

    grid = np.linspace(0, 1, 1001)

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.5),
        sharey=True,
    )

    for ax, family in zip(
        axes,
        (
            ["m2pca", "m2b", "m2c"],
            ["m4pca", "m4b", "m4c"],
        ),
    ):

        for model in family:

            curves = []
            aps = []

            for seed in SEEDS:

                directory = (
                    ROOT / "outputs/evaluation/pca_fusion"
                    / "test" / model / f"seed{seed}"
                )

                recorded = read_json(
                    FINAL / "test" / model
                    / f"seed{seed}" / "result.json"
                )

                path = track(
                    directory / "overlap_scores.npz"
                )

                require(
                    SOURCE_HASHES[
                        path.relative_to(ROOT).as_posix()
                    ] == recorded["scores_sha256"],
                    f"Prediction archive changed: {path}",
                )

                with np.load(
                    path, allow_pickle=False
                ) as archive:

                    scores = archive["overlap_scores"]

                    targets = (
                        archive["reference_labels"] == 2
                    )

                require(
                    len(scores) == len(targets)
                    == 2270411,
                    "Unexpected prediction frame count",
                )

                ap = average_precision_score(
                    targets, scores
                )

                require(
                    abs(ap - recorded["overlap_ap"])
                    < 1e-6,
                    f"AP reproduction failed: {model}/{seed}",
                )

                aps.append(ap)

                curves.append(
                    interpolated_pr(
                        scores, targets, grid
                    )
                )

            curves = np.asarray(curves)

            mean = curves.mean(axis=0)
            std = curves.std(axis=0, ddof=1)

            color = COLORS[model]

            ax.plot(
                grid,
                mean,
                color=color,
                linewidth=2,
                label=(
                    f"{LABELS[model]} "
                    f"(AP={np.mean(aps):.4f})"
                ),
            )

            ax.fill_between(
                grid,
                np.clip(mean - std, 0, 1),
                np.clip(mean + std, 0, 1),
                color=color,
                alpha=0.12,
            )

        ax.axhline(
            185816 / 2270411,
            color="#888888",
            linestyle=":",
            linewidth=1,
            label="Overlap prevalence",
        )

        ax.set(
            xlabel="Recall",
            xlim=(0, 1),
            ylim=(0, 1),
        )

        ax.grid()
        ax.legend(loc="lower left")

    axes[0].set_ylabel("Precision")

    axes[0].set_title("Log-Mel + PCA-IPD")
    axes[1].set_title("Pyannote + PCA-IPD")

    fig.suptitle(
        "Test precision-recall curves: PCA variants"
    )

    fig.tight_layout()

    save(fig, output, "04_precision_recall_pca")


def figure_confusion(output):

    matrices = {
        m: np.zeros(
            (3, 3), dtype=np.int64
        )
        for m in MODELS
    }

    original = read_csv(
        RESULTS
        / "error_analysis/confusion_matrices.csv"
    )

    class_index = {
        name: i
        for i, name in enumerate(CLASS_NAMES)
    }

    seen = set()

    for row in original:

        key = (
            row["model"],
            int(row["seed"]),
            row["actual"],
            row["predicted"],
        )

        require(
            key not in seen,
            "Duplicate original confusion entry",
        )

        seen.add(key)

        matrices[row["model"]][
            class_index[row["actual"]],
            class_index[row["predicted"]],
        ] += int(row["frames"])

    for model in NEW_MODELS:

        for seed in SEEDS:

            record = read_json(
                FINAL / "test" / model
                / f"seed{seed}" / "result.json"
            )

            matrices[model] += np.asarray(
                record["confusion_matrix"],
                dtype=np.int64,
            )

    fig, axes = plt.subplots(
        2, 5, figsize=(14, 6),
        constrained_layout=True,
    )

    labels = ["None", "Single", "Overlap"]

    for ax, model in zip(axes.flat, MODELS):

        counts = matrices[model]

        require(
            np.array_equal(
                counts.sum(axis=1),
                np.array([
                    430964,
                    1653631,
                    185816,
                ]) * 3,
            ),
            f"Confusion support mismatch: {model}",
        )

        normalized = (
            counts
            / counts.sum(axis=1, keepdims=True)
        ) * 100

        image = ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=100,
        )

        for i in range(3):

            for j in range(3):

                value = normalized[i, j]

                ax.text(
                    j, i, f"{value:.1f}",
                    ha="center",
                    va="center",
                    color=(
                        "white" if value > 55
                        else "black"
                    ),
                    fontsize=9,
                )

        ax.set_xticks(
            range(3), labels,
            rotation=35, ha="right",
        )

        ax.set_yticks(range(3), labels)

        ax.set_title(LABELS[model])

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Percentage of reference class",
        shrink=0.8,
    )

    fig.supxlabel("Predicted class")
    fig.supylabel("Reference class")

    fig.suptitle(
        "Test confusion matrices: three-seed counts"
    )

    save(fig, output, "05_confusion_matrices")


def figure_meetings(output):

    rows = read_csv(
        FINAL / "per_meeting_three_seed_summary.csv"
    )

    meetings = sorted({
        r["meeting"] for r in rows
    })

    lookup = {
        (r["meeting"], r["model"]):
            float(r["overlap_ap_mean"])
        for r in rows
    }

    require(
        len(rows) == len(lookup) == 120
        and len(meetings) == 12,
        "Incomplete meeting summary",
    )

    values = np.asarray([
        [lookup[meeting, model] for model in MODELS]
        for meeting in meetings
    ])

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(
        values,
        cmap="viridis",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        range(10),
        [LABELS[m] for m in MODELS],
        rotation=35,
        ha="right",
    )

    ax.set_yticks(
        range(12), meetings
    )

    for i in range(12):

        for j in range(10):

            value = values[i, j]

            ax.text(
                j, i, f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value < 0.55 else "black",
            )

    fig.colorbar(
        image, ax=ax,
        label="Mean per-meeting overlap AP",
    )

    ax.set_title(
        "Test meeting-level performance"
    )

    fig.tight_layout()

    save(fig, output, "06_meeting_ap_heatmap")


def gate_data():

    rows = read_csv(
        GATES / "gate_analysis_three_seed_summary.csv"
    )

    require(
        len(rows) == 12,
        "Incomplete gate summary",
    )

    return {
        (
            r["split"],
            r["model"],
            int(r["class_id"]),
        ): r
        for r in rows
    }


def gate_bars(ax, data, split, metric, label):

    x = np.arange(3)
    width = 0.34

    for offset, model, color in (
        (-width / 2, "m2c", "#4278A8"),
        (width / 2, "m4c", "#348F83"),
    ):

        means = [
            float(
                data[split, model, cls][f"{metric}_mean"]
            )
            for cls in range(3)
        ]

        errors = [
            float(
                data[split, model, cls][f"{metric}_sample_sd"]
            )
            for cls in range(3)
        ]

        ax.bar(
            x + offset,
            means,
            width,
            yerr=errors,
            capsize=3,
            color=color,
            label=LABELS[model],
        )

    ax.set_xticks(x, CLASS_LABELS)

    ax.set_ylim(0, 1)
    ax.set_ylabel(label)
    ax.grid(axis="y")
    ax.legend()


def figure_gates(output):

    data = gate_data()

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4),
        sharey=True,
    )

    for ax, split in zip(
        axes, ("development", "test")
    ):

        gate_bars(
            ax,
            data,
            split,
            "gate_mean",
            "Mean acoustic gate coefficient",
        )

        ax.axhline(
            0.5,
            color="#555555",
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(split.capitalize())

    fig.tight_layout()

    save(fig, output, "07_gate_coefficients")


def figure_branch_norms(output):

    data = gate_data()

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4),
    )

    gate_bars(
        axes[0],
        data,
        "test",
        "acoustic_norm_ratio_mean",
        "Relative acoustic branch norm",
    )

    axes[0].set_title(
        "Relative branch magnitude"
    )

    gate_bars(
        axes[1],
        data,
        "test",
        "gate_saturation_fraction",
        "Fraction of near-saturated coefficients",
    )

    axes[1].set_title(
        "Gate saturation"
    )

    fig.tight_layout()

    save(fig, output, "08_gate_norms_and_saturation")


def training_directory(model, seed):

    if model == "m2pca":

        return (
            RESULTS / "m2_pca_development"
            / f"full_seed{seed}"
        )

    directories = {
        "m2b": "m2b_projection_256",
        "m2c": "m2c_gated_128",
        "m4pca": "m4pca_640",
        "m4b": "m4b_projection_256",
        "m4c": "m4c_gated_128",
    }

    parent = (
        "m2_fusion_development"
        if model.startswith("m2")
        else "pca_fusion_development"
    )

    return (
        RESULTS / parent
        / directories[model]
        / f"full_seed{seed}"
    )


def figure_efficiency(output):

    hours = []
    parameters = []
    epoch_minutes = []
    epoch_sd = []

    for model in NEW_MODELS:

        seed_hours = []
        seed_minutes = []
        counts = []

        for seed in SEEDS:

            directory = training_directory(
                model, seed
            )

            summary = read_json(
                directory / "summary.json"
            )

            history = read_json(
                directory / "history.json"
            )

            seed_hours.append(
                float(summary["total_hours"])
            )

            counts.append(
                int(summary["parameters"])
            )

            seed_minutes.append(
                statistics.mean(
                    r["epoch_seconds"]
                    for r in history
                ) / 60
            )

        require(
            len(set(counts)) == 1,
            "Parameter count mismatch",
        )

        hours.append(sum(seed_hours))

        parameters.append(
            counts[0] / 1000
        )

        epoch_minutes.append(
            statistics.mean(seed_minutes)
        )

        epoch_sd.append(
            statistics.stdev(seed_minutes)
        )

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4),
    )

    x = np.arange(len(NEW_MODELS))

    for ax, values, errors, ylabel in zip(
        axes,
        (epoch_minutes, hours, parameters),
        (epoch_sd, None, None),
        (
            "Mean epoch duration (min)",
            "Total training time (hours)",
            "Trainable parameters (thousands)",
        ),
    ):

        ax.bar(
            x,
            values,
            yerr=errors,
            capsize=3,
            color=[COLORS[m] for m in NEW_MODELS],
        )

        ax.set_xticks(
            x,
            [LABELS[m] for m in NEW_MODELS],
            rotation=45,
            ha="right",
        )

        ax.set_ylabel(ylabel)
        ax.grid(axis="y")

    fig.tight_layout()

    save(fig, output, "09_training_efficiency")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--skip-pr",
        action="store_true",
        help="Skip plots requiring local prediction archives",
    )

    args = parser.parse_args()

    output = args.output_dir.resolve()

    output.mkdir(
        parents=True, exist_ok=False
    )

    figure_pca(output)
    figure_development(output)
    figure_test(output)

    if not args.skip_pr:

        figure_precision_recall(output)

    figure_confusion(output)
    figure_meetings(output)
    figure_gates(output)
    figure_branch_norms(output)
    figure_efficiency(output)

    manifest = {
        "test_models": MODELS,
        "precision_recall_models": (
            [] if args.skip_pr else NEW_MODELS
        ),
        "seeds": SEEDS,
        "png_dpi": 300,
        "error_bars": "sample standard deviation",
        "source_sha256": SOURCE_HASHES,
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "figures": sorted(
            p.name for p in output.iterdir()
            if p.suffix in (".pdf", ".png")
        ),
    }

    (output / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nALL FIGURES GENERATED")
    print("Output:", output)


if __name__ == "__main__":

    main()
