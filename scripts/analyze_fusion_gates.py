"""Class-conditioned analysis of frozen M2-C and M4-C gates."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from scripts.evaluate_pca_fusion import (
    ROOT,
    LABELS,
    PCA_HASH,
    EXPECTED_VALID,
    read_official_splits,
    validate_checkpoint,
    dataset_for,
    result_path,
    read_json,
    require,
)


OUTPUT = ROOT / "outputs/analysis/fusion_gates"

MODELS = ("m2c", "m4c")
SEEDS = (42, 43, 44)

CLASS_NAMES = {
    0: "no_speech",
    1: "single_speaker",
    2: "overlap",
}

GATE_DIM = 128
BIN_EDGES = np.linspace(0.0, 1.0, 21)


class GateStats:

    def __init__(self):

        self.frames = 0

        self.gate_sum = 0.0
        self.gate_square_sum = 0.0

        self.low_count = 0
        self.high_count = 0

        self.ratio_sum = 0.0
        self.ratio_square_sum = 0.0
        self.ratio_count = 0

        self.acoustic_norm_sum = 0.0
        self.spatial_norm_sum = 0.0

        self.dimension_sum = np.zeros(
            GATE_DIM, dtype=np.float64
        )

        self.histogram = np.zeros(
            20, dtype=np.int64
        )

    def update(self, alpha, p, s):

        require(
            alpha.ndim == 2
            and alpha.shape[1] == GATE_DIM
            and p.shape == alpha.shape
            and s.shape == alpha.shape,
            "Unexpected gate or projection dimensions",
        )

        require(
            np.isfinite(alpha).all()
            and np.isfinite(p).all()
            and np.isfinite(s).all()
            and np.all(alpha >= 0)
            and np.all(alpha <= 1),
            "Invalid gate or projection values",
        )

        if len(alpha) == 0:
            return

        frame_gate = alpha.mean(
            axis=1, dtype=np.float64
        )

        acoustic = np.linalg.norm(
            alpha * p, axis=1
        ).astype(np.float64)

        spatial = np.linalg.norm(
            (1.0 - alpha) * s, axis=1
        ).astype(np.float64)

        denominator = acoustic + spatial

        valid_ratio = denominator > 0

        ratio = (
            acoustic[valid_ratio]
            / denominator[valid_ratio]
        )

        self.frames += len(alpha)

        self.gate_sum += float(frame_gate.sum())

        self.gate_square_sum += float(
            np.square(frame_gate).sum()
        )

        self.low_count += int(
            (alpha < 0.05).sum()
        )

        self.high_count += int(
            (alpha > 0.95).sum()
        )

        self.ratio_count += int(
            valid_ratio.sum()
        )

        self.ratio_sum += float(ratio.sum())

        self.ratio_square_sum += float(
            np.square(ratio).sum()
        )

        self.acoustic_norm_sum += float(
            acoustic.sum()
        )

        self.spatial_norm_sum += float(
            spatial.sum()
        )

        self.dimension_sum += alpha.sum(
            axis=0, dtype=np.float64
        )

        self.histogram += np.histogram(
            frame_gate,
            bins=BIN_EDGES,
        )[0]

    def merge(self, other):

        for key in (
            "frames",
            "gate_sum",
            "gate_square_sum",
            "low_count",
            "high_count",
            "ratio_sum",
            "ratio_square_sum",
            "ratio_count",
            "acoustic_norm_sum",
            "spatial_norm_sum",
        ):

            setattr(
                self,
                key,
                getattr(self, key)
                + getattr(other, key),
            )

        self.dimension_sum += other.dimension_sum
        self.histogram += other.histogram

    @staticmethod
    def moments(total, squared, count):

        if count == 0:
            return None, None

        mean = total / count

        variance = max(
            0.0,
            squared / count - mean ** 2,
        )

        return float(mean), float(math.sqrt(variance))

    def result(self):

        n = self.frames
        coefficients = n * GATE_DIM

        gate_mean, gate_std = self.moments(
            self.gate_sum,
            self.gate_square_sum,
            n,
        )

        ratio_mean, ratio_std = self.moments(
            self.ratio_sum,
            self.ratio_square_sum,
            self.ratio_count,
        )

        require(
            int(self.histogram.sum()) == n,
            "Gate histogram count mismatch",
        )

        return {
            "valid_frames": n,
            "gate_coefficients": coefficients,
            "gate_mean": gate_mean,
            "gate_frame_std": gate_std,
            "gate_below_005_fraction":
                self.low_count / coefficients
                if coefficients else None,
            "gate_above_095_fraction":
                self.high_count / coefficients
                if coefficients else None,
            "acoustic_norm_ratio_mean": ratio_mean,
            "acoustic_norm_ratio_std": ratio_std,
            "ratio_valid_frames": self.ratio_count,
            "zero_branch_norm_frames":
                n - self.ratio_count,
            "acoustic_branch_mean_norm":
                self.acoustic_norm_sum / n
                if n else None,
            "spatial_branch_mean_norm":
                self.spatial_norm_sum / n
                if n else None,
            "gate_dimension_means": (
                self.dimension_sum / n
            ).tolist() if n else None,
            "histogram_bin_edges":
                BIN_EDGES.tolist(),
            "histogram_counts":
                self.histogram.tolist(),
        }


def gate_components(model, x, verify=False):

    acoustic_dim = 80 if (
        model.model_name == "m2c"
    ) else 128

    p = model.acoustic_projection(
        x[..., :acoustic_dim]
    )

    s = model.spatial_projection(
        x[..., acoustic_dim:]
    )

    alpha = torch.sigmoid(
        model.gate(
            torch.cat((p, s), dim=-1)
        )
    )

    if verify:

        fused, reference_alpha = model.fuse(
            x, return_gate=True
        )

        require(
            torch.allclose(
                alpha,
                reference_alpha,
                rtol=0,
                atol=1e-6,
            ),
            "Gate differs from model implementation",
        )

        require(
            torch.allclose(
                alpha * p + (1.0 - alpha) * s,
                fused,
                rtol=0,
                atol=1e-6,
            ),
            "Fusion differs from model implementation",
        )

    return alpha, p, s


def analyze_meeting(model, dataset, batch_size):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    stats = {
        cls: GateStats()
        for cls in CLASS_NAMES
    }

    observed_labels = []

    with torch.inference_mode():

        for index, batch in enumerate(loader):

            x = batch["features"]
            y = batch["labels"]

            valid = (
                batch["valid_mask"].bool()
                & (y != -100)
            )

            alpha, p, s = gate_components(
                model,
                x,
                verify=(index == 0),
            )

            observed_labels.append(
                y[valid].cpu().numpy()
            )

            for cls in CLASS_NAMES:

                selected = valid & (y == cls)

                if not selected.any():
                    continue

                stats[cls].update(
                    alpha[selected].cpu().numpy(),
                    p[selected].cpu().numpy(),
                    s[selected].cpu().numpy(),
                )

    return stats, np.concatenate(observed_labels)


def analyze_run(model_name, seed, args, splits):

    started = time.perf_counter()

    model, checkpoint, checkpoint_hash = (
        validate_checkpoint(
            model_name, seed, splits
        )
    )

    # Require the matching completed official evaluation.
    previous = read_json(
        result_path(
            args.split, model_name, seed
        ) / "result.json"
    )

    require(
        previous["checkpoint_sha256"]
        == checkpoint_hash,
        "Diagnostic checkpoint differs from evaluation",
    )

    require(
        previous["split"] == args.split
        and previous["model"] == model_name
        and previous["seed"] == seed
        and previous["valid_frames"]
        == EXPECTED_VALID[args.split],
        "Evaluation provenance mismatch",
    )

    if args.split == "development":

        require(
            previous["development_verified"] is True,
            "Development evaluation not verified",
        )

    destination = (
        OUTPUT / args.split / model_name
        / f"seed{seed}"
    )

    result_file = destination / "gate_analysis.json"

    if destination.exists():

        if not args.resume:
            raise FileExistsError(destination)

        saved = read_json(result_file)

        require(
            saved["checkpoint_sha256"]
            == checkpoint_hash
            and saved["valid_frames"]
            == EXPECTED_VALID[args.split]
            and saved["model"] == model_name
            and saved["seed"] == seed
            and saved["split"] == args.split,
            "Existing gate result mismatch",
        )

        if args.verify_hashes:
            require(
                saved["feature_hash_verification"],
                "Existing result was not hash verified",
            )

        print(
            f"SKIPPED COMPLETED: {model_name} seed {seed}",
            flush=True,
        )

        return

    pooled = {
        cls: GateStats()
        for cls in CLASS_NAMES
    }

    meeting_results = []

    print(
        f"\n{model_name.upper()} | "
        f"seed={seed} | {args.split}",
        flush=True,
    )

    for index, meeting in enumerate(
        splits[args.split], start=1
    ):

        ds = dataset_for(
            model_name,
            args.split,
            meeting,
            args.verify_hashes,
        )

        require(
            ds.pca_hash == PCA_HASH,
            f"{meeting}: PCA provenance mismatch",
        )

        stats, observed = analyze_meeting(
            model,
            ds,
            args.batch_size,
        )

        with np.load(
            LABELS / f"{meeting}_frame_labels.npz",
            allow_pickle=False,
        ) as data:

            expected = data["labels"][
                data["valid_mask"].astype(bool)
            ]

        require(
            np.array_equal(observed, expected),
            f"{meeting}: reference label order mismatch",
        )

        rows = []

        for cls in CLASS_NAMES:

            require(
                stats[cls].frames
                == int((expected == cls).sum()),
                f"{meeting}: class count mismatch",
            )

            pooled[cls].merge(stats[cls])

            rows.append({
                "class_id": cls,
                "class_name": CLASS_NAMES[cls],
                **stats[cls].result(),
            })

        meeting_results.append({
            "meeting": meeting,
            "classes": rows,
        })

        print(
            f"  {index:02d}/12 {meeting} | "
            f"{len(expected):,} valid frames",
            flush=True,
        )

        del ds

    total = sum(
        s.frames for s in pooled.values()
    )

    require(
        total == EXPECTED_VALID[args.split],
        "Incorrect total valid-frame count",
    )

    reference_cm = previous["confusion_matrix"]

    classes = []

    for cls in CLASS_NAMES:

        require(
            pooled[cls].frames
            == sum(reference_cm[cls]),
            "Class support differs from evaluation",
        )

        classes.append({
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            **pooled[cls].result(),
        })

    result = {
        "model": model_name,
        "seed": seed,
        "split": args.split,
        "best_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": checkpoint_hash,
        "pca_sha256": PCA_HASH,
        "valid_frames": total,
        "feature_hash_verification":
            args.verify_hashes,
        "diagnostic_only": True,
        "gate_dimension": GATE_DIM,
        "cpu_threads": args.cpu_threads,
        "batch_size": args.batch_size,
        "classes": classes,
        "per_meeting": meeting_results,
        "total_seconds":
            time.perf_counter() - started,
    }

    # Publish only a complete result.
    destination.mkdir(
        parents=True, exist_ok=False
    )

    temporary = destination / "gate_analysis.tmp"

    with temporary.open(
        "x", encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            allow_nan=False,
        )

    temporary.rename(result_file)

    print(
        "\nCLASS-CONDITIONED GATE RESULTS"
    )

    for row in classes:

        print(
            f"{row['class_name']:<16} | "
            f"Frames={row['valid_frames']:>9,} | "
            f"Alpha={row['gate_mean']:.6f} | "
            f"Norm ratio={row['acoustic_norm_ratio_mean']}",
            flush=True,
        )

    print(
        f"COMPLETE: {model_name} seed {seed}",
        flush=True,
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--split",
        choices=("development", "test"),
        default="development",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=list(SEEDS),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--verify-hashes",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--confirm-test",
        action="store_true",
    )

    args = parser.parse_args()

    if args.split == "test" and not args.confirm_test:

        parser.error(
            "Test diagnostics require --confirm-test"
        )

    require(
        args.cpu_threads > 0
        and args.batch_size > 0,
        "Invalid runtime configuration",
    )

    torch.set_num_threads(args.cpu_threads)

    splits = read_official_splits()

    for model in args.models:

        for seed in args.seeds:

            analyze_run(
                model,
                seed,
                args,
                splits,
            )

    print("\nALL REQUESTED GATE ANALYSES COMPLETED")


if __name__ == "__main__":

    main()
