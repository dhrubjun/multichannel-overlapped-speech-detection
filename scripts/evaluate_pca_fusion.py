"""Evaluate frozen M2 and M4 PCA fusion checkpoints."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from scripts.all_pairs_dataset import (
    ROOT,
    AUDIT,
    LABELS,
    read_official_splits,
)

from scripts.fit_ipd_pca import sha256_file

from scripts.m2_pca_dataset import (
    M2PCADataset,
    LOGMEL_AUDIT,
)

from scripts.pca_fusion_dataset import (
    PCAFusionDataset,
    REFERENCE_REPORT,
    EXPECTED_VALID,
)

from src.models.m2_fusion_tcn import (
    build_m2_model,
    MODEL_SPECS as M2_SPECS,
)

from src.models.fusion_tcn import build_fusion_model

from src.training.evaluation import binary_average_precision

from scripts.evaluate_all_models_official import (
    calculate_metrics,
    load_checkpoint,
)


OUTPUT = ROOT / "outputs/evaluation/pca_fusion"

SEEDS = (42, 43, 44)

MODEL_SPECS = {
    **M2_SPECS,
    "m4pca": {
        "directory": "m4pca_640",
        "parameters": 164739,
    },
    "m4b": {
        "directory": "m4b_projection_256",
        "parameters": 222339,
    },
    "m4c": {
        "directory": "m4c_gated_128",
        "parameters": 247043,
    },
}

METRICS = (
    "overlap_ap",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
    "macro_f1",
)

PCA_HASH = (
    "62de3f3780c40017e5e62903028cf2e909"
    "e6977eefe37f15a67a918e36baf7fa"
)

DEV_TOLERANCE = 0.0005


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def write_json(path, data):

    with Path(path).open(
        "x", encoding="utf-8"
    ) as stream:

        json.dump(
            data,
            stream,
            indent=2,
            allow_nan=False,
        )


def training_path(name, seed):

    return (
        ROOT
        / "outputs/training"
        / MODEL_SPECS[name]["directory"]
        / f"full_seed{seed}"
    )


def result_path(split, name, seed):

    return (
        OUTPUT / split / name / f"seed{seed}"
    )


def validate_checkpoint(name, seed, splits):

    directory = training_path(name, seed)

    path = directory / "best_model.pt"

    config = read_json(
        directory / "config.json"
    )

    history = read_json(
        directory / "history.json"
    )

    summary = read_json(
        directory / "summary.json"
    )

    checkpoint_hash = sha256_file(path)

    checkpoint = load_checkpoint(path)

    cfg = checkpoint["config"]

    require(
        cfg == config,
        f"{name}/{seed}: configuration mismatch",
    )

    require(
        cfg["seed"] == seed
        and cfg["model_name"] == name
        and cfg["mode"] == "full",
        f"{name}/{seed}: incorrect checkpoint",
    )

    require(
        cfg["test_meetings_used"] is False,
        "Test-data provenance mismatch",
    )

    require(
        set(cfg["train_meetings"])
        == set(splits["train"]),
        "Training split mismatch",
    )

    require(
        set(cfg["dev_meetings"])
        == set(splits["development"]),
        "Development split mismatch",
    )

    require(
        cfg["train_valid_frames"] == 12147428
        and cfg["dev_valid_frames"] == 1920947,
        "Training/development frame count mismatch",
    )

    require(
        cfg["sequence_length"] == 200
        and cfg["dev_stride"] == 200,
        "Sequence protocol mismatch",
    )

    require(
        cfg["checkpoint_metric"]
        == "development_overlap_ap",
        "Incorrect checkpoint selection criterion",
    )

    is_m2 = name.startswith("m2")

    require(
        cfg["input_features"]
        == (592 if is_m2 else 640),
        "Input dimension mismatch",
    )

    require(
        cfg["pca_sha256"] == PCA_HASH,
        "PCA artifact hash mismatch",
    )

    require(
        cfg["pca_reference_sha256"]
        == sha256_file(REFERENCE_REPORT),
        "PCA reference report changed",
    )

    stats_file = AUDIT / (
        "m1_logmel_train_stats.npz"
        if is_m2
        else "m3_pyannote_train_stats.npz"
    )

    require(
        cfg["normalization_sha256"]
        == sha256_file(stats_file),
        "Normalization artifact changed",
    )

    if is_m2:

        require(
            cfg["logmel_audit_sha256"]
            == sha256_file(LOGMEL_AUDIT),
            "Log-Mel migration audit changed",
        )

    require(
        len(history) == summary["epochs_completed"]
        and len(history) > 0,
        "Incomplete training history",
    )

    best = max(
        history,
        key=lambda r: r["overlap_ap"],
    )

    require(
        best["epoch"]
        == checkpoint["epoch"]
        == summary["best_epoch"],
        "Best epoch mismatch",
    )

    for metric in METRICS:

        require(
            math.isclose(
                best[metric],
                checkpoint["dev_metrics"][metric],
                rel_tol=0,
                abs_tol=1e-10,
            ),
            f"Checkpoint metric mismatch: {metric}",
        )

    require(
        math.isclose(
            best["overlap_ap"],
            summary["best_overlap_ap"],
            rel_tol=0,
            abs_tol=1e-10,
        ),
        "Summary AP mismatch",
    )

    # Compare against the committed M2-B/M2-C manifest.
    if name in ("m2b", "m2c"):

        manifest_path = (
            ROOT
            / "docs/results/m2_fusion_development"
            / "checkpoint_manifest.json"
        )

        manifest = read_json(manifest_path)

        record = next(
            row for row in manifest
            if row["model"] == name
            and row["seed"] == seed
        )

        require(
            record["sha256"] == checkpoint_hash,
            "Checkpoint differs from committed manifest",
        )

    if is_m2:

        model = build_m2_model(name)

    else:

        model = build_fusion_model(
            name,
            projection_dim=128,
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    require(
        parameters
        == cfg["parameters"]
        == MODEL_SPECS[name]["parameters"],
        "Model parameter count mismatch",
    )

    for tensor in model.state_dict().values():

        require(
            torch.isfinite(tensor).all().item(),
            "Nonfinite checkpoint weights",
        )

    model.eval()

    return model, checkpoint, checkpoint_hash


def dataset_for(name, split, meeting, verify_hashes):

    cls = (
        M2PCADataset
        if name.startswith("m2")
        else PCAFusionDataset
    )

    return cls(
        meetings=[meeting],
        stride=200,
        split=split,
        verify_hashes=verify_hashes,
    )


def metrics_from_predictions(
    confusion,
    scores,
    labels,
    loss_sum,
):

    require(
        len(scores) == len(labels) > 0,
        "Invalid number of predictions",
    )

    require(
        int(confusion.sum()) == len(labels),
        "Confusion matrix count mismatch",
    )

    class_metrics = calculate_metrics(confusion)

    return {
        "valid_frames": int(len(labels)),
        "overlap_ap": binary_average_precision(
            scores,
            labels == 2,
        ),
        "overlap_precision":
            class_metrics[2]["precision"],
        "overlap_recall":
            class_metrics[2]["recall"],
        "overlap_f1":
            class_metrics[2]["f1"],
        "macro_f1": float(np.mean([
            row["f1"]
            for row in class_metrics
        ])),
        "loss": float(loss_sum / len(labels)),
        "confusion_matrix": confusion.tolist(),
        "class_metrics": class_metrics,
    }


def evaluate_loader(model, loader):

    model.eval()

    confusion = np.zeros(
        (3, 3), dtype=np.int64
    )

    scores = []
    labels = []

    loss_sum = 0.0

    with torch.inference_mode():

        for batch in loader:

            x = batch["features"]
            y = batch["labels"]

            valid = (
                batch["valid_mask"].bool()
                & (y != -100)
            )

            if not valid.any():

                continue

            logits = model(x)[valid]
            targets = y[valid]

            require(
                torch.isfinite(logits).all().item(),
                "Nonfinite logits",
            )

            loss_sum += float(
                F.cross_entropy(
                    logits,
                    targets,
                    reduction="sum",
                ).item()
            )

            probabilities = torch.softmax(
                logits, dim=-1
            )

            predictions = probabilities.argmax(
                dim=-1
            )

            y_true = targets.cpu().numpy()
            y_pred = predictions.cpu().numpy()

            np.add.at(
                confusion,
                (y_true, y_pred),
                1,
            )

            scores.append(
                probabilities[:, 2].cpu().numpy()
            )

            labels.append(y_true)

    require(
        bool(scores),
        "No valid evaluation frames",
    )

    scores = np.concatenate(scores)
    labels = np.concatenate(labels)

    return confusion, scores, labels, loss_sum


def verify_development(result, checkpoint):

    errors = {}

    for metric in METRICS:

        expected = float(
            checkpoint["dev_metrics"][metric]
        )

        actual = result[metric]

        errors[metric] = abs(actual - expected)

        require(
            errors[metric] <= DEV_TOLERANCE,
            (
                f"Development mismatch for {metric}: "
                f"actual={actual:.8f}, "
                f"expected={expected:.8f}"
            ),
        )

    return errors


def evaluate_run(name, seed, args, splits):

    model, checkpoint, checkpoint_hash = (
        validate_checkpoint(name, seed, splits)
    )

    if args.preflight:

        print(
            f"CHECKPOINT PASS: {name} seed {seed}",
            flush=True,
        )

        return

    if args.split == "test":

        dev_path = (
            result_path(
                "development", name, seed
            )
            / "result.json"
        )

        dev = read_json(dev_path)

        require(
            dev["split"] == "development"
            and dev["model"] == name
            and dev["seed"] == seed
            and dev["valid_frames"] == 1920947
            and dev["development_verified"] is True
            and dev["checkpoint_sha256"]
            == checkpoint_hash,
            "Matching development verification required",
        )

        verify_development(dev, checkpoint)

    destination = result_path(
        args.split, name, seed
    )

    if destination.exists():

        if not args.resume:

            raise FileExistsError(destination)

        saved = read_json(
            destination / "result.json"
        )

        require(
            saved["checkpoint_sha256"]
            == checkpoint_hash
            and saved["model"] == name
            and saved["seed"] == seed
            and saved["split"] == args.split
            and saved["valid_frames"]
            == EXPECTED_VALID[args.split],
            "Existing result does not match checkpoint",
        )

        require(
            sha256_file(
                destination / "overlap_scores.npz"
            ) == saved["scores_sha256"],
            "Saved prediction archive changed",
        )

        if args.split == "development":

            require(
                saved["development_verified"] is True,
                "Invalid completed development result",
            )

            verify_development(saved, checkpoint)

        print(
            f"SKIPPED COMPLETED: {name} "
            f"seed {seed} ({args.split})",
            flush=True,
        )

        return

    started = time.perf_counter()

    all_scores = []
    all_labels = []

    pooled_confusion = np.zeros(
        (3, 3), dtype=np.int64
    )

    pooled_loss = 0.0

    per_meeting = []

    print(
        f"\n{name.upper()} seed={seed} "
        f"split={args.split} "
        f"epoch={checkpoint['epoch']}",
        flush=True,
    )

    for index, meeting in enumerate(
        splits[args.split], start=1
    ):

        ds = dataset_for(
            name,
            args.split,
            meeting,
            args.verify_hashes,
        )

        require(
            ds.pca_hash == PCA_HASH,
            f"{meeting}: PCA provenance mismatch",
        )

        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )

        cm, scores, labels, loss_sum = (
            evaluate_loader(model, loader)
        )

        with np.load(
            LABELS / f"{meeting}_frame_labels.npz",
            allow_pickle=False,
        ) as reference:

            expected = reference["labels"][
                reference["valid_mask"].astype(bool)
            ]

        require(
            np.array_equal(labels, expected),
            f"{meeting}: frame or label order mismatch",
        )

        result = metrics_from_predictions(
            cm,
            scores,
            labels,
            loss_sum,
        )

        result["meeting"] = meeting

        per_meeting.append(result)

        pooled_confusion += cm
        pooled_loss += loss_sum

        all_scores.append(scores)
        all_labels.append(labels)

        print(
            f"  {index:02d}/12 {meeting} | "
            f"AP={result['overlap_ap']:.4f} | "
            f"F1={result['overlap_f1']:.4f}",
            flush=True,
        )

        del ds, loader

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)

    require(
        len(labels) == EXPECTED_VALID[args.split],
        "Incorrect pooled valid-frame count",
    )

    result = metrics_from_predictions(
        pooled_confusion,
        scores,
        labels,
        pooled_loss,
    )

    result.update({
        "model": name,
        "seed": seed,
        "split": args.split,
        "best_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": checkpoint_hash,
        "pca_sha256": PCA_HASH,
        "batch_size": args.batch_size,
        "cpu_threads": args.cpu_threads,
        "feature_hash_verification":
            args.verify_hashes,
        "checkpoint_selection":
            "development overlap AP",
        "test_used_for_model_selection": False,
        "per_meeting": per_meeting,
        "total_seconds":
            time.perf_counter() - started,
        "development_verified": False,
    })

    if args.split == "development":

        result["development_abs_errors"] = (
            verify_development(result, checkpoint)
        )

        result["development_verified"] = True

    # Write into a temporary directory, then publish
    # only after the complete result has been saved.
    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = Path(tempfile.mkdtemp(
        prefix=f".seed{seed}_partial_",
        dir=destination.parent,
    ))

    scores_path = temporary / "overlap_scores.npz"

    np.savez_compressed(
        scores_path,
        overlap_scores=scores.astype(np.float32),
        reference_labels=labels.astype(np.int8),
        meeting_ids=np.asarray(splits[args.split]),
        meeting_frame_counts=np.asarray([
            row["valid_frames"]
            for row in per_meeting
        ]),
    )

    result["scores_sha256"] = sha256_file(
        scores_path
    )

    write_json(
        temporary / "result.json",
        result,
    )

    require(
        not destination.exists(),
        f"Output already exists: {destination}",
    )

    temporary.rename(destination)

    print(
        f"COMPLETE: {name} seed {seed} | "
        f"AP={result['overlap_ap']:.6f} | "
        f"F1={result['overlap_f1']:.6f} | "
        f"MacroF1={result['macro_f1']:.6f} | "
        f"Frames={result['valid_frames']:,}",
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
        choices=tuple(MODEL_SPECS),
        default=list(MODEL_SPECS),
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
        "--preflight",
        action="store_true",
    )

    parser.add_argument(
        "--confirm-test",
        action="store_true",
    )

    parser.add_argument(
        "--verify-hashes",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.split == "test" and not args.confirm_test:

        parser.error(
            "Test evaluation requires --confirm-test"
        )

    require(
        args.batch_size > 0
        and args.cpu_threads > 0,
        "Invalid batch size or CPU threads",
    )

    torch.set_num_threads(args.cpu_threads)

    splits = read_official_splits()

    for name in args.models:

        for seed in args.seeds:

            evaluate_run(
                name,
                seed,
                args,
                splits,
            )

    print(
        "\nALL REQUESTED VALIDATIONS COMPLETED",
        flush=True,
    )


if __name__ == "__main__":

    main()
