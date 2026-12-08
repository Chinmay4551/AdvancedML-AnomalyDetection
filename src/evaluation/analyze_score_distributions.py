
from pathlib import Path
import sys
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset

from src.evaluation.anomaly_scoring_contrastive import (
    load_model,
    extract_representations,
    score_embeddings,
    aggregate_window_scores,
    REFERENCE_STRIDE,
    THRESHOLD_QUANTILE,
)


OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "score_distribution_analysis"
)


def summarize(scores, threshold):
    return {
        "count": int(len(scores)),
        "minimum": float(np.min(scores)),
        "median": float(np.median(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p95": float(np.quantile(scores, 0.95)),
        "p99": float(np.quantile(scores, 0.99)),
        "maximum": float(np.max(scores)),
        "fraction_above_threshold": float(
            np.mean(scores > threshold)
        ),
    }


def plot_distributions(
    channel,
    train_scores,
    val_scores,
    test_scores,
    threshold,
    output_dir
):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        train_scores,
        bins=60,
        density=True,
        alpha=0.35,
        label="Training-reference scores"
    )

    ax.hist(
        val_scores,
        bins=60,
        density=True,
        alpha=0.35,
        label="Validation scores"
    )

    ax.hist(
        test_scores,
        bins=60,
        density=True,
        alpha=0.35,
        label="Test scores"
    )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label="Validation threshold"
    )

    ax.set_title(
        f"NASA {channel}: Contrastive Score Distributions"
    )
    ax.set_xlabel("KNN cosine-distance anomaly score")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    path = output_dir / f"{channel}_score_distributions.png"
    plt.savefig(path, dpi=200)
    plt.close(fig)

    print("Distribution plot saved:", path)


def get_scores(model, dataset, reference_bank):
    embeddings = extract_representations(
        model,
        dataset
    )

    window_scores = score_embeddings(
        embeddings,
        reference_bank
    )

    window_size = dataset.windows.shape[1]

    point_scores, counts = aggregate_window_scores(
        window_scores,
        window_size
    )

    return point_scores


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel",
        required=True
    )

    args = parser.parse_args()
    channel = args.channel

    output_dir = OUTPUT_ROOT / channel
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== CONTRASTIVE DISTRIBUTION ANALYSIS =====")
    print("Channel:", channel)

    train_dataset = TelemetryDataset(
        channel=channel,
        split="train",
        version="v2"
    )

    val_dataset = TelemetryDataset(
        channel=channel,
        split="val",
        version="v2"
    )

    test_dataset = TelemetryDataset(
        channel=channel,
        split="test",
        version="v2"
    )

    input_dim = train_dataset.windows.shape[-1]

    model = load_model(
        channel,
        input_dim
    )

    # Build the same reference bank as the
    # existing contrastive anomaly-scoring script.
    reference_indices = np.arange(
        0,
        len(train_dataset),
        REFERENCE_STRIDE
    )

    reference_dataset = torch.utils.data.Subset(
        train_dataset,
        reference_indices.tolist()
    )

    reference_bank = extract_representations(
        model,
        reference_dataset
    )

    print("Reference bank size:", len(reference_bank))

    print("\nScoring training data...")
    train_scores = get_scores(
        model,
        train_dataset,
        reference_bank
    )

    print("Scoring validation data...")
    val_scores = get_scores(
        model,
        val_dataset,
        reference_bank
    )

    threshold = float(
        np.quantile(
            val_scores,
            THRESHOLD_QUANTILE
        )
    )

    print("Scoring test data...")
    test_scores = get_scores(
        model,
        test_dataset,
        reference_bank
    )

    summaries = {
        "channel": channel,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "validation_threshold": threshold,
        "reference_bank_size": len(reference_bank),
        "train": summarize(train_scores, threshold),
        "validation": summarize(val_scores, threshold),
        "test_unlabeled": summarize(test_scores, threshold),
    }

    print("\n===== SCORE STATISTICS =====")

    for split in ["train", "validation", "test_unlabeled"]:
        print(f"\n{split.upper()}")

        for key, value in summaries[split].items():
            print(f"{key}: {value}")

    print("\nValidation threshold:", threshold)

    print(
        "\nNOTE: Training-reference scores are optimistic "
        "because some training windows are also included "
        "in the reference bank."
    )

    json_path = output_dir / f"{channel}_distribution_stats.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summaries,
            file,
            indent=2
        )

    plot_distributions(
        channel,
        train_scores,
        val_scores,
        test_scores,
        threshold,
        output_dir
    )

    print("\nAnalysis completed.")
    print("Statistics saved:", json_path)


if __name__ == "__main__":
    main()
