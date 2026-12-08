
from pathlib import Path
import argparse
import ast
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "results" / "statistical_baseline"

TRAIN_RATIO = 0.8
THRESHOLD_QUANTILE = 0.995


def load_labels(channel, length):
    metadata = pd.read_csv(
        RAW_DIR / "labeled_anomalies.csv"
    )

    rows = metadata[
        metadata["chan_id"] == channel
    ]

    if rows.empty:
        raise ValueError(f"No labels found for {channel}")

    labels = np.zeros(length, dtype=np.int32)
    intervals = []

    for _, row in rows.iterrows():
        sequences = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in sequences:
            start, end = int(start), int(end)

            if not (0 <= start <= end < length):
                raise ValueError("Invalid anomaly interval")

            labels[start:end + 1] = 1
            intervals.append((start, end))

    return labels, intervals


def evaluate_channel(channel):
    full_train = np.load(
        RAW_DIR / "train" / f"{channel}.npy"
    )

    test = np.load(
        RAW_DIR / "test" / f"{channel}.npy"
    )

    split = int(len(full_train) * TRAIN_RATIO)

    train = full_train[:split, 0]
    val = full_train[split:, 0]
    test_signal = test[:, 0]

    # Fit the normal reference using training data only.
    reference = float(np.median(train))

    # Absolute deviations from normal behavior.
    val_scores = np.abs(val - reference)
    test_scores = np.abs(test_signal - reference)

    # Select threshold without test labels.
    threshold = float(
        np.quantile(val_scores, THRESHOLD_QUANTILE)
    )

    predictions = (test_scores > threshold).astype(int)

    labels, intervals = load_labels(
        channel, len(test_signal)
    )

    point_metrics = {
        "precision": float(
            precision_score(
                labels, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                labels, predictions, zero_division=0
            )
        ),
        "auprc": float(
            average_precision_score(labels, test_scores)
        ),
        "predicted_points": int(predictions.sum()),
        "actual_points": int(labels.sum()),
    }

    # At least one alarm inside an interval counts
    # as a detected ground-truth event.
    detected_events = sum(
        bool(predictions[start:end + 1].any())
        for start, end in intervals
    )

    event_recall = (
        detected_events / len(intervals)
        if intervals else 0.0
    )

    result = {
        "channel": channel,
        "reference_median": reference,
        "threshold": threshold,
        "point_metrics": point_metrics,
        "detected_events": detected_events,
        "true_events": len(intervals),
        "event_recall": event_recall,
    }

    channel_dir = OUTPUT_DIR / channel
    channel_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "time_step": np.arange(len(test_signal)),
        "score": test_scores,
        "label": labels,
        "prediction": predictions,
    }).to_csv(
        channel_dir / "scores.csv",
        index=False
    )

    with open(
        channel_dir / "metrics.json", "w",
        encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)

    print(f"\n===== {channel} STATISTICAL BASELINE =====")
    print("Training median:", reference)
    print("Validation threshold:", threshold)

    for name, value in point_metrics.items():
        print(f"{name}: {value}")

    print("Detected events:", detected_events)
    print("True events:", len(intervals))
    print("Event recall:", event_recall)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel", required=True
    )

    args = parser.parse_args()
    evaluate_channel(args.channel)


if __name__ == "__main__":
    main()
