
from pathlib import Path
import sys
import ast
import json
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.lstm_autoencoder import LSTMAutoencoder


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
THRESHOLD_QUANTILE = 0.995

HIDDEN_DIM = 64
LATENT_DIM = 32
NUM_LAYERS = 2


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(channel, input_dim):

    path = (
        PROJECT_ROOT
        / "results"
        / "checkpoints"
        / f"{channel}_lstm_autoencoder.pt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        num_layers=NUM_LAYERS
    ).to(DEVICE)

    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    print("Checkpoint loaded:", path)

    return model


# ============================================================
# RECONSTRUCTION SCORING
# ============================================================

@torch.inference_mode()
def calculate_scores(model, channel, split):

    dataset = TelemetryDataset(
        channel=channel,
        split=split,
        version="v2"
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    window_size = dataset.windows.shape[1]
    total_points = len(dataset) + window_size - 1

    score_sum_all = np.zeros(total_points)
    score_sum_primary = np.zeros(total_points)
    counts = np.zeros(total_points, dtype=np.int64)

    window_offset = 0

    for batch in loader:

        batch = batch.to(DEVICE)

        reconstructed = model(batch)
        squared_error = (reconstructed - batch).square()

        all_errors = (
            squared_error.mean(dim=-1)
            .cpu()
            .numpy()
        )

        primary_errors = (
            squared_error[:, :, 0]
            .cpu()
            .numpy()
        )

        batch_size, seq_len = all_errors.shape

        starts = np.arange(
            window_offset,
            window_offset + batch_size
        )

        positions = (
            starts[:, None]
            + np.arange(seq_len)[None, :]
        )

        # Every window position contributes a score.
        np.add.at(
            score_sum_all,
            positions.ravel(),
            all_errors.ravel()
        )

        np.add.at(
            score_sum_primary,
            positions.ravel(),
            primary_errors.ravel()
        )

        np.add.at(
            counts,
            positions.ravel(),
            1
        )

        window_offset += batch_size

    if np.any(counts == 0):
        raise RuntimeError("Some time steps were not scored.")

    return (
        score_sum_all / counts,
        score_sum_primary / counts,
        counts
    )


# ============================================================
# LABELS AND METRICS
# ============================================================

def load_labels(channel, total_points):

    metadata = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "raw"
        / "labeled_anomalies.csv"
    )

    rows = metadata[metadata["chan_id"] == channel]

    if rows.empty:
        raise ValueError(f"No labels found for {channel}")

    labels = np.zeros(total_points, dtype=np.int32)
    intervals = []

    for _, row in rows.iterrows():

        sequences = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in sequences:

            start, end = int(start), int(end)

            if not (0 <= start <= end < total_points):
                raise ValueError(
                    f"Invalid interval: {start}, {end}"
                )

            labels[start:end + 1] = 1
            intervals.append((start, end))

    return labels, intervals


def evaluate(labels, scores, threshold):

    predictions = (scores > threshold).astype(np.int32)

    metrics = {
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
            average_precision_score(labels, scores)
        ),
        "predicted_points": int(predictions.sum()),
        "actual_points": int(labels.sum())
    }

    return metrics, predictions


def evaluate_events(predictions, intervals):

    indices = np.flatnonzero(predictions)

    groups = (
        np.split(
            indices,
            np.where(np.diff(indices) > 1)[0] + 1
        )
        if len(indices)
        else []
    )

    predicted_events = [
        (int(g[0]), int(g[-1]))
        for g in groups if len(g)
    ]

    detected = sum(
        bool(predictions[start:end + 1].any())
        for start, end in intervals
    )

    matched = sum(
        any(
            ps <= te and pe >= ts
            for ts, te in intervals
        )
        for ps, pe in predicted_events
    )

    precision = (
        matched / len(predicted_events)
        if predicted_events else 0.0
    )

    recall = (
        detected / len(intervals)
        if intervals else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_events": len(intervals),
        "predicted_events": len(predicted_events),
        "detected_true_events": int(detected),
        "matched_predicted_events": int(matched),
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1)
    }


# ============================================================
# PLOTTING
# ============================================================

def plot_scores(
    channel,
    name,
    scores,
    threshold,
    intervals,
    output_dir
):

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(scores, linewidth=0.8, label=name)

    ax.axhline(
        threshold,
        linestyle="--",
        color="orange",
        label="Validation threshold"
    )

    for i, (start, end) in enumerate(intervals):
        ax.axvspan(
            start,
            end,
            color="red",
            alpha=0.2,
            label="True anomaly" if i == 0 else None
        )

    ax.set_title(f"{channel}: LSTM {name} anomaly scores")
    ax.set_xlabel("Test time step")
    ax.set_ylabel("Reconstruction MSE")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    output_path = (
        output_dir
        / f"{channel}_{name.replace(' ', '_')}.png"
    )

    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    print("Plot saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", required=True)
    args = parser.parse_args()

    channel = args.channel

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "anomaly_detection_lstm"
        / channel
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== LSTM ANOMALY DETECTION =====")
    print("Channel:", channel)
    print("Device:", DEVICE)

    val_dataset = TelemetryDataset(
        channel=channel,
        split="val",
        version="v2"
    )

    input_dim = val_dataset.windows.shape[-1]
    model = load_model(channel, input_dim)

    # Validation-only threshold calibration.
    print("\nScoring validation data...")

    val_all, val_primary, _ = calculate_scores(
        model, channel, "val"
    )

    threshold_all = float(
        np.quantile(val_all, THRESHOLD_QUANTILE)
    )

    threshold_primary = float(
        np.quantile(val_primary, THRESHOLD_QUANTILE)
    )

    print("All-feature threshold:", threshold_all)
    print("Primary threshold:", threshold_primary)

    print("\nScoring test data...")

    test_all, test_primary, counts = calculate_scores(
        model, channel, "test"
    )

    labels, intervals = load_labels(
        channel, len(test_all)
    )

    all_metrics, all_predictions = evaluate(
        labels, test_all, threshold_all
    )

    primary_metrics, primary_predictions = evaluate(
        labels, test_primary, threshold_primary
    )

    all_events = evaluate_events(
        all_predictions, intervals
    )

    primary_events = evaluate_events(
        primary_predictions, intervals
    )

    print("\n===== ALL-FEATURE METRICS =====")
    for key, value in all_metrics.items():
        print(f"{key}: {value}")

    print("\n===== PRIMARY SENSOR METRICS =====")
    for key, value in primary_metrics.items():
        print(f"{key}: {value}")

    print("\n===== ALL-FEATURE EVENT METRICS =====")
    for key, value in all_events.items():
        print(f"{key}: {value}")

    print("\n===== PRIMARY SENSOR EVENT METRICS =====")
    for key, value in primary_events.items():
        print(f"{key}: {value}")

    print("\nScoring coverage:")
    print("Minimum:", counts.min())
    print("Maximum:", counts.max())
    print("Mean:", counts.mean())

    # Save all time-step scores.
    csv_path = output_dir / f"{channel}_scores.csv"

    pd.DataFrame({
        "time_step": np.arange(len(test_all)),
        "score_all": test_all,
        "score_primary": test_primary,
        "label": labels,
        "prediction_all": all_predictions,
        "prediction_primary": primary_predictions,
        "score_count": counts
    }).to_csv(csv_path, index=False)

    # Save metrics and configuration.
    result = {
        "channel": channel,
        "model": "lstm_autoencoder",
        "preprocessing": "v2_original_scale",
        "threshold_quantile": THRESHOLD_QUANTILE,
        "all_feature_threshold": threshold_all,
        "primary_threshold": threshold_primary,
        "all_feature_metrics": all_metrics,
        "primary_feature_metrics": primary_metrics,
        "all_feature_events": all_events,
        "primary_feature_events": primary_events,
    }

    json_path = output_dir / f"{channel}_metrics.json"

    with open(
        json_path, "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)

    plot_scores(
        channel, "All features",
        test_all, threshold_all,
        intervals, output_dir
    )

    plot_scores(
        channel, "Primary sensor",
        test_primary, threshold_primary,
        intervals, output_dir
    )

    print("\n===== LSTM EVALUATION COMPLETED =====")
    print("Scores:", csv_path)
    print("Metrics:", json_path)


if __name__ == "__main__":
    main()
