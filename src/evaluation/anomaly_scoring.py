
from pathlib import Path
import sys
import ast
import json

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
from src.models.masked_transformer import MaskedTimeSeriesTransformer


# ---------------- CONFIGURATION ----------------

CHANNEL = "A-1"
BATCH_SIZE = 32
MASK_RATIO = 0.15
SEED = 42
THRESHOLD_QUANTILE = 0.995

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "anomaly_detection"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / f"{CHANNEL}_masked_transformer.pt"
)


# ---------------- LOAD MODEL ----------------

def load_model():
    model = MaskedTimeSeriesTransformer().to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ---------------- ANOMALY SCORING ----------------

@torch.inference_mode()
def calculate_scores(model, split):
    dataset = TelemetryDataset(CHANNEL, split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Windows have stride 1 in our preprocessing.
    window_size = dataset.windows.shape[1]
    total_points = len(dataset) + window_size - 1

    score_sum_all = np.zeros(total_points, dtype=np.float64)
    score_sum_primary = np.zeros(total_points, dtype=np.float64)
    counts = np.zeros(total_points, dtype=np.int64)

    # Repeatable random masks.
    generator = torch.Generator().manual_seed(SEED)

    window_offset = 0

    for batch in loader:
        batch_size, seq_len, _ = batch.shape

        mask = torch.rand(
            batch_size,
            seq_len,
            generator=generator,
        ) < MASK_RATIO

        # Guarantee every original time point gets scored.
        # This also raises the effective masking ratio slightly.
        mask[:, 0] = True
        mask[:, -1] = True

        batch = batch.to(DEVICE)
        mask_gpu = mask.to(DEVICE)

        predictions = model(batch, mask_gpu)

        squared_error = (predictions - batch).square()

        # Reconstruction error for all 25 features.
        all_errors = (
            squared_error.mean(dim=-1)
            .cpu()
            .numpy()
        )

        # Reconstruction error for the primary sensor.
        primary_errors = (
            squared_error[:, :, 0]
            .cpu()
            .numpy()
        )

        mask_np = mask.numpy()

        # Map each window position to its original time index.
        starts = np.arange(
            window_offset,
            window_offset + batch_size,
        )

        positions = (
            starts[:, None] +
            np.arange(seq_len)[None, :]
        )

        selected_positions = positions[mask_np]

        np.add.at(
            score_sum_all,
            selected_positions,
            all_errors[mask_np],
        )

        np.add.at(
            score_sum_primary,
            selected_positions,
            primary_errors[mask_np],
        )

        np.add.at(
            counts,
            selected_positions,
            1,
        )

        window_offset += batch_size

    if np.any(counts == 0):
        raise RuntimeError("Some time points were not scored.")

    scores_all = score_sum_all / counts
    scores_primary = score_sum_primary / counts

    return scores_all, scores_primary, counts


# ---------------- GROUND TRUTH ----------------

def load_test_labels(total_points):
    csv_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "labeled_anomalies.csv"
    )

    labels_df = pd.read_csv(csv_path)

    rows = labels_df[
        labels_df["chan_id"] == CHANNEL
    ]

    labels = np.zeros(total_points, dtype=np.int32)
    intervals = []

    for _, row in rows.iterrows():
        sequences = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in sequences:
            start, end = int(start), int(end)

            if not (0 <= start <= end < total_points):
                raise ValueError("Invalid anomaly interval")

            # Published intervals interpreted as inclusive.
            labels[start:end + 1] = 1
            intervals.append((start, end))

    return labels, intervals


# ---------------- EVALUATION ----------------

def evaluate_predictions(labels, scores, threshold):
    predictions = (scores > threshold).astype(np.int32)

    return {
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "auprc": float(
            average_precision_score(labels, scores)
        ),
        "predicted_anomalous_points": int(predictions.sum()),
        "actual_anomalous_points": int(labels.sum()),
    }, predictions


def plot_scores(scores, threshold, intervals):
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        scores,
        label="All-feature anomaly score",
        linewidth=0.8,
    )

    ax.axhline(
        threshold,
        color="orange",
        linestyle="--",
        label="Validation threshold",
    )

    for i, (start, end) in enumerate(intervals):
        ax.axvspan(
            start,
            end,
            color="red",
            alpha=0.2,
            label="Ground-truth anomaly" if i == 0 else None,
        )

    ax.set_title(f"NASA {CHANNEL}: Transformer Anomaly Scores")
    ax.set_xlabel("Original test time step")
    ax.set_ylabel("Reconstruction error")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    output = RESULTS_DIR / f"{CHANNEL}_anomaly_scores.png"
    plt.savefig(output, dpi=200)
    plt.show()

    print("Plot saved to:", output)


# ---------------- MAIN ----------------

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("\n===== ANOMALY DETECTION =====")
    print("Channel:", CHANNEL)
    print("Device:", DEVICE)

    model = load_model()

    print("\nScoring validation data...")
    val_all, val_primary, val_counts = calculate_scores(
        model, "val"
    )

    # The threshold is fixed from validation scores,
    # without consulting test anomaly labels.
    threshold = float(
        np.quantile(val_all, THRESHOLD_QUANTILE)
    )

    primary_threshold = float(
        np.quantile(val_primary, THRESHOLD_QUANTILE)
    )

    print("Validation threshold:", threshold)
    print("Primary sensor threshold:", primary_threshold)

    print("\nScoring test data...")
    test_all, test_primary, test_counts = calculate_scores(
        model, "test"
    )

    labels, intervals = load_test_labels(len(test_all))

    metrics, predictions = evaluate_predictions(
        labels, test_all, threshold
    )

    print("\n===== ALL-FEATURE TEST METRICS =====")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    # Diagnostic only, not the primary model selection result.
    primary_metrics, _ = evaluate_predictions(
        labels, test_primary, primary_threshold
    )

    print("\n===== PRIMARY SENSOR DIAGNOSTIC =====")
    for name, value in primary_metrics.items():
        print(f"{name}: {value}")

    print("\nScoring coverage:")
    print("Minimum:", test_counts.min())
    print("Maximum:", test_counts.max())
    print("Mean:", test_counts.mean())

    output_df = pd.DataFrame({
        "time_step": np.arange(len(test_all)),
        "score_all": test_all,
        "score_primary": test_primary,
        "label": labels,
        "prediction": predictions,
        "score_count": test_counts,
    })

    output_df.to_csv(
        RESULTS_DIR / f"{CHANNEL}_scores.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / f"{CHANNEL}_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "channel": CHANNEL,
                "threshold_quantile": THRESHOLD_QUANTILE,
                "all_feature_threshold": threshold,
                "primary_threshold": primary_threshold,
                "all_feature_metrics": metrics,
                "primary_feature_diagnostic": primary_metrics,
            },
            file,
            indent=2,
        )

    plot_scores(test_all, threshold, intervals)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
