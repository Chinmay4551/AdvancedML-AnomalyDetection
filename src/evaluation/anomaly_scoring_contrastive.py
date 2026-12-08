
from pathlib import Path
import sys
import ast
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
from src.models.contrastive_encoder import ContrastiveEncoder


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
REFERENCE_STRIDE = 10
K_NEIGHBORS = 5
THRESHOLD_QUANTILE = 0.995

HIDDEN_DIM = 64
REPRESENTATION_DIM = 64
PROJECTION_DIM = 32


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(channel, input_dim):

    checkpoint = (
        PROJECT_ROOT
        / "results"
        / "checkpoints"
        / f"{channel}_contrastive_encoder.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    model = ContrastiveEncoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        representation_dim=REPRESENTATION_DIM,
        projection_dim=PROJECTION_DIM
    ).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    print("Checkpoint loaded:", checkpoint)

    return model


# ============================================================
# EXTRACT REPRESENTATIONS
# ============================================================

@torch.inference_mode()
def extract_representations(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    embeddings = []

    for batch in loader:

        batch = batch.to(DEVICE)

        # Use encoder representations, not projection outputs.
        representation = model.encode(batch)

        representation = F.normalize(
            representation,
            p=2,
            dim=-1
        )

        embeddings.append(
            representation.cpu().numpy()
        )

    return np.concatenate(
        embeddings,
        axis=0
    ).astype(np.float32)


# ============================================================
# NEAREST-NORMAL-NEIGHBOR SCORING
# ============================================================

def score_embeddings(embeddings, reference_bank):

    reference_tensor = torch.from_numpy(
        reference_bank
    ).to(DEVICE)

    scores = []

    k = min(
        K_NEIGHBORS,
        reference_tensor.shape[0]
    )

    if k < 1:
        raise RuntimeError("Empty normal reference bank")

    for start in range(
        0,
        len(embeddings),
        BATCH_SIZE
    ):

        batch = torch.from_numpy(
            embeddings[start:start + BATCH_SIZE]
        ).to(DEVICE)

        # Both embeddings and references are normalized.
        similarity = batch @ reference_tensor.T

        nearest_similarity = torch.topk(
            similarity,
            k=k,
            dim=1
        ).values

        # Higher value means more dissimilar to normal data.
        anomaly_score = (
            1.0 - nearest_similarity.mean(dim=1)
        )

        scores.append(
            anomaly_score.cpu().numpy()
        )

    return np.concatenate(scores)


# ============================================================
# WINDOW SCORES -> ORIGINAL TIME STEPS
# ============================================================

def aggregate_window_scores(
    window_scores,
    window_size
):
    """
    Each stride-1 window contributes its anomaly score
    to every original time step that it covers.

    Uses cumulative sums for efficient aggregation.
    """

    n_windows = len(window_scores)
    total_points = n_windows + window_size - 1

    score_diff = np.zeros(
        total_points + 1,
        dtype=np.float64
    )

    count_diff = np.zeros(
        total_points + 1,
        dtype=np.int64
    )

    starts = np.arange(n_windows)
    ends = starts + window_size

    np.add.at(
        score_diff,
        starts,
        window_scores
    )

    np.add.at(
        score_diff,
        ends,
        -window_scores
    )

    np.add.at(
        count_diff,
        starts,
        1
    )

    np.add.at(
        count_diff,
        ends,
        -1
    )

    score_sums = np.cumsum(
        score_diff[:-1]
    )

    counts = np.cumsum(
        count_diff[:-1]
    )

    if np.any(counts == 0):
        raise RuntimeError(
            "Some original time steps have no scores."
        )

    return score_sums / counts, counts


# ============================================================
# LABELS
# ============================================================

def load_labels(channel, total_points):

    metadata = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "raw"
        / "labeled_anomalies.csv"
    )

    rows = metadata[
        metadata["chan_id"] == channel
    ]

    if rows.empty:
        raise ValueError(
            f"No anomaly labels found for {channel}"
        )

    labels = np.zeros(
        total_points,
        dtype=np.int32
    )

    intervals = []

    for _, row in rows.iterrows():

        sequences = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in sequences:

            start = int(start)
            end = int(end)

            if not (0 <= start <= end < total_points):
                raise ValueError(
                    f"Invalid anomaly interval: {start}, {end}"
                )

            labels[start:end + 1] = 1
            intervals.append((start, end))

    return labels, intervals


# ============================================================
# EVALUATION
# ============================================================

def evaluate_points(labels, scores, threshold):

    predictions = (
        scores > threshold
    ).astype(np.int32)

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
            average_precision_score(
                labels, scores
            )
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
        (int(group[0]), int(group[-1]))
        for group in groups if len(group)
    ]

    detected_events = sum(
        bool(predictions[start:end + 1].any())
        for start, end in intervals
    )

    matched_events = sum(
        any(
            ps <= te and pe >= ts
            for ts, te in intervals
        )
        for ps, pe in predicted_events
    )

    event_precision = (
        matched_events / len(predicted_events)
        if predicted_events else 0.0
    )

    event_recall = (
        detected_events / len(intervals)
        if intervals else 0.0
    )

    event_f1 = (
        2 * event_precision * event_recall
        / (event_precision + event_recall)
        if event_precision + event_recall
        else 0.0
    )

    return {
        "true_events": len(intervals),
        "predicted_events": len(predicted_events),
        "detected_true_events": int(detected_events),
        "matched_predicted_events": int(matched_events),
        "event_precision": float(event_precision),
        "event_recall": float(event_recall),
        "event_f1": float(event_f1)
    }


# ============================================================
# VISUALIZATION
# ============================================================

def plot_scores(
    channel,
    scores,
    threshold,
    intervals,
    output_dir
):

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        scores,
        linewidth=0.8,
        label="Contrastive anomaly score"
    )

    ax.axhline(
        threshold,
        color="orange",
        linestyle="--",
        label="Validation threshold"
    )

    for i, (start, end) in enumerate(intervals):
        ax.axvspan(
            start,
            end,
            color="red",
            alpha=0.2,
            label="Ground truth" if i == 0 else None
        )

    ax.set_title(
        f"NASA {channel}: Contrastive Anomaly Detection"
    )
    ax.set_xlabel("Test time step")
    ax.set_ylabel("Distance to normal representations")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    path = output_dir / f"{channel}_contrastive_scores.png"

    plt.savefig(path, dpi=200)
    plt.close(fig)

    print("Plot saved:", path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel",
        required=True
    )

    args = parser.parse_args()
    channel = args.channel

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "anomaly_detection_contrastive"
        / channel
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== CONTRASTIVE ANOMALY DETECTION =====")
    print("Channel:", channel)
    print("Device:", DEVICE)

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
    window_size = train_dataset.windows.shape[1]

    model = load_model(channel, input_dim)

    # Build reference bank using training data only.
    print("\nExtracting normal training representations...")

    reference_indices = np.arange(
        0,
        len(train_dataset),
        REFERENCE_STRIDE
    )

    reference_windows = torch.utils.data.Subset(
        train_dataset,
        reference_indices.tolist()
    )

    reference_bank = extract_representations(
        model,
        reference_windows
    )

    print("Reference bank size:", len(reference_bank))

    print("\nScoring validation windows...")

    val_embeddings = extract_representations(
        model,
        val_dataset
    )

    val_window_scores = score_embeddings(
        val_embeddings,
        reference_bank
    )

    val_scores, val_counts = aggregate_window_scores(
        val_window_scores,
        window_size
    )

    threshold = float(
        np.quantile(
            val_scores,
            THRESHOLD_QUANTILE
        )
    )

    print("Validation threshold:", threshold)

    print("\nScoring test windows...")

    test_embeddings = extract_representations(
        model,
        test_dataset
    )

    test_window_scores = score_embeddings(
        test_embeddings,
        reference_bank
    )

    test_scores, counts = aggregate_window_scores(
        test_window_scores,
        window_size
    )

    labels, intervals = load_labels(
        channel,
        len(test_scores)
    )

    metrics, predictions = evaluate_points(
        labels,
        test_scores,
        threshold
    )

    events = evaluate_events(
        predictions,
        intervals
    )

    print("\n===== POINT-WISE METRICS =====")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n===== EVENT-LEVEL METRICS =====")

    for key, value in events.items():
        print(f"{key}: {value}")

    print("\nScoring coverage:")
    print("Minimum:", counts.min())
    print("Maximum:", counts.max())
    print("Mean:", counts.mean())

    csv_path = output_dir / f"{channel}_scores.csv"

    pd.DataFrame({
        "time_step": np.arange(len(test_scores)),
        "score": test_scores,
        "label": labels,
        "prediction": predictions,
        "score_count": counts
    }).to_csv(csv_path, index=False)

    result = {
        "channel": channel,
        "model": "contrastive_encoder",
        "score_method": "knn_cosine_distance",
        "reference_stride": REFERENCE_STRIDE,
        "reference_bank_size": len(reference_bank),
        "k_neighbors": K_NEIGHBORS,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "threshold": threshold,
        "point_metrics": metrics,
        "event_metrics": events
    }

    json_path = output_dir / f"{channel}_metrics.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)

    plot_scores(
        channel,
        test_scores,
        threshold,
        intervals,
        output_dir
    )

    print("\n===== EVALUATION COMPLETED =====")
    print("Scores:", csv_path)
    print("Metrics:", json_path)


if __name__ == "__main__":
    main()
