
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


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import MaskedTimeSeriesTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32
MASK_PERIOD = 7
THRESHOLD_QUANTILE = 0.995
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(channel, input_dim):

    checkpoint_path = (
        PROJECT_ROOT
        / "results"
        / "checkpoints"
        / f"{channel}_masked_transformer_v3.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = MaskedTimeSeriesTransformer(
        input_dim=input_dim
    ).to(DEVICE)

    state = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    print("Checkpoint loaded:", checkpoint_path)

    return model


# ============================================================
# DETERMINISTIC MASK GENERATION
# ============================================================

def create_deterministic_mask(
    batch_size,
    seq_len,
    window_offset,
    period=MASK_PERIOD
):
    """
    Create reproducible rotating masks.

    Each overlapping window has a different mask pattern.
    Every original time step receives at least one score
    because the first and last positions are always masked.

    This is an inference-time scoring policy, not the
    same mask distribution used for training.
    """

    starts = torch.arange(
        window_offset,
        window_offset + batch_size,
        dtype=torch.long
    ).unsqueeze(1)

    positions = torch.arange(
        seq_len,
        dtype=torch.long
    ).unsqueeze(0)

    mask = (
        (starts + 2 * positions) % period == 0
    )

    # Guarantee scoring coverage at sequence boundaries.
    mask[:, 0] = True
    mask[:, -1] = True

    return mask


# ============================================================
# ANOMALY SCORING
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

    # Assumes stride-1 windows.
    total_points = len(dataset) + window_size - 1

    score_sum_all = np.zeros(
        total_points,
        dtype=np.float64
    )

    score_sum_primary = np.zeros(
        total_points,
        dtype=np.float64
    )

    counts = np.zeros(
        total_points,
        dtype=np.int64
    )

    window_offset = 0

    for batch in loader:

        batch_size, seq_len, _ = batch.shape

        mask = create_deterministic_mask(
            batch_size=batch_size,
            seq_len=seq_len,
            window_offset=window_offset
        )

        batch = batch.to(DEVICE)
        mask_gpu = mask.to(DEVICE)

        predictions = model(
            batch,
            mask_gpu
        )

        squared_error = (
            predictions - batch
        ).square()

        # Reconstruction error averaged over all features.
        all_errors = (
            squared_error
            .mean(dim=-1)
            .cpu()
            .numpy()
        )

        # Reconstruction error for primary telemetry sensor.
        primary_errors = (
            squared_error[:, :, 0]
            .cpu()
            .numpy()
        )

        mask_np = mask.numpy()

        # Map each window position to an original time index.
        starts = np.arange(
            window_offset,
            window_offset + batch_size
        )

        positions = (
            starts[:, None]
            + np.arange(seq_len)[None, :]
        )

        selected_positions = positions[mask_np]

        np.add.at(
            score_sum_all,
            selected_positions,
            all_errors[mask_np]
        )

        np.add.at(
            score_sum_primary,
            selected_positions,
            primary_errors[mask_np]
        )

        np.add.at(
            counts,
            selected_positions,
            1
        )

        window_offset += batch_size

    if np.any(counts == 0):
        raise RuntimeError(
            f"Unscored time points in {channel} {split}"
        )

    scores_all = score_sum_all / counts
    scores_primary = score_sum_primary / counts

    return scores_all, scores_primary, counts


# ============================================================
# LOAD GROUND-TRUTH LABELS
# ============================================================

def load_test_labels(channel, total_points):

    csv_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "labeled_anomalies.csv"
    )

    labels_df = pd.read_csv(csv_path)

    rows = labels_df[
        labels_df["chan_id"] == channel
    ]

    if rows.empty:
        raise ValueError(
            f"No anomaly metadata found for {channel}"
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

            # Inclusive interval convention.
            labels[start:end + 1] = 1

            intervals.append(
                (start, end)
            )

    return labels, intervals


# ============================================================
# POINT-WISE METRICS
# ============================================================

def evaluate_predictions(labels, scores, threshold):

    predictions = (
        scores > threshold
    ).astype(np.int32)

    metrics = {
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "auprc": float(
            average_precision_score(
                labels,
                scores
            )
        ),

        "predicted_anomalous_points": int(
            predictions.sum()
        ),

        "actual_anomalous_points": int(
            labels.sum()
        )
    }

    return metrics, predictions


# ============================================================
# EVENT-LEVEL METRICS
# ============================================================

def find_events(predictions):

    indices = np.flatnonzero(predictions)

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1
    )

    return [
        (int(group[0]), int(group[-1]))
        for group in groups
    ]


def evaluate_events(predictions, intervals):

    predicted_events = find_events(predictions)

    detected_true_events = sum(
        bool(predictions[start:end + 1].any())
        for start, end in intervals
    )

    matched_predicted_events = sum(
        any(
            pred_start <= true_end
            and pred_end >= true_start
            for true_start, true_end in intervals
        )
        for pred_start, pred_end in predicted_events
    )

    event_recall = (
        detected_true_events / len(intervals)
        if intervals else 0.0
    )

    event_precision = (
        matched_predicted_events / len(predicted_events)
        if predicted_events else 0.0
    )

    event_f1 = (
        2 * event_precision * event_recall
        / (event_precision + event_recall)
        if event_precision + event_recall > 0
        else 0.0
    )

    return {
        "true_anomaly_events": len(intervals),
        "predicted_events": len(predicted_events),
        "detected_true_events": int(
            detected_true_events
        ),
        "matched_predicted_events": int(
            matched_predicted_events
        ),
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
    output_dir,
    score_name
):

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        scores,
        linewidth=0.8,
        label=f"{score_name} anomaly score"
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
            label=(
                "Ground-truth anomaly"
                if i == 0 else None
            )
        )

    ax.set_title(
        f"NASA {channel}: V3 {score_name} Anomaly Scores"
    )

    ax.set_xlabel("Original test time step")
    ax.set_ylabel("Reconstruction error")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    filename = (
        f"{channel}_primary_scores.png"
        if score_name == "Primary sensor"
        else f"{channel}_anomaly_scores.png"
    )

    output_path = output_dir / filename

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close(fig)

    print("Plot saved to:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "V3 deterministic masked Transformer "
            "anomaly detection"
        )
    )

    parser.add_argument(
        "--channel",
        type=str,
        required=True,
        help="NASA telemetry channel, e.g. A-2"
    )

    args = parser.parse_args()

    channel = args.channel

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "anomaly_detection_v3"
        / channel
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== V3 ANOMALY DETECTION =====")
    print("Channel:", channel)
    print("Device:", DEVICE)
    print("Mask period:", MASK_PERIOD)

    val_dataset = TelemetryDataset(
        channel=channel,
        split="val",
        version="v2"
    )

    input_dim = val_dataset.windows.shape[-1]

    print("Input features:", input_dim)

    model = load_model(
        channel,
        input_dim
    )

    # --------------------------------------------------------
    # VALIDATION SCORING
    # --------------------------------------------------------

    print("\nScoring validation data...")

    val_all, val_primary, val_counts = calculate_scores(
        model,
        channel,
        "val"
    )

    threshold_all = float(
        np.quantile(
            val_all,
            THRESHOLD_QUANTILE
        )
    )

    threshold_primary = float(
        np.quantile(
            val_primary,
            THRESHOLD_QUANTILE
        )
    )

    print("All-feature threshold:", threshold_all)
    print("Primary sensor threshold:", threshold_primary)

    # --------------------------------------------------------
    # TEST SCORING
    # --------------------------------------------------------

    print("\nScoring test data...")

    test_all, test_primary, test_counts = calculate_scores(
        model,
        channel,
        "test"
    )

    labels, intervals = load_test_labels(
        channel,
        len(test_all)
    )

    # --------------------------------------------------------
    # ALL-FEATURE EVALUATION
    # --------------------------------------------------------

    metrics_all, predictions_all = evaluate_predictions(
        labels,
        test_all,
        threshold_all
    )

    events_all = evaluate_events(
        predictions_all,
        intervals
    )

    print("\n===== ALL-FEATURE POINT METRICS =====")

    for name, value in metrics_all.items():
        print(f"{name}: {value}")

    print("\n===== ALL-FEATURE EVENT METRICS =====")

    for name, value in events_all.items():
        print(f"{name}: {value}")

    # --------------------------------------------------------
    # PRIMARY SENSOR EVALUATION
    # --------------------------------------------------------

    metrics_primary, predictions_primary = evaluate_predictions(
        labels,
        test_primary,
        threshold_primary
    )

    events_primary = evaluate_events(
        predictions_primary,
        intervals
    )

    print("\n===== PRIMARY SENSOR POINT METRICS =====")

    for name, value in metrics_primary.items():
        print(f"{name}: {value}")

    print("\n===== PRIMARY SENSOR EVENT METRICS =====")

    for name, value in events_primary.items():
        print(f"{name}: {value}")

    # --------------------------------------------------------
    # SCORING COVERAGE
    # --------------------------------------------------------

    print("\n===== SCORING COVERAGE =====")
    print("Validation minimum:", val_counts.min())
    print("Validation maximum:", val_counts.max())
    print("Test minimum:", test_counts.min())
    print("Test maximum:", test_counts.max())
    print("Test mean:", test_counts.mean())

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    output_df = pd.DataFrame({
        "time_step": np.arange(len(test_all)),
        "score_all": test_all,
        "score_primary": test_primary,
        "label": labels,
        "prediction": predictions_all,
        "prediction_primary": predictions_primary,
        "score_count": test_counts
    })

    csv_path = (
        output_dir / f"{channel}_scores.csv"
    )

    output_df.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE METRICS JSON
    # --------------------------------------------------------

    results = {
        "channel": channel,
        "model": "masked_transformer_v3",
        "preprocessing": "v2_original_scale",
        "scoring_method": "deterministic_rotating_mask",
        "mask_period": MASK_PERIOD,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "all_feature_threshold": threshold_all,
        "primary_threshold": threshold_primary,
        "all_feature_metrics": metrics_all,
        "all_feature_event_metrics": events_all,
        "primary_feature_metrics": metrics_primary,
        "primary_feature_event_metrics": events_primary,
        "validation_coverage": {
            "minimum": int(val_counts.min()),
            "maximum": int(val_counts.max()),
            "mean": float(val_counts.mean())
        },
        "test_coverage": {
            "minimum": int(test_counts.min()),
            "maximum": int(test_counts.max()),
            "mean": float(test_counts.mean())
        }
    }

    json_path = (
        output_dir / f"{channel}_metrics.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    plot_scores(
        channel,
        test_all,
        threshold_all,
        intervals,
        output_dir,
        "All-feature"
    )

    plot_scores(
        channel,
        test_primary,
        threshold_primary,
        intervals,
        output_dir,
        "Primary sensor"
    )

    print("\n===== V3 EVALUATION COMPLETED =====")
    print("Scores saved to:", csv_path)
    print("Metrics saved to:", json_path)


if __name__ == "__main__":
    main()
