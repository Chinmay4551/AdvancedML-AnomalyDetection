
from pathlib import Path
import sys
import argparse
import json

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import (
    MaskedTimeSeriesTransformer
)

from src.evaluation import anomaly_scoring_v2 as scoring_v2
from src.evaluation import anomaly_scoring_v3 as scoring_v3


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

THRESHOLD_QUANTILE = 0.995

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "scoring_comparison"
)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(channel, version, input_dim):

    checkpoint = (
        PROJECT_ROOT
        / "results"
        / "checkpoints"
        / f"{channel}_masked_transformer_{version}.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint}"
        )

    model = MaskedTimeSeriesTransformer(
        input_dim=input_dim
    ).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    channel,
    checkpoint_version,
    masking_method,
    input_dim
):

    print(
        f"\nCheckpoint: {checkpoint_version} | "
        f"Masking: {masking_method}"
    )

    model = load_checkpoint(
        channel,
        checkpoint_version,
        input_dim
    )

    if masking_method == "random":
        scoring_function = scoring_v2.calculate_scores

    elif masking_method == "deterministic":
        scoring_function = scoring_v3.calculate_scores

    else:
        raise ValueError(
            f"Unknown masking method: {masking_method}"
        )

    # --------------------------------------------------------
    # VALIDATION SCORING
    # --------------------------------------------------------

    val_all, val_primary, _ = scoring_function(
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

    # --------------------------------------------------------
    # TEST SCORING
    # --------------------------------------------------------

    test_all, test_primary, counts = scoring_function(
        model,
        channel,
        "test"
    )

    labels, intervals = scoring_v3.load_test_labels(
        channel,
        len(test_all)
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics_all, predictions_all = (
        scoring_v3.evaluate_predictions(
            labels,
            test_all,
            threshold_all
        )
    )

    metrics_primary, predictions_primary = (
        scoring_v3.evaluate_predictions(
            labels,
            test_primary,
            threshold_primary
        )
    )

    events_all = scoring_v3.evaluate_events(
        predictions_all,
        intervals
    )

    events_primary = scoring_v3.evaluate_events(
        predictions_primary,
        intervals
    )

    experiment_name = (
        f"{checkpoint_version}_{masking_method}"
    )

    experiment_dir = (
        OUTPUT_DIR
        / channel
        / experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # SAVE TIME-SERIES SCORES
    # --------------------------------------------------------

    scores_df = pd.DataFrame({
        "time_step": np.arange(len(test_all)),
        "score_all": test_all,
        "score_primary": test_primary,
        "label": labels,
        "prediction_all": predictions_all,
        "prediction_primary": predictions_primary,
        "score_count": counts,
    })

    scores_df.to_csv(
        experiment_dir / "scores.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAVE DETAILED METRICS
    # --------------------------------------------------------

    result = {
        "channel": channel,
        "checkpoint_version": checkpoint_version,
        "masking_method": masking_method,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "threshold_all": threshold_all,
        "threshold_primary": threshold_primary,
        "all_feature_metrics": metrics_all,
        "primary_metrics": metrics_primary,
        "all_feature_events": events_all,
        "primary_events": events_primary,
        "scoring_coverage": {
            "min": int(counts.min()),
            "max": int(counts.max()),
            "mean": float(counts.mean())
        }
    }

    with open(
        experiment_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # SUMMARY ROW
    # --------------------------------------------------------

    summary = {
        "channel": channel,
        "checkpoint": checkpoint_version,
        "masking": masking_method,

        "all_precision": metrics_all["precision"],
        "all_recall": metrics_all["recall"],
        "all_f1": metrics_all["f1"],
        "all_auprc": metrics_all["auprc"],

        "primary_precision": metrics_primary["precision"],
        "primary_recall": metrics_primary["recall"],
        "primary_f1": metrics_primary["f1"],
        "primary_auprc": metrics_primary["auprc"],

        "primary_event_precision": (
            events_primary["event_precision"]
        ),
        "primary_event_recall": (
            events_primary["event_recall"]
        ),
        "primary_event_f1": (
            events_primary["event_f1"]
        ),
        "primary_predicted_events": (
            events_primary["predicted_events"]
        )
    }

    print(
        f"Primary F1: {summary['primary_f1']:.6f}"
    )
    print(
        f"Primary AUPRC: {summary['primary_auprc']:.6f}"
    )
    print(
        f"Predicted events: "
        f"{summary['primary_predicted_events']}"
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare V2/V3 checkpoints under "
            "random and deterministic masking"
        )
    )

    parser.add_argument(
        "--channel",
        required=True,
        type=str
    )

    args = parser.parse_args()
    channel = args.channel

    print("\n====================================")
    print("CONTROLLED SCORING COMPARISON")
    print("====================================")
    print("Channel:", channel)
    print("Device:", DEVICE)

    dataset = TelemetryDataset(
        channel=channel,
        split="val",
        version="v2"
    )

    input_dim = dataset.windows.shape[-1]

    experiments = [
        ("v2", "random"),
        ("v3", "random"),
        ("v2", "deterministic"),
        ("v3", "deterministic"),
    ]

    results = []

    for checkpoint_version, masking_method in experiments:

        result = run_experiment(
            channel=channel,
            checkpoint_version=checkpoint_version,
            masking_method=masking_method,
            input_dim=input_dim
        )

        results.append(result)

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary_df = pd.DataFrame(results)

    channel_dir = OUTPUT_DIR / channel
    channel_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        channel_dir / "comparison_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY COMPARISON
    # --------------------------------------------------------

    print("\n====================================")
    print("FINAL PRIMARY SENSOR COMPARISON")
    print("====================================")

    columns = [
        "checkpoint",
        "masking",
        "primary_precision",
        "primary_recall",
        "primary_f1",
        "primary_auprc",
        "primary_predicted_events"
    ]

    print(
        summary_df[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nComparison saved to:", summary_path)


if __name__ == "__main__":
    main()
