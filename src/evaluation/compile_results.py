
from pathlib import Path
import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_ROOT = PROJECT_ROOT / "results"

OUTPUT_ROOT = RESULTS_ROOT / "final_analysis"

CHANNELS = ["A-2", "A-3", "A-4", "A-5"]

DEVELOPMENT_CHANNELS = {"A-2", "A-3"}
EVALUATION_CHANNELS = {"A-4", "A-5"}


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {
    "Transformer": {
        "directory": "anomaly_detection_v2",
        "metrics_key": "primary_feature_metrics",
        "events_key": "primary_feature_event_metrics",
        "parameters": 70297,
    },

    "LSTM": {
        "directory": "anomaly_detection_lstm",
        "metrics_key": "primary_feature_metrics",
        "events_key": "primary_feature_events",
        "parameters": 118649,
    },

    "Contrastive": {
        "directory": "anomaly_detection_contrastive",
        "metrics_key": "point_metrics",
        "events_key": "event_metrics",
        "parameters": 47584,
    },
}


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):
    if not path.exists():
        print(f"WARNING: Missing file: {path}")
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# EXTRACT RESULTS
# ============================================================

def extract_result(channel, model_name, config):

    path = (
        RESULTS_ROOT
        / config["directory"]
        / channel
        / f"{channel}_metrics.json"
    )

    data = load_json(path)

    if data is None:
        return None

    point_metrics = data.get(
        config["metrics_key"], {}
    )

    event_metrics = data.get(
        config["events_key"], {}
    )

    if channel in DEVELOPMENT_CHANNELS:
        split_type = "Development"
    elif channel in EVALUATION_CHANNELS:
        split_type = "Evaluation"
    else:
        split_type = "Other"

    return {
        "channel": channel,
        "split_type": split_type,
        "model": model_name,

        "precision": point_metrics.get(
            "precision", np.nan
        ),

        "recall": point_metrics.get(
            "recall", np.nan
        ),

        "f1": point_metrics.get(
            "f1", np.nan
        ),

        "auprc": point_metrics.get(
            "auprc", np.nan
        ),

        "predicted_points": point_metrics.get(
            "predicted_anomalous_points",
            point_metrics.get(
                "predicted_points", np.nan
            )
        ),

        "actual_points": point_metrics.get(
            "actual_anomalous_points",
            point_metrics.get(
                "actual_points", np.nan
            )
        ),

        "event_precision": event_metrics.get(
            "event_precision", np.nan
        ),

        "event_recall": event_metrics.get(
            "event_recall", np.nan
        ),

        "event_f1": event_metrics.get(
            "event_f1", np.nan
        ),

        "predicted_events": event_metrics.get(
            "predicted_events", np.nan
        ),

        "parameters": config["parameters"],
    }


# ============================================================
# COMPILE ALL RESULTS
# ============================================================

def compile_results(channels):

    rows = []

    for channel in channels:
        for model_name, config in MODELS.items():

            result = extract_result(
                channel,
                model_name,
                config
            )

            if result is not None:
                rows.append(result)

    if not rows:
        raise RuntimeError(
            "No model results were found."
        )

    return pd.DataFrame(rows)


# ============================================================
# AGGREGATED STATISTICS
# ============================================================

def summarize_results(df):

    metrics = [
        "precision",
        "recall",
        "f1",
        "auprc",
        "event_precision",
        "event_recall",
        "predicted_events",
    ]

    summary = (
        df.groupby(
            ["split_type", "model"],
            as_index=False
        )[metrics]
        .mean()
    )

    counts = (
        df.groupby(
            ["split_type", "model"]
        )["channel"]
        .nunique()
        .reset_index(name="channels_evaluated")
    )

    return summary.merge(
        counts,
        on=["split_type", "model"]
    )


# ============================================================
# PER-CHANNEL WINNERS
# ============================================================

def find_winners(df):

    rows = []

    for channel, group in df.groupby("channel"):

        for metric in ["f1", "auprc"]:

            valid = group.dropna(
                subset=[metric]
            )

            if valid.empty:
                continue

            winner = valid.loc[
                valid[metric].idxmax()
            ]

            rows.append({
                "channel": channel,
                "split_type": winner["split_type"],
                "metric": metric,
                "winning_model": winner["model"],
                "value": winner[metric],
            })

    return pd.DataFrame(rows)


# ============================================================
# PLOTS
# ============================================================

def plot_metric(df, metric, output_dir):

    pivot = df.pivot_table(
        index="channel",
        columns="model",
        values=metric,
        aggfunc="mean"
    )

    pivot = pivot.reindex(
        columns=list(MODELS.keys())
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75
    )

    ax.set_title(
        f"NASA Telemetry: {metric.upper()} Comparison"
    )

    ax.set_xlabel("Telemetry channel")
    ax.set_ylabel(metric.upper())

    ax.set_ylim(
        bottom=0,
        top=1.0 if metric in ["f1", "auprc"] else None
    )

    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    output_path = (
        output_dir / f"{metric}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    print("Plot saved:", output_path)


# ============================================================
# GPU EFFICIENCY
# ============================================================

def compile_efficiency(df, channel):

    path = (
        RESULTS_ROOT
        / "efficiency_benchmark"
        / channel
        / "efficiency_summary.csv"
    )

    if not path.exists():
        print(
            f"WARNING: No efficiency benchmark for {channel}"
        )
        return None

    efficiency = pd.read_csv(path)

    model_mapping = {
        "transformer": "Transformer",
        "lstm": "LSTM",
        "contrastive": "Contrastive",
    }

    efficiency["model"] = (
        efficiency["model"]
        .map(model_mapping)
    )

    accuracy = df[
        df["channel"] == channel
    ][[
        "model",
        "f1",
        "auprc",
        "precision",
        "recall"
    ]]

    merged = accuracy.merge(
        efficiency,
        on="model",
        how="inner"
    )

    return merged


# ============================================================
# RESEARCH NOTES
# ============================================================

def save_research_notes(output_dir):

    notes = {
        "development_channels": sorted(
            DEVELOPMENT_CHANNELS
        ),

        "evaluation_channels": sorted(
            EVALUATION_CHANNELS
        ),

        "evaluation_protocol": {
            "threshold": "99.5th percentile of validation scores",
            "transformer_score": "primary sensor masked MSE",
            "lstm_score": "primary sensor reconstruction MSE",
            "contrastive_score": "KNN cosine distance",
        },

        "limitations": [
            "A-2 and A-3 were used during method development.",
            "A-4 and A-5 contain limited labeled anomaly events.",
            "A-5 has only 42 validation windows.",
            "A-5 contrastive checkpoint uses final-epoch selection.",
            "Transformer A-5 uses missing-coverage repair.",
            "Models use different anomaly score definitions.",
            "Event precision is based on overlap of predicted intervals.",
            "GPU measurements are repeated-batch microbenchmarks.",
            "The method does not yet establish significance across many channels."
        ]
    }

    path = output_dir / "research_notes.json"

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            notes,
            file,
            indent=2
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Consolidate NASA anomaly detection results"
    )

    parser.add_argument(
        "--channels",
        nargs="+",
        default=CHANNELS
    )

    parser.add_argument(
        "--efficiency-channel",
        default="A-4"
    )

    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== COMPILE RESULTS =====")
    print("Channels:", args.channels)

    df = compile_results(
        args.channels
    )

    # --------------------------------------------------------
    # SAVE COMPLETE RESULTS
    # --------------------------------------------------------

    all_path = (
        OUTPUT_ROOT / "model_comparison_all_channels.csv"
    )

    df.to_csv(
        all_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE DEVELOPMENT / EVALUATION SPLITS
    # --------------------------------------------------------

    for split_type in ["Development", "Evaluation"]:

        subset = df[
            df["split_type"] == split_type
        ]

        path = (
            OUTPUT_ROOT
            / f"{split_type.lower()}_results.csv"
        )

        subset.to_csv(
            path,
            index=False
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = summarize_results(df)

    summary_path = (
        OUTPUT_ROOT / "model_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # WINNERS
    # --------------------------------------------------------

    winners = find_winners(df)

    winners_path = (
        OUTPUT_ROOT / "channel_winners.csv"
    )

    winners.to_csv(
        winners_path,
        index=False
    )

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    plot_metric(
        df,
        "f1",
        OUTPUT_ROOT
    )

    plot_metric(
        df,
        "auprc",
        OUTPUT_ROOT
    )

    # --------------------------------------------------------
    # EFFICIENCY
    # --------------------------------------------------------

    efficiency = compile_efficiency(
        df,
        args.efficiency_channel
    )

    if efficiency is not None:

        efficiency_path = (
            OUTPUT_ROOT
            / "accuracy_efficiency_comparison.csv"
        )

        efficiency.to_csv(
            efficiency_path,
            index=False
        )

    save_research_notes(
        OUTPUT_ROOT
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n===== MODEL COMPARISON =====")

    display_cols = [
        "channel",
        "split_type",
        "model",
        "precision",
        "recall",
        "f1",
        "auprc"
    ]

    print(
        df[display_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== MACRO-AVERAGE SUMMARY =====")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nResults saved to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
