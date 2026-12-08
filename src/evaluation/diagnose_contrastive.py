
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", required=True)
    args = parser.parse_args()

    channel = args.channel

    results_dir = (
        PROJECT_ROOT
        / "results"
        / "anomaly_detection_contrastive"
        / channel
    )

    scores_df = pd.read_csv(
        results_dir / f"{channel}_scores.csv"
    )

    with open(
        results_dir / f"{channel}_metrics.json",
        "r",
        encoding="utf-8"
    ) as file:
        metrics = json.load(file)

    scores = scores_df["score"].to_numpy()
    labels = scores_df["label"].to_numpy()

    threshold = metrics["threshold"]

    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]

    print(f"\n===== {channel} CONTRASTIVE DIAGNOSIS =====")

    print("\nValidation threshold:", threshold)
    print("Test score minimum:", scores.min())
    print("Test score median:", np.median(scores))
    print("Test score maximum:", scores.max())

    print("\nNormal test scores:")
    print("Median:", np.median(normal_scores))
    print("95th percentile:", np.quantile(normal_scores, 0.95))
    print("99th percentile:", np.quantile(normal_scores, 0.99))
    print("Maximum:", normal_scores.max())

    print("\nAnomalous test scores:")
    print("Median:", np.median(anomaly_scores))
    print("Minimum:", anomaly_scores.min())
    print("Maximum:", anomaly_scores.max())

    normal_alarm_rate = np.mean(
        normal_scores > threshold
    )

    anomaly_detection_rate = np.mean(
        anomaly_scores > threshold
    )

    print("\n===== THRESHOLD BEHAVIOR =====")
    print(
        "Normal points above threshold:",
        f"{normal_alarm_rate * 100:.2f}%"
    )
    print(
        "Anomalous points above threshold:",
        f"{anomaly_detection_rate * 100:.2f}%"
    )

    print(
        "\nDiagnostic only. Do not select a new threshold "
        "using these test labels."
    )


if __name__ == "__main__":
    main()
