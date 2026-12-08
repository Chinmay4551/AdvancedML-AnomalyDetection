
from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "anomaly_detection_v2"

scores = pd.read_csv(
    RESULTS / "A-1_scores.csv"
)

with open(
    RESULTS / "A-1_metrics.json",
    encoding="utf-8"
) as f:
    metrics = json.load(f)

primary_threshold = metrics["primary_threshold"]

labels_df = pd.read_csv(
    ROOT / "data" / "raw" / "labeled_anomalies.csv"
)

rows = labels_df[
    labels_df["chan_id"] == "A-1"
]

intervals = []

for _, row in rows.iterrows():
    intervals.extend(
        ast.literal_eval(row["anomaly_sequences"])
    )


def find_events(predictions):
    """
    Convert consecutive positive predictions into events.

    Example:
    [0, 1, 1, 0, 1] -> [(1, 2), (4, 4)]
    """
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


def evaluate_event_detection(predictions, name):
    predicted_events = find_events(predictions)

    detected_intervals = 0

    for start, end in intervals:
        detected = any(
            np.any(predictions[start:end + 1])
            for _ in [0]
        )

        if detected:
            detected_intervals += 1

    # Count predicted events overlapping any true interval.
    matched_predicted_events = 0

    for pred_start, pred_end in predicted_events:
        if any(
            pred_start <= true_end and
            pred_end >= true_start
            for true_start, true_end in intervals
        ):
            matched_predicted_events += 1

    event_recall = (
        detected_intervals / len(intervals)
        if intervals else 0.0
    )

    event_precision = (
        matched_predicted_events / len(predicted_events)
        if predicted_events else 0.0
    )

    print(f"\n===== {name} =====")
    print("True anomaly intervals:", len(intervals))
    print("Predicted events:", len(predicted_events))
    print("Detected true intervals:", detected_intervals)
    print("Matched predicted events:", matched_predicted_events)
    print("Event recall:", event_recall)
    print("Event precision:", event_precision)

    print("Predicted event locations:", predicted_events)


all_predictions = (
    scores["prediction"].to_numpy() == 1
)

primary_predictions = (
    scores["score_primary"].to_numpy()
    > primary_threshold
)

evaluate_event_detection(
    all_predictions,
    "ALL-FEATURE DETECTION"
)

evaluate_event_detection(
    primary_predictions,
    "PRIMARY-SENSOR DETECTION"
)
