
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

csv_path = (
    ROOT / "results" / "anomaly_detection" / "A-1_scores.csv"
)

df = pd.read_csv(csv_path)

normal = df[df["label"] == 0]
anomaly = df[df["label"] == 1]

print("\n===== SCORE DIAGNOSTICS =====")

print("\nDataset:")
print("Total points:", len(df))
print("Normal points:", len(normal))
print("Anomalous points:", len(anomaly))

print("\nAll-feature scores:")
print("Normal median:", normal["score_all"].median())
print("Anomaly median:", anomaly["score_all"].median())

print("Normal mean:", normal["score_all"].mean())
print("Anomaly mean:", anomaly["score_all"].mean())

print("\nPrimary sensor scores:")
print("Normal median:", normal["score_primary"].median())
print("Anomaly median:", anomaly["score_primary"].median())

print("\nTop 10 highest anomaly scores:")
print(
    df.nlargest(10, "score_all")[
        [
            "time_step",
            "score_all",
            "score_primary",
            "label",
            "score_count",
        ]
    ].to_string(index=False)
)

print("\nScoring coverage correlation:")
print(
    df[["score_all", "score_count"]]
    .corr()
    .iloc[0, 1]
)

print("\nPrediction confusion counts:")

tp = ((df["prediction"] == 1) & (df["label"] == 1)).sum()
fp = ((df["prediction"] == 1) & (df["label"] == 0)).sum()
fn = ((df["prediction"] == 0) & (df["label"] == 1)).sum()
tn = ((df["prediction"] == 0) & (df["label"] == 0)).sum()

print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("True negatives:", tn)

print("\nAnomaly prevalence:")
print(f"{df['label'].mean() * 100:.3f}%")
