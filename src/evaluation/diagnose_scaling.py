
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

CHANNEL = "A-1"

train = np.load(RAW_DIR / "train" / f"{CHANNEL}.npy")
test = np.load(RAW_DIR / "test" / f"{CHANNEL}.npy")

scaler = np.load(
    PROCESSED_DIR / f"{CHANNEL}_scaler.npz"
)

mean = scaler["mean"]
std = scaler["std"]

scores = pd.read_csv(
    ROOT / "results" / "anomaly_detection"
    / f"{CHANNEL}_scores.csv"
)

# Examine features with small training standard deviations.
train_values = train[:2304]
scaled_test = (test - mean) / std

stats = pd.DataFrame({
    "feature": np.arange(train.shape[1]),
    "train_std": train_values.std(axis=0),
    "scaler_std": std,
    "train_unique": [
        len(np.unique(train_values[:, i]))
        for i in range(train.shape[1])
    ],
    "max_abs_scaled_test": np.abs(
        scaled_test
    ).max(axis=0),
})

print("\n===== FEATURE SCALING ANALYSIS =====")
print(
    stats.sort_values(
        "max_abs_scaled_test",
        ascending=False
    ).to_string(index=False)
)

# Inspect the largest false-positive scores.
false_positives = scores[
    (scores["label"] == 0) &
    (scores["prediction"] == 1)
].nlargest(5, "score_all")

print("\n===== TOP FIVE FALSE POSITIVES =====")

for _, row in false_positives.iterrows():
    t = int(row["time_step"])

    print(f"\nTime step: {t}")
    print(f"Anomaly score: {row['score_all']:.6f}")

    active = np.flatnonzero(test[t] != 0)

    for feature in active:
        print(
            f"Feature {feature:2d}: "
            f"raw={test[t, feature]:.4f}, "
            f"scaled={scaled_test[t, feature]:.4f}"
        )

print("\n===== PRIMARY SENSOR AROUND ANOMALY =====")

for t in [4689, 4690, 4700, 4730, 4774, 4775]:
    print(
        f"t={t}: raw={test[t, 0]:.6f}, "
        f"scaled={scaled_test[t, 0]:.6f}, "
        f"score={scores.loc[t, 'score_primary']:.6f}"
    )
