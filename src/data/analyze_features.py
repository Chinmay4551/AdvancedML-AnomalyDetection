
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

CHANNEL = "A-1"

train = np.load(DATA_DIR / "train" / f"{CHANNEL}.npy")
test = np.load(DATA_DIR / "test" / f"{CHANNEL}.npy")

print(f"\n===== FEATURE ANALYSIS: {CHANNEL} =====")

print(f"Training shape: {train.shape}")
print(f"Testing shape: {test.shape}")

results = []

for i in range(train.shape[1]):
    column = train[:, i]

    results.append({
        "Feature": i,
        "Min": np.min(column),
        "Max": np.max(column),
        "Mean": np.mean(column),
        "Std Dev": np.std(column),
        "Unique Values": len(np.unique(column)),
    })

df = pd.DataFrame(results)

print("\nTraining feature statistics:")
print(df.to_string(index=False))

constant_features = df.loc[
    df["Unique Values"] == 1, "Feature"
].tolist()

print("\nConstant features:", constant_features)

print(
    "Number of variable features:",
    train.shape[1] - len(constant_features)
)

# Compare primary sensor behavior in training and testing
print("\nPrimary sensor comparison:")

print("Train min:", np.min(train[:, 0]))
print("Train max:", np.max(train[:, 0]))
print("Train std:", np.std(train[:, 0]))

print("Test min:", np.min(test[:, 0]))
print("Test max:", np.max(test[:, 0]))
print("Test std:", np.std(test[:, 0]))
