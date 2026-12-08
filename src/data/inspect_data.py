
from pathlib import Path

import numpy as np
import pandas as pd


# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Select the first spacecraft telemetry channel
CHANNEL = "A-1"

# Load training and testing data
train_data = np.load(DATA_DIR / "train" / f"{CHANNEL}.npy")
test_data = np.load(DATA_DIR / "test" / f"{CHANNEL}.npy")

# Load anomaly labels
labels = pd.read_csv(DATA_DIR / "labeled_anomalies.csv")

# Display dataset information
print("\n===== NASA TELEMETRY DATASET =====")

print(f"\nChannel: {CHANNEL}")

print(f"Training shape: {train_data.shape}")
print(f"Testing shape: {test_data.shape}")

print(f"\nData type: {train_data.dtype}")
print(f"Number of features: {train_data.shape[1]}")

print("\nFirst five training observations:")
print(train_data[:5])

print("\nMissing values:")
print(f"Training: {np.isnan(train_data).sum()}")
print(f"Testing: {np.isnan(test_data).sum()}")

print("\n===== ANOMALY LABELS =====")

channel_labels = labels[labels["chan_id"] == CHANNEL]

print(channel_labels.to_string(index=False))
