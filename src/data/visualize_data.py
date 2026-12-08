
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "A-1"

# Load the original data
train = np.load(DATA_DIR / "train" / f"{CHANNEL}.npy")
test = np.load(DATA_DIR / "test" / f"{CHANNEL}.npy")

# Read anomaly intervals
labels = pd.read_csv(DATA_DIR / "labeled_anomalies.csv")
channel_info = labels.loc[labels["chan_id"] == CHANNEL].iloc[0]

anomaly_intervals = ast.literal_eval(
    channel_info["anomaly_sequences"]
)

# Feature 0 is the primary telemetry measurement
train_signal = train[:, 0]
test_signal = test[:, 0]

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Training observations
axes[0].plot(train_signal, color="blue", linewidth=1)
axes[0].set_title(f"{CHANNEL} - Training Telemetry")
axes[0].set_xlabel("Time step")
axes[0].set_ylabel("Normalized sensor value")
axes[0].grid(alpha=0.3)

# Testing observations
axes[1].plot(
    test_signal,
    color="blue",
    linewidth=1,
    label="Sensor reading"
)

for i, (start, end) in enumerate(anomaly_intervals):
    axes[1].axvspan(
        start,
        end,
        color="red",
        alpha=0.25,
        label="Ground-truth anomaly" if i == 0 else None
    )

axes[1].set_title(f"{CHANNEL} - Testing Telemetry")
axes[1].set_xlabel("Time step")
axes[1].set_ylabel("Normalized sensor value")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

output_path = RESULTS_DIR / "A-1_telemetry.png"
plt.savefig(output_path, dpi=200)
plt.show()

print(f"Plot saved to: {output_path}")
