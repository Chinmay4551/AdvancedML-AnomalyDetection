
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

test = np.load(
    ROOT / "data" / "raw" / "test" / "A-1.npy"
)

start = 4690
end = 4774

region = test[start:end + 1]

print("\n===== A-1 ANOMALY INTERVAL =====")

print("Interval length:", len(region))

primary = region[:, 0]

print("\nPrimary sensor:")
print("Minimum:", primary.min())
print("Maximum:", primary.max())
print("Mean:", primary.mean())
print("Unique values:", np.unique(primary))

# Find points different from normal training value.
baseline = 0.999

deviations = np.where(
    np.abs(primary - baseline) > 0.01
)[0]

print("\nSignificant deviations:", len(deviations))

print("Deviation time steps:")
print((deviations + start).tolist())

print("\n===== FEATURE COMPARISON =====")

before = test[start - 100:start]
during = test[start:end + 1]
after = test[end + 1:end + 101]

for feature in range(test.shape[1]):
    print(
        f"Feature {feature:02d} | "
        f"Before: {before[:, feature].mean():.4f} | "
        f"During: {during[:, feature].mean():.4f} | "
        f"After: {after[:, feature].mean():.4f}"
    )
