
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CHANNEL = "A-1"
WINDOW_SIZE = 100
TRAIN_RATIO = 0.8

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def create_windows(data, window_size):
    """
    Convert a continuous time series into overlapping windows.

    Input:  (time_steps, features)
    Output: (num_windows, window_size, features)
    """
    if len(data) < window_size:
        raise ValueError("Not enough observations for windowing")

    windows = np.lib.stride_tricks.sliding_window_view(
        data,
        window_shape=window_size,
        axis=0
    )

    # Convert from (num_windows, features, window_size)
    # to (num_windows, window_size, features)
    return windows.transpose(0, 2, 1).copy()


def main():
    train_full = np.load(
        RAW_DIR / "train" / f"{CHANNEL}.npy"
    )

    test = np.load(
        RAW_DIR / "test" / f"{CHANNEL}.npy"
    )

    # Chronological train/validation split
    split_index = int(len(train_full) * TRAIN_RATIO)

    train = train_full[:split_index]
    val = train_full[split_index:]

    # Fit normalization using training observations only
    mean = train.mean(axis=0)
    std = train.std(axis=0)

    # Avoid division by zero for constant features
    safe_std = np.where(std < 1e-8, 1.0, std)

    train_scaled = (train - mean) / safe_std
    val_scaled = (val - mean) / safe_std
    test_scaled = (test - mean) / safe_std

    # Generate windows within each split
    train_windows = create_windows(
        train_scaled, WINDOW_SIZE
    )

    val_windows = create_windows(
        val_scaled, WINDOW_SIZE
    )

    test_windows = create_windows(
        test_scaled, WINDOW_SIZE
    )

    # Save arrays for model training
    np.save(
        PROCESSED_DIR / f"{CHANNEL}_train.npy",
        train_windows.astype(np.float32)
    )

    np.save(
        PROCESSED_DIR / f"{CHANNEL}_val.npy",
        val_windows.astype(np.float32)
    )

    np.save(
        PROCESSED_DIR / f"{CHANNEL}_test.npy",
        test_windows.astype(np.float32)
    )

    # Preserve normalization parameters
    np.savez(
        PROCESSED_DIR / f"{CHANNEL}_scaler.npz",
        mean=mean,
        std=safe_std
    )

    print("\n===== PREPROCESSING COMPLETE =====")
    print(f"Channel: {CHANNEL}")

    print(f"\nRaw training observations: {len(train)}")
    print(f"Raw validation observations: {len(val)}")
    print(f"Raw testing observations: {len(test)}")

    print("\nWindow shapes:")
    print("Training:", train_windows.shape)
    print("Validation:", val_windows.shape)
    print("Testing:", test_windows.shape)

    print("\nFiles saved to:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
