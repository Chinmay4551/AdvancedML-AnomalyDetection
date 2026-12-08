
from pathlib import Path
import argparse

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_v2"

WINDOW_SIZE = 100
TRAIN_RATIO = 0.8


def create_windows(data, window_size):
    """
    Convert time-series data into overlapping windows.

    Input:  (time_steps, features)
    Output: (num_windows, window_size, features)
    """
    if len(data) < window_size:
        raise ValueError(
            f"Sequence length {len(data)} is smaller "
            f"than window size {window_size}"
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        data,
        window_shape=window_size,
        axis=0
    )

    return windows.transpose(0, 2, 1).copy()


def preprocess_channel(channel):
    print(f"\n===== PROCESSING CHANNEL {channel} =====")

    train_path = RAW_DIR / "train" / f"{channel}.npy"
    test_path = RAW_DIR / "test" / f"{channel}.npy"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train/test files for channel {channel}"
        )

    full_train = np.load(train_path)
    test = np.load(test_path)

    if full_train.ndim != 2 or test.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays for channel {channel}"
        )

    if full_train.shape[1] != test.shape[1]:
        raise ValueError(
            f"Feature mismatch for channel {channel}"
        )

    split_index = int(len(full_train) * TRAIN_RATIO)

    train = full_train[:split_index]
    val = full_train[split_index:]

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    output = OUTPUT_DIR / channel
    output.mkdir(parents=True, exist_ok=True)

    for name, data in splits.items():
        data = data.astype(np.float32)

        windows = create_windows(
            data,
            WINDOW_SIZE
        )

        output_file = output / f"{name}.npy"

        np.save(output_file, windows)

        print(f"{name}: {windows.shape}")

    print(f"Saved to: {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channels",
        nargs="+",
        default=["A-1", "A-2", "A-3", "A-4", "A-5"]
    )

    args = parser.parse_args()

    for channel in args.channels:
        preprocess_channel(channel)

    print("\nAll requested channels processed.")


if __name__ == "__main__":
    main()
