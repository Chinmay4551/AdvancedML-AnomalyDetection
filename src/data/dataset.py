
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TelemetryDataset(Dataset):
    def __init__(
        self,
        channel="A-1",
        split="train",
        version="v2"
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")

        if version == "v1":
            path = (
                PROJECT_ROOT
                / "data"
                / "processed"
                / f"{channel}_{split}.npy"
            )

        elif version == "v2":
            path = (
                PROJECT_ROOT
                / "data"
                / "processed_v2"
                / channel
                / f"{split}.npy"
            )

        else:
            raise ValueError(f"Invalid version: {version}")

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        windows = np.load(path)

        if windows.ndim != 3:
            raise ValueError(
                "Expected [windows, time_steps, features]"
            )

        self.windows = torch.from_numpy(
            windows.astype(np.float32, copy=False)
        )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]


if __name__ == "__main__":
    channels = ["A-1", "A-2", "A-3", "A-4", "A-5"]

    for channel in channels:
        dataset = TelemetryDataset(
            channel=channel,
            split="train",
            version="v2"
        )

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False
        )

        batch = next(iter(loader))

        print(f"\nChannel: {channel}")
        print("Windows:", len(dataset))
        print("Batch shape:", batch.shape)
        print("NaN:", torch.isnan(batch).any().item())
        print("Infinity:", torch.isinf(batch).any().item())
