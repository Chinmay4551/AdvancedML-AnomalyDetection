
from pathlib import Path
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import MaskedTimeSeriesTransformer


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "A-1_masked_transformer.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MASK_RATIO = 0.15
SEED = 42


def create_fixed_mask(batch_size, seq_len, generator):
    mask = torch.rand(
        batch_size,
        seq_len,
        generator=generator
    ) < MASK_RATIO

    empty = ~mask.any(dim=1)
    mask[empty, 0] = True

    return mask


def main():
    dataset = TelemetryDataset("A-1", "val")

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False
    )

    model = MaskedTimeSeriesTransformer().to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    generator = torch.Generator().manual_seed(SEED)

    total_error = 0.0
    total_values = 0

    example = None

    with torch.no_grad():
        for batch in loader:
            batch_size, seq_len, features = batch.shape

            mask = create_fixed_mask(
                batch_size,
                seq_len,
                generator
            ).to(DEVICE)

            batch = batch.to(DEVICE)

            predictions = model(batch, mask)

            expanded_mask = mask.unsqueeze(-1).expand_as(batch)

            error = (
                (predictions - batch) ** 2
            )[expanded_mask]

            total_error += error.sum().item()
            total_values += error.numel()

            if example is None:
                example = (
                    batch[0].cpu().numpy(),
                    predictions[0].cpu().numpy(),
                    mask[0].cpu().numpy()
                )

    mse = total_error / total_values

    print("\n===== VALIDATION RECONSTRUCTION =====")
    print(f"Masked MSE: {mse:.6f}")

    original, reconstructed, mask = example

    feature = 1
    time = np.arange(len(original))

    plt.figure(figsize=(12, 5))

    plt.plot(
        time,
        original[:, feature],
        label="Original",
        linewidth=2
    )

    plt.scatter(
        time[mask],
        reconstructed[mask, feature],
        label="Predicted masked values",
        marker="x",
        color="red"
    )

    plt.title(
        f"A-1 Validation: Masked Reconstruction (Feature {feature})"
    )

    plt.xlabel("Time step within window")
    plt.ylabel("Standardized value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "A-1_reconstruction.png"
    plt.savefig(output, dpi=200)
    plt.show()

    print(f"Figure saved to: {output}")


if __name__ == "__main__":
    main()
