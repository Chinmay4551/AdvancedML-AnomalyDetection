
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import MaskedTimeSeriesTransformer


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MASK_RATIO = 0.15

CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def create_mask(batch, mask_ratio):
    """
    Create a random boolean mask over time steps.

    Shape: (batch_size, sequence_length)
    """
    batch_size, seq_len, _ = batch.shape

    mask = torch.rand(
        batch_size,
        seq_len,
        device=batch.device
    ) < mask_ratio

    # Ensure each sequence has at least one masked time step
    empty_rows = ~mask.any(dim=1)
    mask[empty_rows, 0] = True

    return mask


def masked_mse(predictions, targets, mask):
    """
    Compute MSE only at hidden time steps.
    """
    squared_error = (predictions - targets) ** 2

    expanded_mask = mask.unsqueeze(-1).expand_as(
        squared_error
    )

    return squared_error[expanded_mask].mean()


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in loader:
            batch = batch.to(DEVICE)

            mask = create_mask(batch, MASK_RATIO)

            predictions = model(batch, mask)

            loss = masked_mse(
                predictions,
                batch,
                mask
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch.size(0)

    return total_loss / len(loader.dataset)


def main():
    torch.manual_seed(42)

    train_dataset = TelemetryDataset("A-1", "train")
    val_dataset = TelemetryDataset("A-1", "val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = MaskedTimeSeriesTransformer().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    print(f"Training on: {DEVICE}")
    print(f"Training windows: {len(train_dataset)}")
    print(f"Validation windows: {len(val_dataset)}")

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model, train_loader, optimizer
        )

        val_loss = run_epoch(
            model, val_loader
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_DIR / "A-1_masked_transformer.pt"
            )

    print("\nTraining finished.")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
