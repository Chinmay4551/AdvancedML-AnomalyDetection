
from pathlib import Path
import argparse
import sys
import random
import json

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import MaskedTimeSeriesTransformer


# ---------------- CONFIGURATION ----------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MASK_RATIO = 0.15
SEED = 42

CHECKPOINT_DIR = (
    PROJECT_ROOT / "results" / "checkpoints"
)

HISTORY_DIR = (
    PROJECT_ROOT / "results" / "training_history"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- MASK GENERATION ----------------

def create_mask(batch, mask_ratio):
    batch_size, seq_len, _ = batch.shape

    mask = (
        torch.rand(
            batch_size,
            seq_len,
            device=batch.device
        ) < mask_ratio
    )

    # Ensure every sequence contains at least one mask
    empty_rows = ~mask.any(dim=1)
    mask[empty_rows, 0] = True

    return mask


# ---------------- LOSS FUNCTION ----------------

def masked_mse(predictions, targets, mask):
    squared_error = (predictions - targets).square()

    expanded_mask = (
        mask.unsqueeze(-1)
        .expand_as(squared_error)
    )

    return squared_error[expanded_mask].mean()


# ---------------- TRAINING ----------------


def run_epoch(
    model,
    loader,
    optimizer=None,
    validation_seed=12345
):
    training = optimizer is not None

    model.train(training)

    total_squared_error = 0.0
    total_masked_values = 0

    # Reinitialize the validation generator every epoch.
    # This ensures identical masks for identical batches.
    generator = None

    if not training:
        generator = torch.Generator(
            device=DEVICE
        ).manual_seed(validation_seed)

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:
        for batch in loader:
            batch = batch.to(DEVICE)

            batch_size, seq_len, features = batch.shape

            if training:
                mask = create_mask(batch, MASK_RATIO)

            else:
                mask = torch.rand(
                    batch_size,
                    seq_len,
                    generator=generator,
                    device=DEVICE
                ) < MASK_RATIO

                empty_rows = ~mask.any(dim=1)
                mask[empty_rows, 0] = True

            predictions = model(batch, mask)

            expanded_mask = (
                mask.unsqueeze(-1)
                .expand_as(batch)
            )

            squared_errors = (
                predictions - batch
            ).square()

            masked_errors = squared_errors[expanded_mask]

            loss = masked_errors.mean()

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_squared_error += masked_errors.sum().item()
            total_masked_values += masked_errors.numel()

    return total_squared_error / total_masked_values



# ---------------- MAIN ----------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel",
        type=str,
        required=True,
        help="NASA telemetry channel, e.g. A-2"
    )

    args = parser.parse_args()
    channel = args.channel

    set_seed(SEED)

    train_dataset = TelemetryDataset(
        channel=channel,
        split="train",
        version="v2"
    )

    val_dataset = TelemetryDataset(
        channel=channel,
        split="val",
        version="v2"
    )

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

    input_dim = train_dataset.windows.shape[-1]

    model = MaskedTimeSeriesTransformer(
        input_dim=input_dim
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{channel}_masked_transformer_v3.pt"
    )

    history_path = (
        HISTORY_DIR
        / f"{channel}_masked_transformer_v3.json"
    )

    best_val_loss = float("inf")
    history = []

    print("\n===== MULTI-CHANNEL TRAINING =====")
    print("Channel:", channel)
    print("Device:", DEVICE)
    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))
    print("Input features:", input_dim)

    for epoch in range(1, EPOCHS + 1):

        train_loss = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(history, file, indent=2)

    print("\nTraining finished.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)


if __name__ == "__main__":
    main()
