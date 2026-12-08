
from pathlib import Path
import argparse
import sys
import random
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.lstm_autoencoder import LSTMAutoencoder


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SEED = 42

HIDDEN_DIM = 64
LATENT_DIM = 32
NUM_LAYERS = 2

CHECKPOINT_DIR = (
    PROJECT_ROOT / "results" / "checkpoints"
)

HISTORY_DIR = (
    PROJECT_ROOT / "results" / "training_history"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# TRAIN / VALIDATE
# ============================================================

def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_squared_error = 0.0
    total_values = 0

    with torch.set_grad_enabled(training):

        for batch in loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            loss = F.mse_loss(
                reconstructed,
                batch
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            total_squared_error += (
                F.mse_loss(
                    reconstructed,
                    batch,
                    reduction="sum"
                ).item()
            )

            total_values += batch.numel()

    return total_squared_error / total_values


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train LSTM Autoencoder on NASA telemetry"
    )

    parser.add_argument(
        "--channel",
        type=str,
        required=True,
        help="NASA telemetry channel, e.g. A-2"
    )

    args = parser.parse_args()
    channel = args.channel

    set_seed(SEED)

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        num_layers=NUM_LAYERS
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{channel}_lstm_autoencoder.pt"
    )

    history_path = (
        HISTORY_DIR
        / f"{channel}_lstm_autoencoder.json"
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    print("\n===== LSTM AUTOENCODER TRAINING =====")
    print("Channel:", channel)
    print("Device:", DEVICE)
    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))
    print("Input features:", input_dim)
    print("Trainable parameters:", parameter_count)
    print("Epochs:", EPOCHS)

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
            "train_loss": float(train_loss),
            "val_loss": float(val_loss)
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    results = {
        "model": "lstm_autoencoder",
        "channel": channel,
        "preprocessing": "v2_original_scale",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "num_layers": NUM_LAYERS,
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "history": history
    }

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=2
        )

    print("\n===== TRAINING COMPLETED =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)


if __name__ == "__main__":
    main()
