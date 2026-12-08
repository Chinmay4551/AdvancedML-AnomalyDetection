
from pathlib import Path
import sys
import argparse
import random
import json
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Sampler


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.contrastive_encoder import ContrastiveEncoder
from src.training.contrastive_augmentations import (
    create_contrastive_views
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

TEMPERATURE = 0.2
SEED = 42
VALIDATION_SEED = 12345

HIDDEN_DIM = 64
REPRESENTATION_DIM = 64
PROJECTION_DIM = 32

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
# NON-OVERLAPPING WINDOW BATCH SAMPLER
# ============================================================

class NonOverlappingBatchSampler(Sampler):
    """
    Build batches from stride-1 windows.

    Within each batch, window start indices are
    at least window_size steps apart, so windows
    do not overlap.

    Different batches may contain overlapping windows,
    but those windows are never negatives in the
    same contrastive loss calculation.
    """

    def __init__(
        self,
        dataset_size,
        window_size,
        batch_size,
        shuffle=False
    ):
        self.dataset_size = dataset_size
        self.window_size = window_size
        self.batch_size = batch_size
        self.shuffle = shuffle

        if dataset_size < 2:
            raise ValueError(
                "Contrastive training requires at least "
                "two windows."
            )

        if window_size < 1 or batch_size < 2:
            raise ValueError(
                "Invalid window size or batch size."
            )

    def __iter__(self):

        offsets = list(
            range(
                min(self.window_size, self.dataset_size)
            )
        )

        if self.shuffle:
            random.shuffle(offsets)

        for offset in offsets:

            indices = list(
                range(
                    offset,
                    self.dataset_size,
                    self.window_size
                )
            )

            # Each bucket contains non-overlapping windows.
            for start in range(
                0,
                len(indices),
                self.batch_size
            ):

                batch = indices[
                    start:start + self.batch_size
                ]

                # NT-Xent requires at least two
                # distinct original windows.
                if len(batch) >= 2:
                    yield batch

    def __len__(self):

        total = 0

        for offset in range(
            min(self.window_size, self.dataset_size)
        ):

            count = len(
                range(
                    offset,
                    self.dataset_size,
                    self.window_size
                )
            )

            full_batches = count // self.batch_size
            remainder = count % self.batch_size

            total += full_batches

            if remainder >= 2:
                total += 1

        return total


# ============================================================
# NT-XENT CONTRASTIVE LOSS
# ============================================================

def nt_xent_loss(z1, z2, temperature=TEMPERATURE):
    """
    Normalized temperature-scaled cross-entropy.

    z1, z2: [B, projection_dim]

    For each of the 2B embeddings:
        positive = other augmented view
        negatives = views of other batch samples
    """

    if z1.shape != z2.shape:
        raise ValueError(
            "The two projection batches must match."
        )

    batch_size = z1.size(0)

    if batch_size < 2:
        raise ValueError(
            "NT-Xent requires batch size >= 2."
        )

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    embeddings = torch.cat(
        [z1, z2],
        dim=0
    )

    similarity = (
        embeddings @ embeddings.T
    ) / temperature

    total = 2 * batch_size

    # Remove self-comparisons from the logits.
    diagonal = torch.eye(
        total,
        dtype=torch.bool,
        device=embeddings.device
    )

    similarity = similarity.masked_fill(
        diagonal,
        float("-inf")
    )

    # Positive for i is i+B, and vice versa.
    targets = (
        torch.arange(
            total,
            device=embeddings.device
        )
        + batch_size
    ) % total

    return F.cross_entropy(
        similarity,
        targets
    )


# ============================================================
# TRAIN / VALIDATE
# ============================================================

def run_epoch(
    model,
    loader,
    optimizer=None
):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_windows = 0

    # Validation views must be identical each epoch.
    # fork_rng restores the original random state after
    # validation, so training randomness is unaffected.
    devices = (
        [torch.cuda.current_device()]
        if DEVICE.type == "cuda"
        else []
    )

    random_context = (
        nullcontext()
        if training
        else torch.random.fork_rng(devices=devices)
    )

    with random_context:

        if not training:
            torch.manual_seed(VALIDATION_SEED)

            if DEVICE.type == "cuda":
                torch.cuda.manual_seed_all(
                    VALIDATION_SEED
                )

        with torch.set_grad_enabled(training):

            for batch in loader:

                batch = batch.to(
                    DEVICE,
                    dtype=torch.float32
                )

                view1, view2 = (
                    create_contrastive_views(batch)
                )

                _, z1 = model(view1)
                _, z2 = model(view2)

                loss = nt_xent_loss(
                    z1,
                    z2,
                    temperature=TEMPERATURE
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite contrastive loss."
                    )

                if training:
                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )

                    optimizer.step()

                n = batch.size(0)

                total_loss += loss.item() * n
                total_windows += n

    if total_windows == 0:
        raise RuntimeError(
            "No valid contrastive batches were processed."
        )

    return total_loss / total_windows


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train contrastive CNN on NASA telemetry"
        )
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
    # DATA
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

    window_size = train_dataset.windows.shape[1]
    input_dim = train_dataset.windows.shape[-1]

    train_sampler = NonOverlappingBatchSampler(
        dataset_size=len(train_dataset),
        window_size=window_size,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_sampler = NonOverlappingBatchSampler(
        dataset_size=len(val_dataset),
        window_size=window_size,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=0
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ContrastiveEncoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        representation_dim=REPRESENTATION_DIM,
        projection_dim=PROJECTION_DIM
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{channel}_contrastive_encoder.pt"
    )

    history_path = (
        HISTORY_DIR
        / f"{channel}_contrastive_encoder.json"
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\n===== CONTRASTIVE TRAINING =====")
    print("Channel:", channel)
    print("Device:", DEVICE)
    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))
    print("Window size:", window_size)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Trainable parameters:", parameter_count)
    print("Temperature:", TEMPERATURE)

    validation_available = len(val_loader) > 0
    if not validation_available:
        print(
            "WARNING: No valid non-overlapping validation pairs. "
            "Saving final-epoch checkpoint without validation selection."
        )

    best_val_loss = float("inf") if validation_available else None
    best_epoch = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, optimizer)
        val_loss = run_epoch(model, val_loader) if validation_available else None

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss) if val_loss is not None else None,
        })

        val_display = f"{val_loss:.6f}" if val_loss is not None else "N/A"
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_display}"
        )

        if validation_available:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), checkpoint_path)
        elif epoch == EPOCHS:
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

    # --------------------------------------------------------
    # SAVE EXPERIMENT HISTORY
    # --------------------------------------------------------

    results = {
        "model": "contrastive_encoder",
        "channel": channel,
        "preprocessing": "v2_original_scale",
        "seed": SEED,
        "validation_seed": VALIDATION_SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "temperature": TEMPERATURE,
        "hidden_dim": HIDDEN_DIM,
        "representation_dim": REPRESENTATION_DIM,
        "projection_dim": PROJECTION_DIM,
        "parameters": parameter_count,
        "sampling": "non_overlapping_within_batch",
        "best_epoch": best_epoch,
        "best_val_loss": (
            float(best_val_loss) if best_val_loss is not None else None
        ),
        "checkpoint_selection": (
            "minimum_validation_loss"
            if validation_available else "fixed_final_epoch_no_validation_pairs"
        ),
        "validation_batches": len(val_loader),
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
    print("Best epoch:", best_epoch)
    print(
        "Best validation loss:",
        f"{best_val_loss:.6f}" if best_val_loss is not None else "N/A"
    )
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)


if __name__ == "__main__":
    main()
