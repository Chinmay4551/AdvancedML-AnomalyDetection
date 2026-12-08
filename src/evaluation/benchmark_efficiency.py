
from pathlib import Path
import sys
import argparse
import json
import time
import statistics

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TelemetryDataset
from src.models.masked_transformer import MaskedTimeSeriesTransformer
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.models.contrastive_encoder import ContrastiveEncoder

from src.training.contrastive_augmentations import (
    create_contrastive_views
)
from src.training.train_contrastive import nt_xent_loss


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
MASK_RATIO = 0.15
K_NEIGHBORS = 5

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "efficiency_benchmark"
)


# ============================================================
# UTILITIES
# ============================================================

def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def reset_memory():
    if DEVICE.type == "cuda":
        synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb():
    if DEVICE.type == "cuda":
        return (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )
    return None


def parameter_count(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def measure_latency(fn, warmup=5, repeats=30):
    """
    Measure completed operations.

    Synchronization is necessary for accurate
    GPU timing because CUDA executes asynchronously.
    """

    for _ in range(warmup):
        fn()

    synchronize()

    times_ms = []

    reset_memory()

    for _ in range(repeats):
        synchronize()

        start = time.perf_counter()
        fn()
        synchronize()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        times_ms.append(elapsed_ms)

    return {
        "mean_ms": float(statistics.mean(times_ms)),
        "median_ms": float(statistics.median(times_ms)),
        "std_ms": float(
            statistics.pstdev(times_ms)
        ),
        "peak_gpu_mb": peak_memory_mb(),
    }


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(model_name, channel, input_dim):

    if model_name == "transformer":
        model = MaskedTimeSeriesTransformer(
            input_dim=input_dim
        )

        filename = (
            f"{channel}_masked_transformer_v2.pt"
        )

    elif model_name == "lstm":
        model = LSTMAutoencoder(
            input_dim=input_dim,
            hidden_dim=64,
            latent_dim=32,
            num_layers=2
        )

        filename = (
            f"{channel}_lstm_autoencoder.pt"
        )

    elif model_name == "contrastive":
        model = ContrastiveEncoder(
            input_dim=input_dim,
            hidden_dim=64,
            representation_dim=64,
            projection_dim=32
        )

        filename = (
            f"{channel}_contrastive_encoder.pt"
        )

    else:
        raise ValueError(model_name)

    checkpoint = (
        PROJECT_ROOT
        / "results"
        / "checkpoints"
        / filename
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model = model.to(DEVICE)
    model.eval()

    return model, checkpoint


# ============================================================
# MODEL OPERATIONS
# ============================================================

def make_mask(batch):
    batch_size, seq_len, _ = batch.shape

    mask = (
        torch.rand(
            batch_size,
            seq_len,
            device=batch.device
        ) < MASK_RATIO
    )

    mask[:, 0] = True
    mask[:, -1] = True

    return mask


def inference_operation(model, model_name, batch):
    """
    Measures the model forward pass and generation
    of a batch-level anomaly score.

    Contrastive KNN search is measured separately.
    """

    with torch.inference_mode():

        if model_name == "transformer":
            mask = make_mask(batch)

            output = model(batch, mask)

            errors = (
                output - batch
            ).square()

            return errors[:, :, 0].mean()

        elif model_name == "lstm":
            output = model(batch)

            return (
                output - batch
            ).square().mean()

        elif model_name == "contrastive":
            representation = model.encode(batch)

            return F.normalize(
                representation,
                dim=1
            )

        else:
            raise ValueError(model_name)


def training_operation(
    model,
    model_name,
    batch,
    optimizer
):
    optimizer.zero_grad(set_to_none=True)

    if model_name == "transformer":

        mask = make_mask(batch)

        output = model(batch, mask)

        errors = (
            output - batch
        ).square()

        selected = (
            mask.unsqueeze(-1)
            .expand_as(errors)
        )

        loss = errors[selected].mean()

    elif model_name == "lstm":

        output = model(batch)

        loss = F.mse_loss(
            output,
            batch
        )

    elif model_name == "contrastive":

        view1, view2 = create_contrastive_views(
            batch
        )

        _, z1 = model(view1)
        _, z2 = model(view2)

        loss = nt_xent_loss(
            z1,
            z2,
            temperature=0.2
        )

    else:
        raise ValueError(model_name)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    return loss


# ============================================================
# CONTRASTIVE REFERENCE BANK
# ============================================================

@torch.inference_mode()
def build_reference_bank(model, dataset, stride=10):

    model.eval()

    representations = []

    for index in range(0, len(dataset), stride):

        x = dataset[index].unsqueeze(0)
        x = x.to(DEVICE)

        representation = model.encode(x)

        representation = F.normalize(
            representation,
            dim=1
        )

        representations.append(representation)

    return torch.cat(
        representations,
        dim=0
    )


@torch.inference_mode()
def contrastive_knn_operation(
    model,
    batch,
    reference_bank
):
    representation = model.encode(batch)

    representation = F.normalize(
        representation,
        dim=1
    )

    similarity = (
        representation @ reference_bank.T
    )

    neighbors = torch.topk(
        similarity,
        k=min(K_NEIGHBORS, len(reference_bank)),
        dim=1
    ).values

    scores = 1.0 - neighbors.mean(dim=1)

    return scores


# ============================================================
# BENCHMARK ONE MODEL
# ============================================================

def benchmark_model(
    model_name,
    channel,
    batch,
    train_dataset,
    warmup,
    repeats
):

    model, checkpoint = load_model(
        model_name,
        channel,
        batch.shape[-1]
    )

    params = parameter_count(model)

    checkpoint_mb = (
        checkpoint.stat().st_size
        / (1024 ** 2)
    )

    print(f"\n===== {model_name.upper()} =====")
    print("Parameters:", params)
    print("Checkpoint MiB:", round(checkpoint_mb, 4))

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    model.eval()

    inference_stats = measure_latency(
        lambda: inference_operation(
            model,
            model_name,
            batch
        ),
        warmup=warmup,
        repeats=repeats
    )

    batch_size = batch.shape[0]

    inference_throughput = (
        batch_size * 1000.0
        / inference_stats["mean_ms"]
    )

    print(
        "Inference latency (ms/batch):",
        round(inference_stats["mean_ms"], 4)
    )

    print(
        "Inference throughput (windows/s):",
        round(inference_throughput, 2)
    )

    # --------------------------------------------------------
    # TRAINING STEP
    # --------------------------------------------------------

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )

    training_stats = measure_latency(
        lambda: training_operation(
            model,
            model_name,
            batch,
            optimizer
        ),
        warmup=warmup,
        repeats=repeats
    )

    print(
        "Training step latency (ms):",
        round(training_stats["mean_ms"], 4)
    )

    # Reload original checkpoint before any
    # contrastive scoring benchmarks.
    del optimizer
    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    model, _ = load_model(
        model_name,
        channel,
        batch.shape[-1]
    )

    result = {
        "model": model_name,
        "channel": channel,
        "parameters": params,
        "checkpoint_mib": checkpoint_mb,
        "batch_size": batch_size,
        "inference_mean_ms": inference_stats["mean_ms"],
        "inference_median_ms": inference_stats["median_ms"],
        "inference_std_ms": inference_stats["std_ms"],
        "inference_windows_per_sec": inference_throughput,
        "inference_peak_gpu_mib": inference_stats["peak_gpu_mb"],
        "training_step_mean_ms": training_stats["mean_ms"],
        "training_step_median_ms": training_stats["median_ms"],
        "training_peak_gpu_mib": training_stats["peak_gpu_mb"],
    }

    # --------------------------------------------------------
    # FULL CONTRASTIVE INFERENCE + KNN
    # --------------------------------------------------------

    if model_name == "contrastive":

        reference_bank = build_reference_bank(
            model,
            train_dataset,
            stride=10
        )

        model.eval()

        knn_stats = measure_latency(
            lambda: contrastive_knn_operation(
                model,
                batch,
                reference_bank
            ),
            warmup=warmup,
            repeats=repeats
        )

        result["reference_bank_size"] = len(reference_bank)
        result["full_knn_mean_ms"] = knn_stats["mean_ms"]

        result["full_knn_windows_per_sec"] = (
            batch_size * 1000.0
            / knn_stats["mean_ms"]
        )

        result["full_knn_peak_gpu_mib"] = (
            knn_stats["peak_gpu_mb"]
        )

        print(
            "Encoder + KNN latency (ms):",
            round(knn_stats["mean_ms"], 4)
        )

        print(
            "Encoder + KNN throughput:",
            round(
                result["full_knn_windows_per_sec"],
                2
            ),
            "windows/s"
        )

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel",
        default="A-4"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=30
    )

    args = parser.parse_args()

    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")

    if args.warmup < 0 or args.repeats < 1:
        parser.error("Invalid warmup/repeats")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    dataset = TelemetryDataset(
        channel=args.channel,
        split="train",
        version="v2"
    )

    if len(dataset) < args.batch_size:
        raise ValueError(
            "Dataset smaller than requested batch size"
        )

    batch = torch.stack([
        dataset[i]
        for i in range(args.batch_size)
    ]).to(DEVICE)

    print("\n===== GPU EFFICIENCY BENCHMARK =====")
    print("Channel:", args.channel)
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Input shape:", tuple(batch.shape))
    print("Warmup:", args.warmup)
    print("Repeated measurements:", args.repeats)

    results = []

    for model_name in [
        "transformer",
        "lstm",
        "contrastive"
    ]:

        result = benchmark_model(
            model_name=model_name,
            channel=args.channel,
            batch=batch,
            train_dataset=dataset,
            warmup=args.warmup,
            repeats=args.repeats
        )

        results.append(result)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_dir = OUTPUT_DIR / args.channel
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = (
        output_dir / "efficiency_summary.csv"
    )

    json_path = (
        output_dir / "efficiency_details.json"
    )

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)

    metadata = {
        "channel": args.channel,
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if DEVICE.type == "cuda"
            else None
        ),
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "notes": [
            "Latency includes GPU synchronization.",
            "Training steps use model-specific objectives.",
            "Training modifies only in-memory model weights.",
            "GPU memory is PyTorch peak allocated memory.",
            "Contrastive KNN reference-bank creation is excluded.",
            "Contrastive training uses one timing batch, not the non-overlapping epoch sampler.",
            "Results represent repeated-batch microbenchmarks, not full dataset throughput."
        ],
        "results": results
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    print("\n===== BENCHMARK COMPLETED =====")

    columns = [
        "model",
        "parameters",
        "checkpoint_mib",
        "inference_mean_ms",
        "inference_windows_per_sec",
        "training_step_mean_ms",
        "inference_peak_gpu_mib"
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
