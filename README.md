
# Self-Supervised Representation Learning for Multivariate Time-Series Anomaly Detection

## Overview

This project investigates self-supervised learning methods for
detecting anomalies in multivariate spacecraft telemetry.

Three neural-network architectures are implemented and evaluated:

1. Masked Time-Series Transformer
2. LSTM Autoencoder
3. Contrastive Temporal CNN

The models are evaluated on NASA SMAP telemetry channels using
point-wise and event-level anomaly-detection metrics.

The project also investigates reconstruction-based scoring,
representation-distance scoring, threshold calibration,
and computational efficiency.

## Dataset

Primary dataset: NASA SMAP/MSL telemetry anomaly-detection dataset.

The current experiments use SMAP channels:

- A-1: Initial exploratory analysis
- A-2: Development
- A-3: Development
- A-4: Evaluation
- A-5: Evaluation / short-sequence robustness experiment

Raw data is stored under:

data/raw/train/
data/raw/test/
data/raw/labeled_anomalies.csv

The repository does not need to contain the raw datasets.
Place the dataset files in the expected directories before
running preprocessing.

## Preprocessing

The preprocessing pipeline:

1. Loads each channel's telemetry arrays.
2. Splits the original training sequence chronologically,
   using 80% for training and 20% for validation.
3. Preserves the dataset's original supplied scaling in V2.
4. Constructs sliding windows of length 100 with stride 1.
5. Saves channel-specific NumPy arrays.

Processed V2 data is stored under:

data/processed_v2/<channel>/
    train.npy
    val.npy
    test.npy

Run preprocessing:

python src/data/preprocess_v2.py --channels A-1 A-2 A-3 A-4 A-5

## Model Architectures

### 1. Masked Transformer

- Input dimensions: 100 time steps x 25 features
- Embedding dimension: 64
- Attention heads: 4
- Transformer encoder layers: 2
- Masking ratio: 15%
- Trainable parameters: 70,297

The Transformer reconstructs randomly masked telemetry
time steps using a masked-only mean squared error objective.

Training:

python src/training/train_masked_v2.py --channel A-4

Evaluation:

python src/evaluation/anomaly_scoring_v2.py --channel A-4

The main reported detection score is reconstruction error
for the primary telemetry feature.

### 2. LSTM Autoencoder

- Input dimensions: 100 x 25
- Hidden dimension: 64
- Latent dimension: 32
- Encoder/decoder layers: 2
- Trainable parameters: 118,649

The LSTM Autoencoder compresses a telemetry window into a
latent representation and reconstructs the full input sequence.

Training:

python src/training/train_lstm.py --channel A-4

Evaluation:

python src/evaluation/anomaly_scoring_lstm.py --channel A-4

The main reported detection score is primary-feature
reconstruction mean squared error.

### 3. Contrastive Temporal CNN

- Input dimensions: 100 x 25
- Representation dimension: 64
- Projection dimension: 32
- Trainable parameters: 47,584
- Contrastive temperature: 0.2

Two augmented views are generated for each training window.

The model uses NT-Xent contrastive loss to learn representations
that associate augmented views of the same window.

The augmentation pipeline applies small primary-sensor jitter
and bounded temporal shifts.

Training:

python src/training/train_contrastive.py --channel A-4

Evaluation:

python src/evaluation/anomaly_scoring_contrastive.py --channel A-4

Anomaly scoring uses the mean cosine distance to the
five nearest normal reference representations.

The reference bank samples training windows using stride 10.

## Training Configuration

Common training configuration:

- Epochs: 20
- Batch size: 32 (nominal)
- Learning rate: 0.001
- Optimizer: AdamW
- Input window length: 100
- Random seed: 42

Contrastive learning uses a non-overlapping-window batch
sampler, meaning actual batch sizes can be smaller than 32.

Checkpoints are stored under:

results/checkpoints/

Training histories are stored under:

results/training_history/

## Evaluation Protocol

All models use a threshold calculated from the
99.5th percentile of validation anomaly scores.

Ground-truth anomaly intervals are interpreted as inclusive.

Point-wise metrics:

- Precision
- Recall
- F1
- Average precision (reported as AUPRC)

Event-level metrics:

- Number of predicted events
- Number of detected ground-truth intervals
- Overlap-based event precision
- Overlap-based event recall

Event detection is defined by any overlap between a predicted
alarm interval and an annotated anomaly interval.

These event metrics are not equivalent to NAB scoring.

## Experimental Results

### Evaluation Channels: Point-wise Metrics

| Channel | Model | Precision | Recall | F1 | AUPRC |
|---------|-------|-----------|--------|----|-------|
| A-4 | Transformer | 0.2917 | 0.1892 | 0.2295 | 0.1763 |
| A-4 | LSTM | 0.4220 | 0.8288 | 0.5593 | 0.4676 |
| A-4 | Contrastive | 0.0661 | 1.0000 | 0.1240 | 0.5048 |
| A-5 | Transformer | 0.0227 | 0.8627 | 0.0442 | 0.4818 |
| A-5 | LSTM | 0.0222 | 0.8431 | 0.0433 | 0.5075 |
| A-5 | Contrastive | 0.0113 | 1.0000 | 0.0224 | 0.0135 |

A-4 was evaluated with the previously selected model
configurations.

A-5 is treated as a short-validation robustness experiment.

### Development Channels

A-2 and A-3 were used during methodological exploration,
including Transformer checkpoint and masking ablations.

Their test results should not be presented as independent
held-out confirmation.

### Key Findings

1. The LSTM Autoencoder provided the strongest point-wise
   F1 among the tested methods on A-4.

2. Contrastive scoring produced strong anomaly rankings
   on several channels but suffered from threshold
   calibration problems and excessive false positives.

3. The masked Transformer generally performed better
   using primary-feature error than all-feature mean error.

4. All three methods experienced severe precision
   degradation on A-5.

5. Detection quality depends on both representation
   learning and anomaly-score calibration.

## Computational Efficiency

Hardware:

NVIDIA GeForce RTX 5060 Laptop GPU

Input batch shape: [32, 100, 25]

| Model | Parameters | Forward Latency (ms/batch) |
|-------|------------|----------------------------|
| Transformer | 70,297 | 1.1583 |
| LSTM | 118,649 | 1.0449 |
| Contrastive Encoder | 47,584 | 0.4414 |

Contrastive Encoder + KNN latency: 0.9040 ms/batch.

Measurements use repeated-batch GPU microbenchmarks.
They are not complete end-to-end deployment latencies.

Benchmark:

python src/evaluation/benchmark_efficiency.py --channel A-4 --batch-size 32 --warmup 5 --repeats 30

## Consolidated Analysis

Generate comparison tables and plots using:

python src/evaluation/compile_results.py

Outputs are saved to:

results/final_analysis/

Important outputs include:

- model_comparison_all_channels.csv
- development_results.csv
- evaluation_results.csv
- model_summary.csv
- channel_winners.csv
- f1_comparison.png
- auprc_comparison.png
- accuracy_efficiency_comparison.csv

## Reproducibility

Recommended Python version: 3.11

Create a virtual environment:

python -m venv .venv

Activate on Windows PowerShell:

.\.venv\Scripts\Activate.ps1

Install the dependencies from the environment's
requirements file:

pip install -r requirements.txt

A compatible CUDA-enabled PyTorch build is required
for GPU acceleration. CPU execution is also supported
by the model scripts.

Run the preprocessing, training, evaluation and
consolidation commands in the sections above.

## Limitations

- Only a small subset of NASA channels has been evaluated.
- Some channels contain only one labeled anomaly event.
- A-5 has only 42 validation windows.
- A-5 contrastive training used fixed final-epoch
  checkpoint selection because no valid non-overlapping
  validation batches existed.
- A-5 Transformer scoring required missing-coverage repair.
- Different architectures use different scoring objectives.
- Model-selection exploration used A-2 and A-3 test results.
- The validation-based alarm threshold was poorly calibrated
  for certain test periods.
- Event-level overlap metrics can reward broad alarm intervals.
- GPU benchmarks exclude some data-processing and aggregation
  overhead.
- The results do not establish statistical superiority across
  the full NASA benchmark.

## Conclusion

This project demonstrates three approaches to
self-supervised multivariate time-series anomaly detection.

The LSTM Autoencoder achieved the highest point-wise
F1 on the primary A-4 evaluation channel, while the
contrastive encoder showed promising anomaly-ranking
performance with unreliable threshold calibration.

The experiments highlight that strong representation
learning alone is not sufficient for reliable anomaly
detection. Threshold calibration, temporal distribution
changes and false-alarm control remain important challenges.
