# Self-Supervised Representation Learning for Multivariate Time-Series Anomaly Detection

**Research report draft, version 1**  
**Project:** Advanced Machine Learning  
**Dataset:** NASA SMAP telemetry, channels A-2, A-3, A-4, and A-5  
**Status:** Draft based on verified experiment logs. Add author information, course requirements, references, and any additional experiments before submission.

## Abstract

Detecting anomalies in multivariate time-series data is challenging when labeled anomalies are rare and operating conditions change over time. This study implements and compares three learning-based detection pipelines on NASA spacecraft telemetry: a masked Transformer trained to reconstruct randomly hidden time steps, an LSTM autoencoder trained for sequence reconstruction, and a contrastive temporal convolutional encoder trained using NT-Xent loss and scored using nearest-neighbor distances in representation space. The models use 100-step windows with 25 features; thresholds are set from the 99.5th percentile of validation anomaly scores. A-2 and A-3 were explored during method development, while A-4 and A-5 were evaluated with previously selected configurations. On A-4, the LSTM achieved the highest thresholded point-wise F1 (0.5593), while the contrastive pipeline achieved the highest average precision (0.5048). On the short-validation A-5 channel, every model's F1 fell below 0.05 because of extensive false alarms, demonstrating limitations of validation-based threshold transfer. A synchronized GPU microbenchmark on an NVIDIA GeForce RTX 5060 Laptop GPU found that contrastive encoder inference was the fastest (0.4414 ms per 32-window batch), while its encoder-plus-KNN scoring required 0.9040 ms. These results suggest that anomaly-score calibration and distribution stability can be as consequential as network architecture for reliable detection.

## 1. Introduction

Spacecraft telemetry produces streams of measurements in which anomalous behavior may be sparse, irregular, and costly to label. Self-supervised learning offers a way to extract useful structure from normal data without requiring large sets of annotated anomalies. However, a strong representation or low reconstruction error on normal training data does not necessarily translate into accurate alarms on later sequences. This study compares reconstruction-based and representation-based detection pipelines under a common windowing framework and investigates both predictive quality and computation cost.

The project addresses three questions: (1) How do masked-reconstruction, autoencoder-reconstruction, and contrastive-distance scores compare? (2) How well do thresholds derived from normal validation data transfer to later test periods? (3) What are the inference and training-step costs of the implemented architectures on the same GPU?

## 2. Dataset and preprocessing

Experiments use selected channels from the NASA SMAP telemetry anomaly dataset, with ground-truth anomaly intervals taken from `data/raw/labeled_anomalies.csv`. Each modeled sample is a window of 100 time steps and 25 features. The original training sequence is split chronologically, with approximately 80% for model training and 20% for validation, and windows are generated at stride 1. The `v2` processing pipeline retains the supplied feature scales. Test labels are used for final metric computation, not for fitting a supervised classifier or selecting the validation percentile threshold.

The evaluated channels have the following window counts:

| Channel | Training windows | Validation windows | Test windows | Role |
|---|---:|---:|---:|---|
| A-2 | 2,019 | 431 | 7,815 | Development |
| A-3 | 2,089 | 449 | 8,106 | Development |
| A-4 | 2,053 | 439 | 7,981 | Evaluation |
| A-5 | 465 | 42 | 4,594 | Evaluation, short-validation stress test |

A-2 and A-3 test outcomes were examined during methodological exploration and should not be described as untouched held-out results. A-4 and A-5 provide a separate, though small, evaluation set. Each of those latter channels contains only one labeled anomaly interval, limiting event-level statistical generalization.

## 3. Methods

### 3.1 Masked Transformer

A compact Transformer encoder (70,297 trainable parameters) is trained to reconstruct randomly masked time steps. The input has shape 100 × 25; approximately 15% of time positions are masked. At inference, masked reconstruction errors from overlapping windows are mapped back to time points. We report the reconstruction mean squared error for the first, or primary, telemetry feature as the principal score because this choice performed better in prior development experiments than averaging the error across all features. A seeded random masking strategy is used in the reported V2 pipeline.

### 3.2 LSTM autoencoder

A two-layer encoder-decoder LSTM (118,649 trainable parameters), with hidden dimension 64 and latent dimension 32, is trained to reconstruct entire telemetry windows. Point scores are obtained by averaging squared reconstruction errors from overlapping windows at each time point; the primary-feature error is the main reporting score.

### 3.3 Contrastive temporal CNN

A temporal convolutional encoder (47,584 trainable parameters) learns 64-dimensional representations using two augmented views per original window, a 32-dimensional projection head, and NT-Xent loss at temperature 0.2. Augmentations include small jitter to the primary telemetry feature and bounded temporal shifts. Contrastive training batches are assembled from non-overlapping windows to reduce the likelihood of nearly identical windows becoming negative pairs. At evaluation, normal training representations are sampled every 10 windows to form a reference bank. Each test-window representation receives a score based on the average cosine distance to its five nearest reference representations; window scores are aggregated onto time points.

### 3.4 Thresholds and evaluation metrics

For each pipeline and channel, an alarm threshold is selected as the 99.5th percentile of the corresponding validation anomaly scores. Test scores above the threshold are flagged anomalous. We report point-wise precision, recall, F1, and average precision (AUPRC), and overlap-based event detection measurements. For event metrics, a labeled anomaly interval is detected when any predicted alarm overlaps it. This generous overlap criterion can yield perfect event recall despite considerable point-wise false alarms and should not be equated to NAB's benchmark scoring.

### 3.5 A-5 protocol exceptions

A-5 contains only 42 validation windows, corresponding to 141 original time points. Because those windows are shorter than the separation required to form a valid pair of non-overlapping negatives, its contrastive validation sampler yields zero batches. The A-5 contrastive encoder therefore uses the fixed epoch-20 checkpoint, rather than selecting a checkpoint by validation contrastive loss. The V2 Transformer random-mask scoring also needed one additional reconstruction pass to cover a validation time point that received no masked prediction. These exceptions are retained as methodological limitations; results were not post-hoc retuned against A-5 test labels.

## 4. Experimental configuration

All three architectures were trained for 20 epochs using the project's original-scale V2 preprocessing and a nominal batch size of 32. The contrastive model's effective batch sizes depend on the non-overlapping-window sampler. Model selection and scoring mechanisms differ across objectives, so the comparison concerns complete detection pipelines rather than isolated architectures under an identical loss.

Ablation experiments on the development channels compared masked Transformer V2 and V3 checkpoints against randomized and deterministic inference masking. The V2 checkpoint with random masking produced the best point-wise F1 among those tested combinations on both A-2 (0.2020) and A-3 (0.1569), and was retained for the subsequent evaluations. Because these comparisons inspected development test labels, they constitute exploratory model development rather than independent confirmation.

## 5. Detection results

### 5.1 Development-channel point metrics

| Channel | Model | Precision | Recall | F1 | AUPRC |
|---|---|---:|---:|---:|---:|
| A-2 | Masked Transformer | 0.2299 | 0.1802 | 0.2020 | 0.1741 |
| A-2 | LSTM autoencoder | 0.2561 | 0.3784 | 0.3055 | 0.3171 |
| A-2 | Contrastive CNN + KNN | 0.0608 | 1.0000 | 0.1146 | 0.9913 |
| A-3 | Masked Transformer | 0.2899 | 0.1075 | 0.1569 | 0.1167 |
| A-3 | LSTM autoencoder | 0.3943 | 0.8226 | 0.5331 | 0.6773 |
| A-3 | Contrastive CNN + KNN | 0.1585 | 0.8172 | 0.2655 | 0.6491 |

The very high A-2 contrastive AUPRC alongside low precision at the fixed validation threshold illustrates the distinction between ranking quality and a useful alarm operating point.

### 5.2 Evaluation-channel point metrics

| Channel | Model | Precision | Recall | F1 | AUPRC |
|---|---|---:|---:|---:|---:|
| A-4 | Masked Transformer | 0.2917 | 0.1892 | 0.2295 | 0.1763 |
| A-4 | LSTM autoencoder | 0.4220 | 0.8288 | **0.5593** | 0.4676 |
| A-4 | Contrastive CNN + KNN | 0.0661 | 1.0000 | 0.1240 | **0.5048** |
| A-5 | Masked Transformer | 0.0227 | 0.8627 | **0.0442** | 0.4818 |
| A-5 | LSTM autoencoder | 0.0222 | 0.8431 | 0.0433 | **0.5075** |
| A-5 | Contrastive CNN + KNN | 0.0113 | 1.0000 | 0.0224 | 0.0135 |

On A-4, the LSTM provides the highest point-wise F1, while the contrastive method provides the highest AUPRC, again showing that score ranking and thresholded detection are separate properties. On A-5, all methods have F1 below 0.05: the Transformer flags 1,938 points, the LSTM flags 1,936, and the contrastive detector flags 4,509, although only 51 points are labeled anomalous. In this case, a low validation threshold transfers poorly to the test segment. The A-5 contrastive validation threshold is recorded as 0.0, which warrants additional diagnostics and may reflect representation or numerical degeneracy; it does not alone prove representation collapse.

### 5.3 Macro-average across A-4 and A-5

| Model | Precision | Recall | F1 | AUPRC |
|---|---:|---:|---:|---:|
| Masked Transformer | 0.1572 | 0.5260 | 0.1369 | 0.3291 |
| LSTM autoencoder | **0.2221** | 0.8360 | **0.3013** | **0.4875** |
| Contrastive CNN + KNN | 0.0387 | **1.0000** | 0.0732 | 0.2591 |

These averages give equal weight to two channels with very different lengths, anomaly prevalences, and operating conditions. With only two evaluation channels and two labeled events in total, the means are descriptive, not evidence of statistical significance.

## 6. Computational efficiency

We conducted a synchronized repeated-batch microbenchmark on an NVIDIA GeForce RTX 5060 Laptop GPU. The benchmark used input batches of shape [32, 100, 25], five warm-up iterations, and 30 timed repetitions. Training-step timing includes the model-specific objective. Results are not full training-epoch or end-to-end operational-system timings.

| Model | Parameters | Checkpoint (MiB) | Inference (ms/batch) | Windows/s | Training step (ms) | Peak allocated inference GPU memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Masked Transformer | 70,297 | 1.5003 | 1.1583 | 27,626.69 | 6.8334 | 16.3960 |
| LSTM autoencoder | 118,649 | 0.4569 | 1.0449 | 30,626.41 | 4.6122 | 53.6689 |
| Contrastive CNN encoder | 47,584 | 0.1918 | 0.4414 | 72,500.43 | 13.6430 | 21.6504 |

The contrastive encoder plus five-neighbor reference-bank search requires 0.9040 ms per batch, corresponding to approximately 35,400 windows/s, excluding reference-bank creation. Reported peak memory is PyTorch allocated tensor memory, not total device utilization. The inference operations are not identical: the two reconstruction models compute their respective reconstruction scores, whereas the contrastive encoder-only timing measures representations before KNN scoring.

## 7. Discussion

The principal finding is that the model yielding the strongest thresholded detection need not yield the strongest ranking metric. On A-4, the LSTM gives the highest point-wise F1 at the frozen validation threshold, while the contrastive model has the highest average precision. On A-5, a small validation period and a changed test-score distribution make the percentile-based threshold unreliable, producing excessive false positives in every method. Thus, evaluating only reconstruction loss, contrastive training loss, or AUPRC would have obscured operational alarm quality.

The experiment also shows that engineering factors matter. The contrastive encoder is compact and fast, but its KNN reference search adds inference overhead and its NT-Xent training step is more expensive in the repeated-batch timing. The LSTM offers a comparatively strong accuracy-speed trade-off on A-4, although this is not a demonstration of universally superior generalization.

## 8. Limitations and threats to validity

1. **Small evaluated subset.** A-4 and A-5 each contain a single labeled anomaly interval; results cannot establish statistical superiority across NASA SMAP/MSL.
2. **Development-channel exposure.** A-2/A-3 test outcomes influenced the choice of masking and scoring protocol. They are exploratory results.
3. **Short validation period.** A-5 has 42 overlapping validation windows, yielding an unstable estimate of a 99.5th-percentile threshold.
4. **Protocol exception.** A-5 contrastive checkpoint uses the final training epoch because valid non-overlapping contrastive validation batches are unavailable.
5. **Heterogeneous scores.** Transformer and LSTM primary-feature MSE scores are not directly equivalent to contrastive KNN distances. The comparison is among full pipelines.
6. **Event metric permissiveness.** Overlap-based event recall can remain high when alarms are overly broad.
7. **No uncertainty estimates.** Results lack multi-seed replication, confidence intervals, and channel-level significance tests.
8. **Benchmark scope.** Timings exclude preprocessing, data loading, full sliding-window aggregation, and contrastive bank construction.
9. **Secondary dataset not yet validated.** NAB evaluation was proposed but is not represented in the reported experiments.

## 9. Conclusion

This project demonstrates a reproducible comparison of masked Transformer, LSTM autoencoder, and contrastive CNN anomaly-detection pipelines on selected NASA telemetry channels. Under a common validation-percentile alarm rule, the LSTM achieved the strongest point-wise F1 on A-4, and the contrastive pipeline achieved the best A-4 average precision. A-5 exposed substantial calibration failures, emphasizing the distinction between ranking anomalies and issuing useful alarms. Future work should extend evaluation across more untouched channels and additional data sources, investigate drift-aware and robust thresholding, and repeat experiments across random seeds.

## References (to complete)

Insert verified bibliographic entries for the NASA spacecraft anomaly dataset; the original Transformer architecture; contrastive NT-Xent / SimCLR; relevant time-series anomaly detection methods; and the NASA/NAB evaluation protocols actually used. Do not submit this placeholder section as finished citations.

## Reproduction summary

- Set up Python 3.11 and install packages from `requirements.txt` (check CUDA-compatible PyTorch wheels).
- Place NASA telemetry arrays and `labeled_anomalies.csv` in the directories expected by `src/data/preprocess_v2.py`.
- Preprocess channel data and train each model with the channel-specific training scripts.
- Run `anomaly_scoring_v2.py`, `anomaly_scoring_lstm.py`, and `anomaly_scoring_contrastive.py` for each channel.
- Run `benchmark_efficiency.py --channel A-4 --batch-size 32 --warmup 5 --repeats 30`.
- Run `compile_results.py` to generate summary tables and figures.
