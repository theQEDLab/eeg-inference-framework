# EEG Inference Framework

Reproducible selection and evaluation of deep learning models for abnormal
EEG classification. The framework treats model *selection* as the object of
study rather than the architecture: it measures how much reported performance
is attributable to random seeds and patient sampling, how much model capacity
the task actually requires, and it formalizes the choice of a deployed model
as an explicit cost-aware objective.

Built on the Temple University Hospital Abnormal EEG Corpus (TUAB) with a
CNN+LSTM architecture held fixed throughout.

## Files

| File | Language | Description |
|------|----------|-------------|
| `scripts/run_demo.py` | Python | End-to-end demonstration on synthetic data (CPU, ~20 s) |
| `scripts/hpo.py` | Python | Hyperparameter search (Optuna, TPE sampler) |
| `scripts/seed_validate.py` | Python | Re-training leading configurations across seeds |
| `scripts/analyze_ablation.py` | Python | Capacity ablation analysis and frontier figure |
| `scripts/measure_latency.py` | Python | Per-recording CPU inference timing |
| `scripts/cost_aware_select.py` | Python | Cost-aware selection objective, break-even and bootstrap |
| `scripts/compare_roc.py` | Python | DeLong test and patient-clustered bootstrap for paired ROC curves |
| `scripts/cross_validate.py` | Python | 10-fold patient-level cross-validation runner |
| `scripts/final_eval.py` | Python | One-shot held-out evaluation with carried operating point |
| `scripts/deidentify_predictions.py` | Python | Removes patient identifiers from model outputs |
| `src/eeg_cnn_lstm/` | Python | Model, preprocessing, dataset, metrics, splits, early stopping |
| `configs/`, `jobs/` | YAML / JSON / Bash | Run configurations and SLURM job scripts |
| `doc/html/` | — | Generated API documentation (open `index.html`) |

## Quick Start

The demonstration runs the whole pipeline on synthetic data. No GPU, no
cluster, and no TUAB access required:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/run_demo.py
```

Six stages in about 20 seconds: generate synthetic EDF recordings in TUAB
layout, preprocess both splits, train the selected configuration and score
held-out data, measure inference cost, and report performance and cost
together.

Full-corpus stages run under SLURM; each job script reads a version-controlled
YAML config and a JSON configuration list:

```bash
sbatch jobs/hpo.sh              # hyperparameter search
sbatch jobs/ablation_full5.sh   # capacity ablation, five seeds
sbatch jobs/cross_validate.sh   # 10-fold patient-level cross-validation
sbatch jobs/final_eval.sh       # held-out evaluation
```

## Methods

### Preprocessing

19 standard 10–20 channels, 60 Hz notch, 0.3 Hz high-pass, resampled to
250 Hz, common average montage, segmented into 10 s windows with 50% overlap.
Segments are stored as float16 microvolts: 743,578 segments of shape
19 × 2500 from the training partition.

### Architecture

Three 1-D convolutional blocks (kernels 7, 5, 3) with batch normalization,
ELU, dropout and max pooling, feeding a bidirectional LSTM. Final hidden
states are projected through a two-layer MLP to one logit per segment.
Segment logits are averaged to a recording-level score before any metric is
computed. The architecture is held fixed so that differences are attributable
to seeds, capacity and selection rules rather than to the model.

### Evaluation protocol

Every split is grouped by patient identifier. The training partition is
divided into a training pool E (1,663 patients) and a tuning pool T (413).
All tuned decisions are scored on T. Generalization is assessed by 10-fold
patient-level cross-validation.

The selection metric is the partial AUC restricted to sensitivity ≥ 0.90,
standardized so chance reads 0.5, chosen because missing an abnormal
recording costs more than a false alarm. The operating point is never
re-derived on the data it is reported on: the threshold achieving 95%
sensitivity is found on T and applied unchanged to the held-out partition.

### Selection bias

A configuration trained once yields one sample from a distribution, so the
best of many such samples is optimistic. Candidates are re-trained on
repeated seeds shared across configurations, variance is pooled to give a
single noise floor, and differences are tested against an equivalence margin
fixed before the runs.

### Cost-aware objective

Configurations are ranked by

    J = score − a·log2(L / L0) − b·log2(P / P0)

where L is measured per-recording latency and P is parameter count. The
logarithms make each doubling of cost carry the same penalty. Weights a and b
state what score a deployment will trade for speed or size; L0 and P0 fix the
reference point. Because the weights are stipulated rather than estimated,
the selection is reported with the factor by which they can be scaled before
the ranking changes.

### Statistics

Two one-sided tests against the equivalence margin; Wilcoxon signed-rank with
Cliff's δ for paired fold comparisons; sign test across single-axis capacity
moves; DeLong's test for correlated ROC curves; bootstrap intervals resampled
at the patient level.

## Results

| | HPO-selected | Cost-selected |
|---|---|---|
| Parameters | 246,497 | 7,705 |
| Latency (s / recording, 1 CPU core) | 0.806 | 0.262 |
| Held-out AUROC | 0.920 | 0.918 |
| Held-out pAUC (TPR ≥ 0.90) | 0.719 | 0.738 |

Seed-to-seed variation (0.016) exceeded configuration-to-configuration
variation (0.006). Across 19 architectures spanning 7,705 to 2,439,905
parameters, most differences fell inside a pooled standard deviation of
0.010. The cost-aware objective selected a model 32× smaller and 3.1× faster
with no detectable difference on held-out data (ΔAUROC = −0.002, DeLong
p = 0.70; patient-clustered bootstrap 95% CI [−0.013, +0.009]).

## Dependencies

**Python 3.11+**: torch, numpy (<2), scipy, scikit-learn, pandas, mne,
pyedflib, optuna, matplotlib, pyyaml, loguru

Installed by `pip install -e ".[dev]"`. For CPU-only environments, install
`torch` from the CPU index first to avoid the bundled CUDA libraries.

**Documentation**: doxygen (regenerate with `doxygen Doxyfile`)

## Data Requirements

Input data (not included): Temple University Hospital Abnormal EEG Corpus
v3.0.1, under credentialed access from
[isip.piconepress.com](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/).
2,993 recordings; 2,717 from 2,076 patients for training and 276 from 253
patients held out, with no patient in both.

The corpus cannot be redistributed under its data use agreement, and the
derived artifacts (segment arrays, manifests, split files) carry patient
identifiers. This repository contains code, configuration and aggregate
metrics only. After preprocessing, the split script regenerates identical
patient-level folds from the committed configuration and seed.

### Data retention

The corpus and all identified derivatives were deleted from project storage
on completion, per clause 5 of the data use agreement. De-identified model
outputs were retained: `scripts/deidentify_predictions.py` removes recording
filenames and replaces patient identifiers with opaque labels that preserve
the grouping structure needed for patient-clustered resampling. The retained
outputs reproduce every reported statistic exactly.

## Authors

- Hayes Waddell — Rochester Institute of Technology
- John Thomas — Rochester Institute of Technology (QED Lab)
