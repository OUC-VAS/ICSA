<h1 align="center">Iterative Collaborative Source-free Adaptation for Unseen Face Forgery Detection</h1>

<div align="center">
  <strong>Hanqing Huang</strong><sup>1</sup>&emsp;
  <strong>Junlin Lai</strong><sup>1</sup>&emsp;
  <strong>Keji Song</strong><sup>1</sup>&emsp;
  <strong>Jiaran Zhou</strong><sup>1</sup>&emsp;
  <strong>Yanbo Fan</strong><sup>2</sup>&emsp;
  <a href="https://yuezunli.github.io/" target="_blank"><strong>Yuezun Li</strong></a><sup>1*</sup>
</div>

<div align="center">
  <sup>1</sup> School of Computer Science and Technology, Ocean University of China&emsp;
  <sup>2</sup> Nanjing University
</div>

<div align="center">
  <small><sup>*</sup> Corresponding author</small>
</div>

<br>

<div align="center">
  <a href="https://arxiv.org/abs/2611.35425"><img src="https://img.shields.io/badge/arXiv-2611.35425-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/H2Q0727/ICSA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E.svg" alt="Hugging Face"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-3776AB.svg" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.10.0%2Bcu128-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License"></a>
</div>

<br>

<p align="center">
  <img src="./figures/pipeline.png" alt="Pipeline of the proposed ICSA framework" width="100%">
  <br>
  <em>Overview of the proposed <strong>ICSA</strong> framework: (a) Source Model Reliability Estimation, (b) Collaborative Distillation, (c) Iterative Adaptation, and (d) Reliability-Weighted Inference.</em>
</p>

---

## 📣 News

* **[2026.12]** Official PyTorch code, split protocols, and pretrained/source/adapted weights are released on [Hugging Face](https://huggingface.co/H2Q0727/ICSA).
* **[2026.11]** Our paper is available on [arXiv](https://arxiv.org/abs/2611.35425).

---

## 📖 Introduction

This repository provides the official PyTorch implementation of **ICSA** (*Iterative Collaborative Source-free Adaptation for Unseen Face Forgery Detection*).

How can detectors trained on known face forgeries recognize an unseen forgery method when the original source training data are unavailable? Because forgery artifacts are far less salient than high-level semantic cues, existing source-free domain adaptation methods often suffer from negative transfer on face forgery detection. **ICSA** addresses this challenge with three components:

1. **Source Model Reliability Estimation:** Evaluates each source expert per target sample by combining cross-expert prediction consensus and feature-prototype alignment.
2. **Collaborative Distillation:** Updates each expert by combining EMA self-distillation (weak-to-strong view consistency with teacher centering) and reliability-weighted multi-source distillation from its peers.
3. **Iterative Adaptation:** Alternates between reliability estimation and collaborative distillation over multiple rounds to progressively refine all source experts without accessing source data or target labels.

---

## 📊 Main Results

We evaluate ICSA on **DF40** using Xception backbones under two leave-one-out protocols (five source experts per target, three adaptation rounds). All numbers below are **Frame-Level AUC (%)**, and the best results among adaptation methods are in **bold**.

### Within-Category Adaptation (18 Target Domains)

In each category (**FS**: Face Swapping, **FR**: Face Reenactment, **EFS**: Entire Face Synthesis), each of the six methods serves as the unseen target while the other five serve as source experts.

| Method | Venue | FS Avg. (6) | FR Avg. (6) | EFS Avg. (6) | Overall Avg. (18) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vanilla | — | 89.32 | 93.91 | 73.99 | 85.74 |
| CAiDA | NeurIPS'21 | 72.51 | 85.36 | 83.64 | 80.50 |
| DECISION | CVPR'21 | 84.60 | 88.93 | 87.71 | 87.08 |
| OBBV | ICML'23 | 80.59 | 88.30 | 83.07 | 83.99 |
| DATE | AAAI'23 | 83.31 | 88.36 | 69.79 | 80.48 |
| EAAF | TPAMI'24 | 85.78 | 90.17 | 73.75 | 83.23 |
| Bi-ATEN | AAAI'24 | 83.46 | 89.79 | 74.62 | 82.62 |
| SEA | TPAMI'25 | 77.77 | – | – | – |
| **ICSA (Ours)** | **arXiv'26** | **90.85** | **92.88** | **92.33** | **92.02** |

### Cross-Category Adaptation (6 Target Domains)

Two methods are selected from each category (`InSwapper`, `e4s`, `StyleGAN-XL`, `DiT-XL/2`, `FOMM`, `Wav2Lip`). Each target uses the other five experts across all categories.

| Method | Venue | InSwapper | e4s | StyleGAN-XL | DiT-XL/2 | FOMM | Wav2Lip | Avg. (6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla | — | 79.41 | 76.25 | 76.92 | 64.01 | 93.44 | 65.86 | 75.98 |
| CAiDA | NeurIPS'21 | 58.13 | 64.94 | 80.14 | 53.83 | 95.29 | 52.98 | 67.55 |
| DECISION | CVPR'21 | 65.85 | 87.07 | 84.98 | 53.16 | 96.27 | 52.17 | 73.25 |
| OBBV | ICML'23 | 51.04 | 66.77 | 57.52 | 60.77 | 75.46 | 51.53 | 60.52 |
| DATE | AAAI'23 | 62.24 | 82.77 | 97.42 | 49.29 | 96.41 | 48.90 | 72.84 |
| EAAF | TPAMI'24 | 63.61 | 65.88 | 88.63 | 52.95 | 96.27 | 55.61 | 70.49 |
| Bi-ATEN | AAAI'24 | 58.91 | 71.42 | **98.46** | 54.80 | **98.33** | 55.54 | 72.91 |
| SEA | TPAMI'25 | 58.67 | 52.93 | 89.99 | 58.59 | 94.22 | 61.44 | 69.31 |
| **ICSA (Ours)** | **arXiv'26** | **79.87** | **93.74** | 94.77 | **63.53** | 98.20 | **69.21** | **83.22** |

> [!NOTE]
> Adaptation and evaluation operate on the same target frames. Labels are read only during evaluation.

---

## 🚀 Getting Started

- [1. Environment Setup](#1-environment-setup)
- [2. Data and Pretrained Weights](#2-data-and-pretrained-weights)
- [3. Train Source Experts](#3-train-source-experts)
- [4. Target Adaptation](#4-target-adaptation)
- [5. Evaluation](#5-evaluation)

### 1. Environment Setup

Run all commands from the repository root. We recommend using [Conda](https://docs.conda.io/) to manage the environment:

```bash
git clone https://github.com/OUC-VAS/ICSA.git
cd ICSA

conda create -n icsa python=3.10
conda activate icsa
python -m pip install -r requirements.txt
```

**Reference Environment:**
```text
- OS: Ubuntu 24.04.3 LTS (x86_64)
- Python: 3.10
- PyTorch: 2.10.0+cu128 (CUDA 12.8)
- GPU: NVIDIA GeForce RTX 3090
```

### 2. Data and Pretrained Weights

1. **Datasets:** Obtain the preprocessed data from [DF40](https://arxiv.org/abs/2406.13495). Preserve the original video directories and frame filenames so they match the relative paths in the provided JSON splits.
> [!NOTE]
> The official DF40 GitHub repository (`YZY-stack/DF40`) is currently unavailable (404). Please refer to the [DF40 paper](https://arxiv.org/abs/2406.13495) for dataset access details.We will update the link once the official repository is restored.
2. **Weights ([Hugging Face](https://huggingface.co/H2Q0727/ICSA)):** All main-experiment Xception weights are hosted at [`H2Q0727/ICSA`](https://huggingface.co/H2Q0727/ICSA), including:
   - `pretrained/xception-b5690688.pth` — ImageNet initialization for source training.
   - `source_models/` — 18 trained source experts (`<suite>/<domain>/ckpt_best.pth`); download to skip Step 3 and run adaptation directly.
   - `adapted_models/` — 24 adapted 5-expert ensembles (18 within-category + 6 cross-category); download to skip Steps 3–4 and evaluate directly.

You can download files directly from the [Hugging Face repository](https://huggingface.co/H2Q0727/ICSA) or via CLI (install once with `pip install -U huggingface_hub`):

```bash
# Download all weights into the repository root
hf download H2Q0727/ICSA --include "pretrained/*" --include "source_models/*" --include "adapted_models/*" --local-dir .

# Or download selectively:
hf download H2Q0727/ICSA --include "pretrained/*" --local-dir .
hf download H2Q0727/ICSA --include "source_models/*" --local-dir .
hf download H2Q0727/ICSA --include "adapted_models/xception_within_category/FR/wav2lip/*" --local-dir .
```


Organize the directories under the repository root as follows:

```text
ICSA/
├── pretrained/
│   └── xception-b5690688.pth
├── source_models/                         # optional (from Hugging Face or Step 3)
│   └── <suite>/<domain>/ckpt_best.pth
├── adapted_models/                        # optional (from Hugging Face for direct evaluation)
│   ├── xception_within_category/<suite>/<target>/
│   └── xception_cross_category/<target>/
└── deepfakes_detection_datasets/
    ├── DF40_train/
    ├── DF40/
    └── FaceForensics++/
        └── original_sequences/youtube/c23/frames/
```

The provided [within-category splits](protocols_json/within_category) cover 18 forgery domains across three categories, and the [cross-category protocols](protocols_json/cross_category) reuse the same splits with ordered source expert lists:

| Category | Suite | Forgery Domains |
| :--- | :---: | :--- |
| Face Swapping | `FS` | `blendface`, `inswap`, `simswap`, `facedancer`, `e4s`, `mobileswap` |
| Face Reenactment | `FR` | `fomm`, `danet`, `facevid2vid`, `mcnet`, `sadtalker`, `wav2lip` |
| Entire Face Synthesis | `EFS` | `DiT`, `rddm`, `StyleGANXL`, `VQGAN`, `StyleGAN3`, `ddim` |

- Source training reads `protocols_json/within_category/source/*_ff.json#train`
- Source checkpoint selection reads `protocols_json/within_category/source/*_ff.json#val`
- Target adaptation and evaluation read `protocols_json/within_category/target/*_ff.json#target`

### 3. Train Source Experts

> [!NOTE]
> If you prepare to use the weights of `source_models/` downloaded from Hugging Face, you can skip this step and proceed directly to [Step 4](#4-target-adaptation). Running this step will overwrite existing checkpoints under `source_models/`; set `SOURCE_ROOT=<custom_dir>` to save newly trained weights to a separate directory.

Train one Xception expert independently for each domain across the three suites:

```bash
for suite in FS FR EFS; do
    bash run_icsa_train_source.sh "$suite"
done
```

Each expert trains for 10 epochs and saves the checkpoint with the highest source validation AUC to:
```text
source_models/<suite>/<domain>/ckpt_best.pth
```
Both within-category and cross-category adaptation protocols reuse these checkpoints.

### 4. Target Adaptation

**Single target (Quick Start):** Hold out `wav2lip` and adapt the other five reenactment experts to its unlabeled frames:

```bash
bash run_icsa_adapt_within_category.sh FR --targets wav2lip
```

**Full Benchmarks:**

```bash
# All 18 within-category targets (FS, FR, EFS)
bash run_icsa_adapt_within_category_all.sh

# All 6 cross-category targets
bash run_icsa_adapt_cross_category.sh
```

### 5. Evaluation

#### Option A: Evaluate Released Adapted Weights (from Hugging Face)

After downloading `adapted_models/` from [`H2Q0727/ICSA`](https://huggingface.co/H2Q0727/ICSA), each target directory contains `checkpoints/r03.pt` (the 5 adapted student experts after round 3) and a minimal `run.yaml`. Run full inference directly using `--run-dir`:

```bash
# Within-category example (FR / wav2lip)
python -m adapt.evaluate --run-dir adapted_models/xception_within_category/FR/wav2lip --state 3

# Cross-category example (DiT)
python -m adapt.evaluate --run-dir adapted_models/xception_cross_category/DiT --state 3
```

You can also evaluate a standalone `r03.pt` checkpoint without `run.yaml` by specifying `--checkpoint` and `--manifest`:

```bash
python -m adapt.evaluate \
  --checkpoint adapted_models/xception_within_category/FR/wav2lip/checkpoints/r03.pt \
  --manifest "protocols_json/within_category/target/wav2lip_ff.json#target"
```

Pass `--output path/to/eval.csv` to save the full metrics table to CSV. In the printed output, **`soft frame auc`** correspond to the reliability-weighted ICSA ensemble reported in the paper (`uniform` is equal-weight averaging; `expert_0`–`expert_4` are individual adapted source model).

#### Option B: Evaluate Your Own Adaptation Runs

Each adaptation run writes `metrics.csv`, per-round prediction caches (`cache/r00.pt`–`r03.pt`), and final student weights (`checkpoints/r03.pt`) under:
- Within-category: `outputs/xception_within_category/<suite>/<target>/seed3407_<TIMESTAMP>/`
- Cross-category: `outputs/xception_cross_category/<target>/seed3407_<TIMESTAMP>/`

Set `RUN_DIR` to the timestamped run directory printed by the launcher:

```bash
RUN_DIR="outputs/xception_within_category/FR/wav2lip/seed3407_TIMESTAMP"

# Recompute metrics from cached round-3 predictions (fast, no GPU inference)
python -m adapt.evaluate --run-dir "$RUN_DIR" --state 3 --cached

# Run full inference using the saved final weights
python -m adapt.evaluate --run-dir "$RUN_DIR" --state 3
```

In `metrics.csv`, the main reported numbers correspond to `state=r03`, `split=eval`, `object=soft`, `level=frame`, and `metric=auc`.

---

## 💐 Acknowledgements

We would like to thank the contributors of [DF40](https://arxiv.org/abs/2406.13495) and [FaceForensics++](https://github.com/ondyari/FaceForensics) for their open research and contributions.

---

## 📝 Citation

If you find this work helpful for your research, please consider starring ⭐ this repository and citing our paper:

```bibtex
@misc{huang2026iterativecollaborativesourcefreeadaptation,
      title={Iterative Collaborative Source-free Adaptation for Unseen Face Forgery Detection},
      author={Hanqing Huang and Junlin Lai and Keji Song and Jiaran Zhou and Yanbo Fan and Yuezun Li},
      year={2026},
      eprint={2611.35425},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.35425}
}
```

---

## 📄 License

This repository is licensed under the Creative Commons Attribution-NonCommercial 4.0 International License ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). It is intended for academic research purposes only. Commercial use is prohibited.
