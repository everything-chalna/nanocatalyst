# nanocatalyst

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/everythingchalna/nanocatalyst/actions/workflows/ci.yml/badge.svg)](https://github.com/everythingchalna/nanocatalyst/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A catalyst structure generation model you can train for **under $30** (96 min on TPU v5p-8), or **free** via Google's [TRC program](https://sites.research.google/trc/). One flag — `--depth 8` — configures everything: model size, learning rate, batch size, training horizon. Built on Karpathy's [nanochat](https://github.com/karpathy/nanochat) and JAX/Flax.

[CatGPT](https://github.com/SeoinBack/CatGPT) ([JACS 2024](https://doi.org/10.1021/jacs.4c11504)) proved that LLMs can generate novel catalyst structures, but reproducing it requires 2M training samples, 100M+ parameters, and 30 epochs on an RTX 3090. That cost was the motivation for this project — nanocatalyst reaches 95% generation validity with **11x less data** and **4x fewer parameters**.

## Results

```
Model:    25.2M params (depth=8, n_embd=512, n_layer=8, n_head=8)
Data:     173,665 train / 9,644 val
Training: 20 epochs, 96 min on TPU v5p-8 (~$27, free via TRC)
Result:   val_loss=0.9288
```

### Benchmark (CuPt3 + OH, T=0.8, top_k=40, 100 samples)

| Check | Result | Note |
|-------|--------|------|
| Parseable | 100/100 | All generated strings are valid format |
| Element Match | 100/100 | Constrained decoding eliminates hallucination |
| Lattice Valid | 100/100 | |
| Angles Valid | 100/100 | |
| Volume Valid | 100/100 | |
| Min Distance (>= 0.5A) | 95/100 | Only failure mode: overlapping atoms |
| **Generation Validity** | **95/100 (95.0%)** | |
| **Uniqueness** | **95/95 (100.0%)** | |

### Comparison

| | CatGPT | CatGPT-BP | **Ours** |
|---|---|---|---|
| Training data | 2M (OC20) | same | 174K |
| Parameters | ~100M+ | same | 25.2M |
| Generation Validity | 99.7% | 99.7% | 95.0% |
| Structural Validity | 68.6% | 100% (bypass) | 95.0% |
| Uniqueness | 20.8% (T=1.0) | — | 100% (T=0.8) |
| Bypass needed | No | Yes | No |
| Training cost | RTX 3090, 30 epochs | same | ~$27 (96 min) |

## Quick Start

### Install

```bash
pip install -e .               # core (CPU/GPU)
pip install -e ".[tpu]"        # TPU backend
pip install -e ".[eval]"       # evaluation (pymatgen, matminer)
```

### Data

```bash
# 1. Download OC20 S2EF (200K subset)
wget https://dl.fbaipublicfiles.com/opencatalystproject/data/s2ef_train_200K.tar
tar -xf s2ef_train_200K.tar -C data/raw/

# 2. Build dataset + tokenizer + pre-tokenize
python -m catalyst.data.make_dataset --src data/raw/s2ef_train_200K --dst data/processed
python -m catalyst.tokenizer.train_tokenizer --src data/processed/train.parquet --dst data/tokenizer_v3 --tokenizer-type wordlevel --digit-grouping pair
python -m catalyst.model.prepare_data --src data/processed/train.parquet --dst data/tokenized_v3/train.parquet --tokenizer data/tokenizer_v3 --seq-len 2048
```

### Train

```bash
python -m catalyst.train --depth 8 \
    --data data/tokenized_v3 --tokenizer data/tokenizer_v3 \
    --epochs 20 --output-dir runs --run-name v3_depth8 \
    --mlp-type relu2 --logit-cap 15.0
```

### Generate & Evaluate

```bash
# Generate
python -m catalyst.generate \
    --checkpoint runs/v3_depth8/ckpt_best --tokenizer data/tokenizer_v3 \
    --composition CuPt3 --adsorbate OH --n-samples 100 --temperature 0.8

# Evaluate
python -m catalyst.eval.benchmark \
    --checkpoint-dir runs/v3_depth8/ckpt_best --tokenizer data/tokenizer_v3 \
    --train-data data/tokenized_v3/train.parquet \
    --composition CuPt3 --adsorbate OH --n-samples 100 --temperature 0.8
```

## Architecture

```
depth ──┬── n_embd  = depth x 64       (depth=8 → 512)
        ├── n_head  = n_embd / 64
        ├── n_layer = depth
        └── mlp_dim = n_embd x 2

Transformer block:
  x → RMSNorm → Attention (QK-norm, RoPE, causal) → +residual (λ)
    → RMSNorm → ReLU² MLP → +residual (λ)

Output: Embed → Blocks × n_layer → RMSNorm → lm_head (weight-tied) → softcap(15)
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full details (pipeline, tokenizer internals, training, constrained decoding, evaluation).

## Project Structure

```
catalyst/
├── config.py              # Single --depth parameter
├── train.py               # pmap training, WSD schedule
├── generate.py            # Constrained decoding
├── loader.py              # Zero-copy parquet loading
├── sweep.py               # Depth sweep
├── hub.py                 # HuggingFace Hub download
├── model/
│   ├── transformer.py     # Flax transformer
│   └── prepare_data.py    # Pre-tokenize
├── data/
│   ├── serializer.py      # Structure ↔ text
│   └── make_dataset.py    # OC20 → parquet
├── tokenizer/
│   └── train_tokenizer.py # WordLevel (2-digit pair)
└── eval/
    ├── benchmark.py       # Validity, Uniqueness, Novelty
    ├── coverage.py        # Coverage Recall/Precision, EMD
    └── composition_coverage.py
```

## Pretrained Checkpoints

```bash
pip install -e ".[hub]"
```

```python
from catalyst.hub import download_checkpoint
ckpt_path = download_checkpoint("everythingchalna/nanocatalyst")
```

## Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full technical reference

## Acknowledgments

Training compute was provided by the [Google TPU Research Cloud (TRC)](https://sites.research.google/trc/) program.

Inspired by [nanoGPT](https://github.com/karpathy/nanoGPT) / [nanochat](https://github.com/karpathy/nanochat) (Karpathy) and [CatGPT](https://github.com/SeoinBack/CatGPT) (Mok et al., JACS 2024).
