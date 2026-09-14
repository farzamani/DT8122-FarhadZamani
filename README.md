# Multimodal VAE for TCGA Multi-Omics Integration

This repository is the poster + prototype submission for the **DT8122 Probabilistic Artificial Intelligence** course assignment at **NTNU**.

A multimodal Variational Autoencoder that fuses four TCGA omics modalities — mRNA, miRNA, DNA methylation, gene-level CNV — into a shared latent space, evaluated on cancer-type clustering and tumor-purity regression. Four fusion strategies are compared: PoE, MoE, Concat, and Shared (this project's own contribution).

## Model overview

<p align="center">
  <img src="posters/figures/concept/Multimodal VAE Fusion.svg" width="45%" alt="Multimodal VAE fusion architecture (PoE / MoE / Concat)">
  <img src="posters/figures/concept/Multimodal VAE Shared.svg" width="45%" alt="Shared-encoder multimodal VAE architecture">
</p>

*Left:* per-modality encoders combined via PoE/MoE/Concat fusion into one latent space. *Right:* the Shared architecture, this project's own contribution, using a single encoder across modalities.

## Repository structure

```
.
├── Poster1 - Farhad Zamani.pdf   # Poster 1: VAE concepts
├── Poster2 - Farhad Zamani.pdf   # Poster 2: this project's results
├── posters/                      # LaTeX source + figures for both posters
├── src/                          # Model, training, and evaluation code
│   ├── config.py                 # Hyperparameters
│   ├── data/tcga.py              # Loads data/tcga/*.tsv into the training format
│   ├── models/                   # VAE, fusion strategies (PoE/MoE/Concat/Shared)
│   ├── train.py                  # Training loop
│   └── evaluate.py               # Metrics + figures
├── scripts/
│   ├── run_prototype.py          # Entry point: trains all models, evaluates, saves figures
│   └── prepare_data.py           # Reference only — regenerates data/tcga/ from raw downloads
├── data/tcga/                    # Bundled dataset (2,270 patients) — no download needed
├── pyproject.toml                # Pinned dependencies + Python version requirement
└── README.md                     
```

## Data

The bundled dataset in `data/tcga/` was downloaded and pre-processed from GDC using the [download-tcga](https://github.com/farzamani/download-tcga/) pipeline.

## Setup

Run below to install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run

```bash
python scripts/run_prototype.py
```

This loads the bundled dataset in `data/tcga/`, splits it 70/15/15 (train/val/test, stratified by cancer type), trains all 8 models (4 fusion strategies + 4 unimodal baselines), and evaluates every metric on the held-out test split. No external downloads or manual file edits are needed.

Output (written to `results/`):
- `results/svg/`, `results/pdf/` — all figures.
- `results/results.json` — full metrics summary.

Optional flags: `--epochs 20` (quick smoke test, ~1 min), `--seed 123`, `--output /path/to/results`.

## Finding: KL warm-up and posterior collapse

With no KL warm-up (β=1 from epoch 1), Concat fusion collapses completely (KL → ~1e-9, ARI = 0). A 30-epoch linear KL warm-up (`kl_warmup_epochs` in `src/config.py`, default `30`) fixes this entirely, with no architecture change. Referenced from Poster 1, Section 5.

## Compiling the posters (optional)

```bash
brew install tectonic
cd posters
tectonic poster1.tex
tectonic poster2.tex
```

## License

MIT
