"""Configuration dataclass for the multimodal VAE prototype.

All hyperparameters are collected here so that experiments can be
reproduced by changing a single object.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Config:
    """Global configuration for data, model, and training.

    Attributes
    ----------
    n_clusters : int
        Number of ground-truth cancer types (TCGA-BRCA, HNSC, LGG, THCA, LUAD).
    modality_dims : Dict[str, int]
        Feature dimensionality for each omics modality, matching the
        bundled subset produced by ``scripts/prepare_data.py``.
    vae_latent_dim : int
        Dimensionality of the VAE's learned latent space.
    hidden_dims : Dict[str, List[int]]
        Per-modality hidden layer widths, e.g. ``[128, 64]`` is a two-layer
        network narrowing from 128 to 64. Sized relative to each
        modality's own feature count below (e.g. miRNA has only 200 raw
        features, so it gets a narrower network than mRNA's 2000) —
        adjust any entry independently, or add more entries for a deeper
        network (e.g. ``[256, 128, 64]``).
    trunk_hidden_dims : List[int]
        Hidden layer widths for "concat" fusion's single encoder and
        "shared" fusion's shared trunk, both of which operate on a merged,
        larger input than any single modality.
    n_epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        Adam learning rate.
    beta : float
        KL divergence weight (β-VAE style; 1.0 = standard VAE).
    train_split : float
        Fraction of data used for training (rest for evaluation).
    seed : int
        Random seed for reproducibility.
    """

    n_clusters: int = 5
    modality_dims: Dict[str, int] = field(default_factory=lambda: {
        "mrna": 2000,
        "mirna": 200,
        "methylation": 1000,
        "cnv_gene": 500,
    })

    # --- Model ---
    vae_latent_dim: int = 32
    # Sized relative to each modality's own feature count (see docstring
    # above) rather than one width for everything — e.g. miRNA's 200 raw
    # features don't warrant the same 256-wide layer mRNA's 2000 do.
    hidden_dims: Dict[str, List[int]] = field(default_factory=lambda: {
        "mrna": [512, 256],
        "mirna": [128, 64],
        "methylation": [256, 128],
        "cnv_gene": [128, 64],
    })
    trunk_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    beta: float = 1.0

    # --- Training ---
    n_epochs: int = 150
    batch_size: int = 64
    learning_rate: float = 1e-3
    train_split: float = 0.8
    # Linear ramp of the KL weight from 0 to beta over the first N epochs.
    # Without this (N=0, beta=1.0 from epoch 1), the "concat" fusion
    # strategy suffers total posterior collapse on this data (KL -> 0,
    # every sample maps to the same latent point, ARI=0) — verified
    # empirically: N=30 fixes it and concat becomes competitive with PoE
    # (ARI ~0.95 vs 0.00 without warmup). PoE/Shared don't collapse even
    # at N=0 since their per-modality sub-encoders give the optimizer
    # more escape routes from the trivial mu=0,logvar=0 solution, but
    # N=30 is kept for all fusion types for a fair, consistent comparison.
    kl_warmup_epochs: int = 30

    # --- Misc ---
    seed: int = 42

    @property
    def modality_names(self) -> list:
        return list(self.modality_dims.keys())
