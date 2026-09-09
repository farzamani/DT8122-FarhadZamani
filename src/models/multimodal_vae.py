"""Multimodal VAE with configurable fusion strategy.

This is the core model for the prototype.  It supports three fusion
strategies for combining per-modality posteriors into a shared latent:

  - ``"poe"``  : Product-of-Experts  (Wu & Goodman, 2018)
  - ``"moe"``  : Mixture-of-Experts  (Shi et al., 2019)
  - ``"concat"``: Concatenation baseline

Each modality has its own encoder and decoder.  The shared latent z is
sampled once and used to reconstruct all modalities.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, List

from .vae import Encoder, Decoder, reparameterize, kl_divergence, reconstruction_loss, elbo_loss
from .fusion import product_of_experts, mixture_of_experts, ConcatFusion, SharedEncoder, SharedDecoder


class MultimodalVAE(nn.Module):
    """Multimodal VAE with per-modality encoders/decoders and a fusion module.

    Parameters
    ----------
    modality_dims : Dict[str, int]
        ``{modality_name: feature_dimension}``.
    hidden_dims : Dict[str, List[int]]
        Per-modality hidden layer widths, e.g. ``{"mrna": [256, 256],
        "mirna": [128, 64]}``. Each list is a sequence of hidden layer
        sizes (one entry per layer, so ``[128, 64]`` is a two-layer
        network narrowing from 128 to 64) — this lets a small modality
        like miRNA (200 raw features) use a narrower network than a large
        one like mRNA (2000 features), and lets the depth be adjusted
        independently per modality. Used by PoE/MoE's per-modality
        encoders/decoders, and by ``"shared"`` fusion's per-modality
        sub-networks (before/after the shared trunk).
    latent_dim : int
        Shared latent space dimensionality.
    fusion : str
        One of ``"poe"``, ``"moe"``, ``"concat"``, ``"shared"``.
    beta : float
        KL weight (β-VAE).
    embed_dim : int
        Per-modality embedding size used only by ``"shared"`` fusion (the
        width of each modality's sub-network output, before the shared
        trunk).
    trunk_hidden_dims : List[int]
        Hidden layer widths for ``"concat"``'s single encoder (over all
        concatenated raw features) and for ``"shared"``'s shared trunk
        (over concatenated per-modality embeddings) — both operate on a
        merged, larger input than any single modality, so they use one
        shared width/depth rather than a per-modality one.
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        hidden_dims: Dict[str, List[int]],
        latent_dim: int = 32,
        fusion: str = "poe",
        beta: float = 1.0,
        embed_dim: int = 128,
        trunk_hidden_dims: List[int] = None,
    ):
        super().__init__()
        self.modality_dims = modality_dims
        self.modality_names = list(modality_dims.keys())
        self.latent_dim = latent_dim
        self.fusion_type = fusion
        self.beta = beta
        trunk_hidden_dims = trunk_hidden_dims if trunk_hidden_dims is not None else [256, 256]

        if fusion == "concat":
            total_dim = sum(modality_dims.values())
            self.concat_encoder = ConcatFusion(total_dim, trunk_hidden_dims, latent_dim)
        elif fusion == "shared":
            self.shared_encoder = SharedEncoder(
                modality_dims, hidden_dims, embed_dim, trunk_hidden_dims, latent_dim
            )
        else:
            # Per-modality encoders, fused post-hoc via PoE/MoE
            self.encoders = nn.ModuleDict({
                mod: Encoder(dim, hidden_dims[mod], latent_dim)
                for mod, dim in modality_dims.items()
            })

        if fusion == "shared":
            self.shared_decoder = SharedDecoder(
                modality_dims, hidden_dims, embed_dim, trunk_hidden_dims, latent_dim
            )
        else:
            # Per-modality decoders (independent of the fusion strategy).
            # Hidden dims are mirrored (reversed) so the decoder expands
            # back up in the opposite order the encoder narrowed down in,
            # e.g. encoder dim->128->64->latent, decoder latent->64->128->dim.
            self.decoders = nn.ModuleDict({
                mod: Decoder(latent_dim, list(reversed(hidden_dims[mod])), dim)
                for mod, dim in modality_dims.items()
            })

    def encode(self, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode all modalities and fuse into a shared posterior.

        Returns (mu, logvar) of the joint posterior q(z|x_1,...,x_K).
        """
        if self.fusion_type == "concat":
            x_concat = torch.cat([data[mod] for mod in self.modality_names], dim=1)
            return self.concat_encoder(x_concat)

        if self.fusion_type == "shared":
            return self.shared_encoder(data)

        # Per-modality posteriors, fused post-hoc
        mu_list, logvar_list = [], []
        for mod in self.modality_names:
            mu, logvar = self.encoders[mod](data[mod])
            mu_list.append(mu)
            logvar_list.append(logvar)

        if self.fusion_type == "poe":
            return product_of_experts(mu_list, logvar_list)
        elif self.fusion_type == "moe":
            return mixture_of_experts(mu_list, logvar_list, training=self.training)
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

    def decode(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Decode the shared latent into per-modality reconstructions."""
        if self.fusion_type == "shared":
            return self.shared_decoder(z)
        return {mod: self.decoders[mod](z) for mod in self.modality_names}

    def forward(
        self, data: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Full forward pass: encode → reparameterize → decode.

        Returns (reconstructions, mu, logvar).
        """
        mu, logvar = self.encode(data)
        z = reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def loss_function(
        self,
        data: Dict[str, torch.Tensor],
        recon: Dict[str, torch.Tensor],
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the multimodal ELBO loss.

        Reconstruction is summed over modalities (each modality contributes
        equally), KL is computed on the fused posterior.
        """
        total_recon = sum(
            reconstruction_loss(recon[mod], data[mod])
            for mod in self.modality_names
        )
        kl = kl_divergence(mu, logvar)
        total, recon_val, kl_val = elbo_loss(total_recon, kl, self.beta)
        return total, recon_val, kl_val

    @torch.no_grad()
    def get_latent(
        self, data: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Return the mean of the fused posterior (for clustering / viz)."""
        mu, _ = self.encode(data)
        return mu

    @torch.no_grad()
    def encode_from_subset(
        self, data: Dict[str, torch.Tensor], input_modalities: List[str]
    ) -> torch.Tensor:
        """Return the fused latent mean using only a *subset* of modalities
        as input, for every fusion strategy — e.g. "encode from mRNA
        alone" is ``encode_from_subset(data, ["mrna"])``.

        PoE and MoE combine *per-modality posteriors*, so a missing
        modality is simply an expert left out of the sum/mixture — no
        architecture change needed. Concat and Shared instead take one
        fixed-size input built from *all* modalities at once, so a missing
        modality there is zero-imputed (its raw features replaced with
        zeros) before the usual forward pass; the encoder still sees a
        full-width input, just with no signal from the missing modality.
        """
        if self.fusion_type in ("poe", "moe"):
            mu_list, logvar_list = [], []
            for mod in input_modalities:
                mu, logvar = self.encoders[mod](data[mod])
                mu_list.append(mu)
                logvar_list.append(logvar)
            if self.fusion_type == "poe":
                mu, _ = product_of_experts(mu_list, logvar_list)
            else:
                mu, _ = mixture_of_experts(mu_list, logvar_list, training=False)
            return mu

        # concat / shared: zero-impute the modalities not in the subset.
        zeroed = {
            mod: data[mod] if mod in input_modalities else torch.zeros_like(data[mod])
            for mod in self.modality_names
        }
        mu, _ = self.encode(zeroed)
        return mu


class UnimodalVAE(nn.Module):
    """Single-modality VAE baseline.

    Uses the same encoder/decoder architecture as one branch of the
    multimodal VAE, so comparisons are fair.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int = 32,
        beta: float = 1.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, list(reversed(hidden_dims)), input_dim)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def loss_function(self, x, recon, mu, logvar):
        recon_loss = reconstruction_loss(recon, x)
        kl = kl_divergence(mu, logvar)
        total, r, k = elbo_loss(recon_loss, kl, self.beta)
        return total, r, k

    @torch.no_grad()
    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder(x)
        return mu
