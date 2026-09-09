"""Fusion strategies for combining per-modality variational posteriors.

Each modality encoder produces a Gaussian posterior q_k(z|x_k) = N(μ_k, σ_k²).
The fusion module combines K such posteriors into a single joint posterior
q(z|x_1, ..., x_K).

Three strategies are implemented:

1. **Product-of-Experts (PoE)** — multiplies the individual Gaussians.
   For Gaussians this has a closed form: the combined precision is the sum
   of individual precisions, and the combined mean is the precision-weighted
   average of individual means.  The result is *tighter* than any single
   expert (variance ≤ min individual variance).

2. **Mixture-of-Experts (MoE)** — takes a uniform mixture of the individual
   posteriors.  During training a single modality is randomly subsampled
   (following Shi et al., 2019), which makes the model robust to modality
   dominance but yields a looser joint posterior.

3. **Concatenation** — concatenates all modality features and passes them
   through a single shared encoder.  This is the simplest baseline and
   does not use per-modality posteriors at all.

4. **Shared** (intermediate fusion) — unlike PoE/MoE (each modality gets
   its own posterior, combined *after* encoding) or Concat (raw features
   concatenated *before* any modality-specific processing), this first
   extracts a per-modality embedding with a small modality-specific
   sub-network, then concatenates those embeddings and passes them
   through a *shared trunk* network before the latent bottleneck. The
   decoder mirrors this: latent -> shared trunk -> per-modality output
   heads. So modalities interact through one shared network rather than
   only at the point of fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

from .vae import _mlp_layers


def product_of_experts(
    mu_list: list, logvar_list: list
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine Gaussian experts via product-of-experts.

    Parameters
    ----------
    mu_list : list of Tensor
        Each tensor has shape (batch, latent_dim).
    logvar_list : list of Tensor
        Log-variance, same shape as mu_list.

    Returns
    -------
    mu : Tensor
        Combined mean, shape (batch, latent_dim).
    logvar : Tensor
        Combined log-variance, shape (batch, latent_dim).
    """
    # Clamp each expert's logvar before exponentiating: with only one or
    # two experts (e.g. the modality-subset ablation, where a single very
    # confident expert has nothing to average against), an unclamped
    # variance can underflow to exactly 0, making its precision 1/var
    # overflow to inf and mu = (m/0)/(sum 1/var) evaluate to inf/inf = NaN.
    # This never showed up in normal 4-expert training, only in the
    # missing-modality inference path, since the other experts' finite
    # precisions previously kept the sum away from this edge case.
    logvar_list = [torch.clamp(lv, min=-10.0, max=10.0) for lv in logvar_list]
    var_list = [torch.exp(lv) for lv in logvar_list]
    # Precision-weighted mean
    T = sum(1.0 / v for v in var_list)  # (batch, latent_dim)
    mu = sum(m / v for m, v in zip(mu_list, var_list)) / T
    # Combined variance = 1 / sum of precisions
    var = 1.0 / T
    # Clamp variance to avoid numerical instability (too tight posterior)
    var = torch.clamp(var, min=1e-4)
    logvar = torch.log(var)
    return mu, logvar


def mixture_of_experts(
    mu_list: list, logvar_list: list, training: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine Gaussian experts via mixture-of-experts (uniform mixture).

    During training, a single expert is randomly selected per forward pass
    (subsampling strategy from Shi et al., 2019).  At eval time the
    average of all experts is used.

    Parameters
    ----------
    mu_list, logvar_list : list of Tensor
    training : bool
        Whether the calling model is in training mode.

    Returns
    -------
    mu, logvar : Tensor
    """
    if training:
        # Training: randomly pick one expert
        idx = torch.randint(len(mu_list), (1,)).item()
        return mu_list[idx], logvar_list[idx]
    else:
        # Eval: average the experts
        mu = sum(mu_list) / len(mu_list)
        # Average variance (not precision) for the mixture
        var = sum(torch.exp(lv) for lv in logvar_list) / len(logvar_list)
        logvar = torch.log(var + 1e-8)
        return mu, logvar


class ConcatFusion(nn.Module):
    """Concatenation fusion: a single encoder over all modality features.

    This replaces the per-modality encoder + fusion step with a single
    MLP that takes the concatenated features as input.
    """

    def __init__(self, total_input_dim: int, hidden_dims: List[int], latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(*_mlp_layers(total_input_dim, hidden_dims))
        last_dim = hidden_dims[-1] if hidden_dims else total_input_dim
        self.fc_mu = nn.Linear(last_dim, latent_dim)
        self.fc_logvar = nn.Linear(last_dim, latent_dim)

    def forward(self, x_concat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x_concat)
        return self.fc_mu(h), self.fc_logvar(h)


class SharedEncoder(nn.Module):
    """Intermediate fusion encoder: per-modality feature extractor ->
    concat -> shared trunk -> (μ, log σ²).

    Each modality first passes through its own small sub-network (so the
    raw feature scales/semantics of e.g. methylation beta values vs. log
    counts are handled separately), producing an ``embed_dim``-sized
    embedding per modality. Those embeddings are concatenated and passed
    through a shared trunk MLP before the latent bottleneck — modalities
    only interact once, inside the shared trunk, rather than being kept
    fully independent until a closed-form fusion rule (PoE/MoE) combines
    them.
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        hidden_dims: Dict[str, List[int]],
        embed_dim: int,
        trunk_hidden_dims: List[int],
        latent_dim: int,
    ):
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.modality_encoders = nn.ModuleDict({
            mod: nn.Sequential(
                *_mlp_layers(dim, hidden_dims[mod]),
                nn.Linear(hidden_dims[mod][-1] if hidden_dims[mod] else dim, embed_dim),
                nn.ReLU(),
            )
            for mod, dim in modality_dims.items()
        })
        trunk_in = embed_dim * len(modality_dims)
        self.trunk = nn.Sequential(*_mlp_layers(trunk_in, trunk_hidden_dims))
        trunk_out = trunk_hidden_dims[-1] if trunk_hidden_dims else trunk_in
        self.fc_mu = nn.Linear(trunk_out, latent_dim)
        self.fc_logvar = nn.Linear(trunk_out, latent_dim)

    def forward(self, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        embeds: List[torch.Tensor] = [
            self.modality_encoders[mod](data[mod]) for mod in self.modality_names
        ]
        h = self.trunk(torch.cat(embeds, dim=1))
        return self.fc_mu(h), self.fc_logvar(h)


class SharedDecoder(nn.Module):
    """Mirror of ``SharedEncoder``: latent -> shared trunk -> per-modality
    output heads."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        hidden_dims: Dict[str, List[int]],
        embed_dim: int,
        trunk_hidden_dims: List[int],
        latent_dim: int,
    ):
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.trunk = nn.Sequential(*_mlp_layers(latent_dim, trunk_hidden_dims))
        trunk_out = trunk_hidden_dims[-1] if trunk_hidden_dims else latent_dim
        self.modality_decoders = nn.ModuleDict({
            mod: nn.Sequential(
                nn.Linear(trunk_out, embed_dim),
                nn.ReLU(),
                *_mlp_layers(embed_dim, list(reversed(hidden_dims[mod]))),
                nn.Linear(
                    hidden_dims[mod][0] if hidden_dims[mod] else embed_dim, dim
                ),
            )
            for mod, dim in modality_dims.items()
        })

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(z)
        return {mod: self.modality_decoders[mod](h) for mod in self.modality_names}
