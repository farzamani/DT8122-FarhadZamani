"""Base VAE components: encoder, decoder, reparameterization, ELBO loss.

This module provides the building blocks used by both the unimodal VAE
(single modality baseline) and the multimodal VAE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


def _mlp_layers(in_dim: int, hidden_dims: List[int]) -> List[nn.Module]:
    """Build a stack of (Linear, ReLU) blocks, one per entry in hidden_dims.

    E.g. hidden_dims=[256] is a single hidden layer; hidden_dims=[128, 64]
    is a two-layer network that narrows from 128 to 64 before the output
    head. Empty list falls back to zero hidden layers (linear model).
    """
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    return layers


class Encoder(nn.Module):
    """MLP encoder: x → (μ, log σ²) for a Gaussian approximate posterior.

    Architecture: input → hidden_dims[0] → hidden_dims[1] → ... → (μ, log σ²)
    """

    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int):
        super().__init__()
        layers = _mlp_layers(input_dim, hidden_dims)
        self.net = nn.Sequential(*layers)
        last_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.fc_mu = nn.Linear(last_dim, latent_dim)
        self.fc_logvar = nn.Linear(last_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """MLP decoder: z → x_reconstructed.

    Architecture: latent → hidden_dims[0] → hidden_dims[1] → ... → output
    """

    def __init__(self, latent_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()
        layers = _mlp_layers(latent_dim, hidden_dims)
        last_dim = hidden_dims[-1] if hidden_dims else latent_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Reparameterization trick: z = μ + σ ⊙ ε,  ε ~ N(0, I).

    This makes the sampling step differentiable, allowing gradients to
    flow back through the stochastic node (Kingma & Welling, 2014).
    """
    # Clamp logvar to prevent numerical instability
    logvar = torch.clamp(logvar, min=-10.0, max=10.0)
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Analytical KL(q(z|x) || N(0, I)) for diagonal Gaussian q.

    KL = -0.5 * Σ (1 + log σ² - μ² - σ²)

    Returns the **mean** KL over the batch (scalar tensor).
    """
    return -0.5 * torch.mean(
        torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    )


def reconstruction_loss(
    x_recon: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """Mean-squared-error reconstruction loss (mean over batch)."""
    return F.mse_loss(x_recon, x, reduction="mean")


def elbo_loss(
    recon_loss: torch.Tensor,
    kl: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the negative ELBO (to be minimised).

    ELBO = E_q[log p(x|z)] - β · KL(q(z|x) || p(z))

    Returns (total_loss, recon_loss, kl) as scalar tensors.
    """
    total = recon_loss + beta * kl
    return total, recon_loss, kl
