"""Training utilities for VAE models.

Provides a generic training loop that works for both ``MultimodalVAE``
and ``UnimodalVAE``, with periodic logging of the ELBO components.

Includes KL annealing (warming up the KL weight from 0 to β over the
first ``kl_warmup_epochs`` epochs) to prevent posterior collapse and
improve training stability, and validation-based checkpointing: when
``val_data`` is provided, the model state with the lowest *validation*
loss is restored at the end of training (rather than the lowest
*training* loss), so reported metrics reflect a model selected without
looking at the test split.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Tuple, List, Optional, Union
import numpy as np
import time

from .models.multimodal_vae import MultimodalVAE, UnimodalVAE


def normalize_data(data, modality_names=None):
    """Z-score normalise each modality (or array) to zero mean, unit variance.

    This is critical because modalities have very different scales
    (e.g., log-counts vs beta values vs log-ratios), which would
    otherwise cause the loss to be dominated by the highest-variance
    modality.

    Returns the normalised data and the per-modality (mean, std) for
    potential inverse transform.
    """
    if isinstance(data, dict):
        stats = {}
        normalised = {}
        for mod in data:
            mu = data[mod].mean(axis=0, keepdims=True)
            sigma = data[mod].std(axis=0, keepdims=True) + 1e-8
            normalised[mod] = ((data[mod] - mu) / sigma).astype(np.float32)
            stats[mod] = (mu, sigma)
        return normalised, stats
    else:
        mu = data.mean(axis=0, keepdims=True)
        sigma = data.std(axis=0, keepdims=True) + 1e-8
        return ((data - mu) / sigma).astype(np.float32), (mu, sigma)


def apply_normalization(data, stats):
    """Apply a (mu, sigma) transform already fit on another split (e.g. the
    training set) to ``data``, so validation/test splits never influence
    the normalisation statistics."""
    if isinstance(data, dict):
        return {
            mod: ((data[mod] - stats[mod][0]) / stats[mod][1]).astype(np.float32)
            for mod in data
        }
    mu, sigma = stats
    return ((data - mu) / sigma).astype(np.float32)


def _make_dataloader(
    data, batch_size: int, shuffle: bool = True
) -> DataLoader:
    """Create a DataLoader from either a dict (multimodal) or array (unimodal)."""
    if isinstance(data, dict):
        tensors = [torch.from_numpy(data[mod]) for mod in data]
        dataset = TensorDataset(*tensors)
    else:
        dataset = TensorDataset(torch.from_numpy(data))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def _eval_multimodal_loss(model, data: Dict[str, np.ndarray], modality_names: List[str], beta: float) -> float:
    """Full-batch ELBO loss on a held-out split (evaluation mode, no grad)."""
    model.eval()
    batch = {mod: torch.from_numpy(data[mod]).float() for mod in modality_names}
    recon, mu, logvar = model(batch)
    loss, _, _ = model.loss_function(batch, recon, mu, logvar)
    model.train()
    return loss.item()


@torch.no_grad()
def _eval_unimodal_loss(model, data: np.ndarray, beta: float) -> float:
    model.eval()
    x = torch.from_numpy(data).float()
    recon, mu, logvar = model(x)
    loss, _, _ = model.loss_function(x, recon, mu, logvar)
    model.train()
    return loss.item()


def train_multimodal_vae(
    model: MultimodalVAE,
    train_data: Dict[str, np.ndarray],
    val_data: Optional[Dict[str, np.ndarray]] = None,
    n_epochs: int = 150,
    batch_size: int = 64,
    lr: float = 5e-4,
    modality_names: List[str] = None,
    kl_warmup: int = 30,
    beta: float = 1.0,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train a multimodal VAE with KL annealing and validation-based
    checkpointing.

    If ``val_data`` is given, the model state with the lowest validation
    loss (evaluated once per epoch) is restored at the end of training.
    Otherwise falls back to the lowest *training* loss (only used when no
    validation split is available, e.g. quick smoke tests).

    Returns a dict with training history: ``{"total": [...], "recon": [...], "kl": [...], "val": [...]}``.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )
    model.train()

    if modality_names is None:
        modality_names = model.modality_names

    train_loader = _make_dataloader(train_data, batch_size, shuffle=True)
    history = {"total": [], "recon": [], "kl": [], "val": []}
    best_state = None
    best_loss = float("inf")

    for epoch in range(n_epochs):
        # KL annealing: linear ramp from 0 to beta
        current_beta = beta * min(1.0, (epoch + 1) / max(1, kl_warmup))

        epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0
        n_batches = 0

        for batch_tensors in train_loader:
            batch = {
                mod: batch_tensors[i].float()
                for i, mod in enumerate(modality_names)
            }

            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, recon_loss, kl = model.loss_function(batch, recon, mu, logvar)
            # Scale KL by annealed beta (override the model's beta)
            loss = recon_loss + current_beta * kl
            # Guard against NaN
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_total += loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl.item()
            n_batches += 1

        if n_batches == 0:
            print(f"  WARNING: All batches produced NaN at epoch {epoch+1}. Restoring best model.")
            break

        avg_total = epoch_total / n_batches
        history["total"].append(avg_total)
        history["recon"].append(epoch_recon / n_batches)
        history["kl"].append(epoch_kl / n_batches)
        scheduler.step(avg_total)

        # Checkpoint on validation loss when available, else training loss.
        checkpoint_metric = avg_total
        if val_data is not None:
            val_loss = _eval_multimodal_loss(model, val_data, modality_names, beta)
            history["val"].append(val_loss)
            checkpoint_metric = val_loss

        if checkpoint_metric < best_loss and not np.isnan(checkpoint_metric):
            best_loss = checkpoint_metric
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch + 1) % 25 == 0:
            val_str = f"  val={history['val'][-1]:.4f}" if val_data is not None else ""
            print(
                f"  Epoch {epoch+1:4d}/{n_epochs}  "
                f"loss={history['total'][-1]:.4f}  "
                f"recon={history['recon'][-1]:.4f}  "
                f"kl={history['kl'][-1]:.4f}{val_str}  "
                f"β={current_beta:.3f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    # Always restore the best checkpoint (by val loss if available, else
    # train loss) — the final in-memory weights are otherwise just
    # whatever the last epoch happened to produce.
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return history


def train_unimodal_vae(
    model: UnimodalVAE,
    train_data: np.ndarray,
    val_data: Optional[np.ndarray] = None,
    n_epochs: int = 150,
    batch_size: int = 64,
    lr: float = 5e-4,
    kl_warmup: int = 30,
    beta: float = 1.0,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train a single-modality VAE baseline with KL annealing and
    validation-based checkpointing (see ``train_multimodal_vae``)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )
    model.train()

    train_loader = _make_dataloader(train_data, batch_size, shuffle=True)
    history = {"total": [], "recon": [], "kl": [], "val": []}
    best_state = None
    best_loss = float("inf")

    for epoch in range(n_epochs):
        current_beta = beta * min(1.0, (epoch + 1) / max(1, kl_warmup))

        epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0
        n_batches = 0

        for batch_tensors in train_loader:
            x = batch_tensors[0].float()

            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss, recon_loss, kl = model.loss_function(x, recon, mu, logvar)
            loss = recon_loss + current_beta * kl
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_total += loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl.item()
            n_batches += 1

        if n_batches == 0:
            print(f"  WARNING: All batches produced NaN at epoch {epoch+1}. Restoring best model.")
            break

        avg_total = epoch_total / n_batches
        history["total"].append(avg_total)
        history["recon"].append(epoch_recon / n_batches)
        history["kl"].append(epoch_kl / n_batches)
        scheduler.step(avg_total)

        checkpoint_metric = avg_total
        if val_data is not None:
            val_loss = _eval_unimodal_loss(model, val_data, beta)
            history["val"].append(val_loss)
            checkpoint_metric = val_loss

        if checkpoint_metric < best_loss and not np.isnan(checkpoint_metric):
            best_loss = checkpoint_metric
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch + 1) % 25 == 0:
            val_str = f"  val={history['val'][-1]:.4f}" if val_data is not None else ""
            print(
                f"  Epoch {epoch+1:4d}/{n_epochs}  "
                f"loss={history['total'][-1]:.4f}  "
                f"recon={history['recon'][-1]:.4f}  "
                f"kl={history['kl'][-1]:.4f}{val_str}  "
                f"β={current_beta:.3f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return history
