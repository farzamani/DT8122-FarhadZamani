#!/usr/bin/env python
"""End-to-end multimodal VAE prototype on the bundled real TCGA cohort
(BRCA, HNSC, LGG, THCA, LUAD — 403 patients each, class-balanced).

Data is split into train (70%) / validation (15%) / test (15%),
stratified by cancer type. Normalisation statistics are fit on the
training split only (never on val/test, to avoid leakage). Each model
(4 multimodal fusion strategies + 4 unimodal baselines) is trained on
the training split with validation-based checkpointing (the epoch with
the lowest validation ELBO is kept, not the lowest training ELBO). ALL
reported metrics — clustering, purity regression, and the
modality-subset ablation (re-scoring both tasks from every fusion
strategy given only a subset of the 4 modalities) — are computed on
the held-out TEST split only; the model never sees test data during
training or checkpoint selection.

Usage
-----
    python scripts/run_prototype.py             # default config
    python scripts/run_prototype.py --epochs 50   # custom epochs

Outputs are written to ``results/{svg,pdf}/`` by default.
"""

import argparse
import os
import sys
import json
import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.data.tcga import load_tcga_data
from src.train import normalize_data, apply_normalization, train_multimodal_vae, train_unimodal_vae
from src.models.multimodal_vae import MultimodalVAE, UnimodalVAE
from src.evaluate import (
    evaluate_clustering,
    evaluate_purity_regression,
    get_multimodal_latent,
    get_unimodal_latent,
    downstream_subset_ablation,
    plot_latent_pca,
    plot_ari_comparison,
    plot_purity_comparison,
    plot_purity_scatter,
    plot_loss_curves,
    plot_downstream_ablation,
)

FUSION_STRATEGIES = ["poe", "moe", "concat", "shared"]


def split_dict(data, idx):
    return {mod: arr[idx] for mod, arr in data.items()}


def main():
    parser = argparse.ArgumentParser(description="Multimodal VAE prototype on real TCGA data")
    # These default to None (not a hardcoded number) so that, unless
    # explicitly passed on the command line, Config's own field defaults
    # in src/config.py are what actually take effect — a fixed default
    # here would silently shadow any edit made to Config instead.
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    config_overrides = {}
    if args.epochs is not None:
        config_overrides["n_epochs"] = args.epochs
    if args.seed is not None:
        config_overrides["seed"] = args.seed
    config = Config(**config_overrides)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    output_dir = args.output or os.path.join(os.path.dirname(__file__), "..", "results")
    output_dir = os.path.abspath(output_dir)
    svg_dir = os.path.join(output_dir, "svg")
    pdf_dir = os.path.join(output_dir, "pdf")
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    data_dir = args.data_dir or os.path.join(os.path.dirname(__file__), "..", "data", "tcga")

    print("=" * 70)
    print("Multimodal VAE Prototype — Real TCGA Data (BRCA, HNSC, LGG, THCA, LUAD)")
    print("=" * 70)

    # --- 1. Load + split data ---
    print("\n[1/5] Loading bundled real TCGA cohort and splitting train/val/test...")
    data, labels, purity, class_names = load_tcga_data(data_dir)
    config.n_clusters = len(class_names)
    config.modality_dims = {mod: data[mod].shape[1] for mod in data}
    print(f"  Classes: {class_names}")
    for mod in config.modality_names:
        print(f"  {mod:12s}: {data[mod].shape}")

    idx = np.arange(len(labels))
    idx_train, idx_temp = train_test_split(
        idx, test_size=args.val_size + args.test_size, random_state=config.seed, stratify=labels
    )
    rel_test = args.test_size / (args.val_size + args.test_size)
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=rel_test, random_state=config.seed, stratify=labels[idx_temp]
    )
    print(f"  Split: {len(idx_train)} train / {len(idx_val)} val / {len(idx_test)} test")

    # Normalise using TRAIN statistics only — val/test never influence
    # the normalisation, matching how the model is fit.
    train_data = split_dict(data, idx_train)
    val_data = split_dict(data, idx_val)
    test_data = split_dict(data, idx_test)
    train_data, norm_stats = normalize_data(train_data)
    val_data = apply_normalization(val_data, norm_stats)
    test_data = apply_normalization(test_data, norm_stats)

    labels_test, purity_test = labels[idx_test], purity[idx_test]
    purity_train = purity[idx_train]

    print(f"\nConfig: {config.vae_latent_dim}-dim latent, {config.n_epochs} epochs, "
          f"beta={config.beta}, kl_warmup={config.kl_warmup_epochs}\n")

    # --- 2. Train multimodal VAEs, evaluate on TEST only ---
    multimodal_models = {}
    multimodal_histories = {}
    clustering_results = {}
    purity_results = {}
    purity_probes = {}
    best_fusion, best_r2, best_pred_test = None, -np.inf, None

    print("[2/5] Training multimodal VAEs (checkpointed on validation loss)...")
    for fusion in FUSION_STRATEGIES:
        print(f"\n  --- Fusion: {fusion.upper()} ---")
        model = MultimodalVAE(
            modality_dims=config.modality_dims,
            hidden_dims=config.hidden_dims,
            trunk_hidden_dims=config.trunk_hidden_dims,
            latent_dim=config.vae_latent_dim,
            fusion=fusion,
            beta=config.beta,
        )
        history = train_multimodal_vae(
            model, train_data, val_data=val_data, n_epochs=config.n_epochs,
            batch_size=config.batch_size, lr=config.learning_rate,
            modality_names=config.modality_names,
            kl_warmup=config.kl_warmup_epochs, beta=config.beta,
            verbose=True,
        )
        multimodal_models[fusion] = model
        multimodal_histories[fusion] = history

        # Everything below uses the TEST split only.
        latent_test = get_multimodal_latent(model, test_data, config.modality_names)
        latent_train = get_multimodal_latent(model, train_data, config.modality_names)

        metrics = evaluate_clustering(latent_test, labels_test, config.n_clusters)
        clustering_results[fusion] = metrics
        print(f"  [test] Clustering: ARI={metrics['ari']:.4f}  NMI={metrics['nmi']:.4f}  "
              f"Silhouette={metrics['silhouette']:.4f}")

        # Purity probe: fit on train latent/purity, report + keep the probe
        # (reused unchanged by the modality-subset ablation below).
        pmetrics, probe = evaluate_purity_regression(latent_train, purity_train, latent_test, purity_test)
        purity_results[fusion] = pmetrics
        print(f"  [test] Purity:     R2={pmetrics['r2']:.4f}  MAE={pmetrics['mae']:.4f}")
        purity_probes[fusion] = probe
        if pmetrics["r2"] > best_r2:
            best_r2 = pmetrics["r2"]
            best_fusion = fusion
            best_pred_test = probe.predict(latent_test)

    # Modality-subset ablation across all 4 fusion strategies: re-score
    # cancer-type clustering (ARI) and purity regression (R²) on the test
    # split when only a subset of the 4 modalities is given as input.
    print("\n  Running modality-subset ablation (cancer type + purity, all fusion strategies)...")
    ablation_results = downstream_subset_ablation(
        multimodal_models, test_data, config.modality_names,
        labels_test, config.n_clusters, purity_probes, purity_test,
    )

    # --- 3. Unimodal baselines, evaluate on TEST only ---
    print("\n[3/5] Training unimodal VAE baselines (checkpointed on validation loss)...")
    unimodal_histories = {}
    for mod in config.modality_names:
        print(f"\n  --- Unimodal: {mod} ---")
        model = UnimodalVAE(
            input_dim=config.modality_dims[mod],
            hidden_dims=config.hidden_dims[mod],
            latent_dim=config.vae_latent_dim,
            beta=config.beta,
        )
        history = train_unimodal_vae(
            model, train_data[mod], val_data=val_data[mod], n_epochs=config.n_epochs,
            batch_size=config.batch_size, lr=config.learning_rate,
            kl_warmup=config.kl_warmup_epochs, beta=config.beta,
            verbose=True,
        )
        unimodal_histories[f"unimodal_{mod}"] = history

        latent_test = get_unimodal_latent(model, test_data[mod])
        latent_train = get_unimodal_latent(model, train_data[mod])

        metrics = evaluate_clustering(latent_test, labels_test, config.n_clusters)
        clustering_results[f"unimodal_{mod}"] = metrics
        print(f"  [test] Clustering: ARI={metrics['ari']:.4f}  NMI={metrics['nmi']:.4f}  "
              f"Silhouette={metrics['silhouette']:.4f}")

        pmetrics, _ = evaluate_purity_regression(latent_train, purity_train, latent_test, purity_test)
        purity_results[f"unimodal_{mod}"] = pmetrics
        print(f"  [test] Purity:     R2={pmetrics['r2']:.4f}  MAE={pmetrics['mae']:.4f}")

    # --- 4. Figures ---
    print("\n[4/5] Generating figures (results/svg/, results/pdf/)...")

    for fusion in FUSION_STRATEGIES:
        latent_test = get_multimodal_latent(multimodal_models[fusion], test_data, config.modality_names)
        plot_latent_pca(
            latent_test, labels_test,
            title=f"{fusion.upper()} latent (PCA)",
            save_path=os.path.join(svg_dir, f"latent_{fusion}.svg"),
            n_clusters=config.n_clusters,
            class_names=class_names,
        )

    plot_ari_comparison(clustering_results, os.path.join(svg_dir, "ari_comparison.svg"), metric="ari")
    plot_ari_comparison(clustering_results, os.path.join(svg_dir, "nmi_comparison.svg"), metric="nmi")
    plot_purity_comparison(purity_results, os.path.join(svg_dir, "purity_r2_comparison.svg"), metric="r2")
    plot_purity_comparison(purity_results, os.path.join(svg_dir, "purity_mae_comparison.svg"), metric="mae")
    plot_purity_scatter(
        purity_test, best_pred_test,
        title=f"Purity prediction (test split) — best model: {best_fusion.upper()} (R²={best_r2:.3f})",
        save_path=os.path.join(svg_dir, "purity_scatter_best.svg"),
    )

    all_histories = {**multimodal_histories, **unimodal_histories}
    plot_loss_curves(all_histories, os.path.join(svg_dir, "loss_curves.svg"))
    plot_downstream_ablation(ablation_results, os.path.join(svg_dir, "modality_ablation.svg"))

    print(f"  Figures saved to {svg_dir}/ (svg) and {pdf_dir}/ (pdf)")

    # --- 5. Results summary ---
    results_summary = {
        "config": {
            "classes": class_names,
            "n_clusters": config.n_clusters,
            "latent_dim": config.vae_latent_dim,
            "n_epochs": config.n_epochs,
            "kl_warmup_epochs": config.kl_warmup_epochs,
            "modality_dims": config.modality_dims,
            "n_samples": int(len(labels)),
            "n_train": int(len(idx_train)),
            "n_val": int(len(idx_val)),
            "n_test": int(len(idx_test)),
        },
        "clustering_test": clustering_results,
        "purity_regression_test": purity_results,
        "modality_ablation_test": ablation_results,
        "best_purity_model": best_fusion,
    }
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_summary, f, indent=2)

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (TEST SPLIT ONLY) — Clustering (ARI/NMI)")
    print("=" * 70)
    print(f"\n{'Model':<25} {'ARI':>8} {'NMI':>8} {'Silhouette':>12}")
    print("-" * 55)
    for name, m in sorted(clustering_results.items(), key=lambda kv: -kv[1]["ari"]):
        print(f"{name:<25} {m['ari']:>8.4f} {m['nmi']:>8.4f} {m['silhouette']:>12.4f}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (TEST SPLIT ONLY) — Tumor Purity Regression")
    print("=" * 70)
    print(f"\n{'Model':<25} {'R2':>8} {'MAE':>8}")
    print("-" * 45)
    for name, m in sorted(purity_results.items(), key=lambda kv: -kv[1]["r2"]):
        print(f"{name:<25} {m['r2']:>8.4f} {m['mae']:>8.4f}")

    print("\n" + "=" * 70)
    print("MODALITY-SUBSET ABLATION (TEST SPLIT) — best single-modality input per fusion strategy")
    print("=" * 70)
    for fusion, subsets in ablation_results.items():
        best_subset = max(subsets, key=lambda s: subsets[s]["ari"])
        m = subsets[best_subset]
        print(f"  {fusion:8s} best single input = {best_subset:14s} ARI={m['ari']:.4f}  R2={m['r2']:.4f}")

    best_multi_ari = max(FUSION_STRATEGIES, key=lambda f: clustering_results[f]["ari"])
    best_single_ari = max(
        [f"unimodal_{m}" for m in config.modality_names],
        key=lambda f: clustering_results[f]["ari"],
    )
    print(f"\nBest multimodal (ARI):  {best_multi_ari.upper()}  ({clustering_results[best_multi_ari]['ari']:.4f})")
    print(f"Best unimodal (ARI):    {best_single_ari}  ({clustering_results[best_single_ari]['ari']:.4f})")

    best_multi_r2 = max(FUSION_STRATEGIES, key=lambda f: purity_results[f]["r2"])
    best_single_r2 = max(
        [f"unimodal_{m}" for m in config.modality_names],
        key=lambda f: purity_results[f]["r2"],
    )
    print(f"Best multimodal (R2):   {best_multi_r2.upper()}  ({purity_results[best_multi_r2]['r2']:.4f})")
    print(f"Best unimodal (R2):     {best_single_r2}  ({purity_results[best_single_r2]['r2']:.4f})")
    print(f"\nAll outputs saved to: {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
