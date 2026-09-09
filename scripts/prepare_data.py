#!/usr/bin/env python
"""Build a small, self-contained, class-balanced real-TCGA subset for the
multimodal VAE prototype, from the full pan-cancer download-tcga output.

Single unified cohort for BOTH tasks (cancer-type clustering and tumor
purity regression) — five large TCGA projects chosen for strong tumor
purity coverage: BRCA, HNSC, LGG, THCA, LUAD. Restricting to patients with
complete 4-modality coverage AND a tumor_purity annotation, the smallest
project (LUAD) has 403 eligible patients; every project is downsampled to
that same count so cancer type is balanced (403 x 5 = 2015 patients).

This is a one-time offline step: its OUTPUT (data/tcga/*.tsv) is what
ships in the repository. The full source data it reads from is NOT part
of the repository.

Usage:
    python scripts/prepare_data.py --source-dir /path/to/download-tcga/data --out-dir data/tcga
"""

import argparse
import os

import numpy as np
import pandas as pd

PROJECTS = ["TCGA-BRCA", "TCGA-HNSC", "TCGA-LGG", "TCGA-THCA", "TCGA-LUAD"]
TOP_N = {"mrna": 2000, "mirna": 200, "methylation": 1000, "cnv_gene": 500}
LOG1P_MODALITIES = {"mrna", "mirna"}
CHUNKSIZE = 500
SEED = 42


def load_annotation(source_dir: str) -> pd.DataFrame:
    ann = pd.read_csv(os.path.join(source_dir, "annotation.tsv"), sep="\t", dtype=str)
    ann["sample_type_code"] = pd.to_numeric(ann["sample_type_code"], errors="coerce")
    ann["tumor_purity"] = pd.to_numeric(ann["tumor_purity"], errors="coerce")
    ann = ann[
        ann["project"].isin(PROJECTS)
        & (ann["sample_type_code"] < 10)  # tumor-derived only
        & ann["tumor_purity"].notna()
    ]
    ann = ann.drop_duplicates(subset="patient_id", keep="first")
    return ann


def load_modality(source_dir: str, name: str, patients: set) -> pd.DataFrame:
    path = os.path.join(source_dir, f"{name}.tsv")
    matched_chunks = []
    for chunk in pd.read_csv(path, sep="\t", chunksize=CHUNKSIZE):
        chunk = chunk.copy()
        chunk["patient_id"] = chunk["barcode"].str[:12]
        matched = chunk[chunk["patient_id"].isin(patients)]
        if not matched.empty:
            matched_chunks.append(matched)
    if not matched_chunks:
        raise RuntimeError(f"No matching rows found in {path} for the selected patients")
    df = pd.concat(matched_chunks, ignore_index=True)
    df = df.drop_duplicates(subset="patient_id", keep="first")
    return df.set_index("patient_id").drop(columns=["barcode"])


def top_variance(df: pd.DataFrame, n: int) -> pd.DataFrame:
    df = df.apply(lambda col: col.fillna(col.mean()), axis=0)
    variances = df.var(axis=0, skipna=True)
    keep = variances.sort_values(ascending=False).index[:n]
    return df[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", default="../data")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "data", "tcga"))
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Selecting projects: {PROJECTS}")
    ann = load_annotation(args.source_dir)
    candidates = set(ann["patient_id"])
    print(f"Tumor-derived, purity-annotated candidates: {len(candidates)}")

    modality_frames = {}
    common_patients = None
    for mod in ["mrna", "mirna", "methylation", "cnv_gene"]:
        df = load_modality(args.source_dir, mod, candidates)
        modality_frames[mod] = df
        idx = set(df.index)
        common_patients = idx if common_patients is None else (common_patients & idx)
        print(f"  {mod}: {df.shape[0]} patients matched, {df.shape[1]} raw features")

    ann_common = ann.set_index("patient_id").loc[sorted(common_patients)]
    counts = ann_common["project"].value_counts()
    print(f"\nComplete-case, purity-annotated patients before balancing: {len(ann_common)}")
    print(counts.to_string())

    # Downsample every project to the smallest project's count, for a
    # class-balanced cohort (important for K-means clustering evaluation).
    n_per_project = int(counts.min())
    print(f"\nDownsampling every project to n={n_per_project} (smallest: {counts.idxmin()})")

    rng = np.random.default_rng(SEED)
    balanced_patients = []
    for p in PROJECTS:
        pids = ann_common.index[ann_common["project"] == p].tolist()
        chosen = rng.choice(pids, size=n_per_project, replace=False)
        balanced_patients.extend(chosen.tolist())
    balanced_patients = sorted(balanced_patients)

    ann_balanced = ann_common.loc[balanced_patients]
    print(f"Balanced cohort: {len(balanced_patients)} patients ({n_per_project} x {len(PROJECTS)})")
    print(ann_balanced["project"].value_counts().to_string())
    print(f"Purity range: [{ann_balanced['tumor_purity'].min():.3f}, {ann_balanced['tumor_purity'].max():.3f}], "
          f"mean={ann_balanced['tumor_purity'].mean():.3f}")

    for mod, n in TOP_N.items():
        df = modality_frames[mod].loc[balanced_patients]
        df = top_variance(df, n)
        if mod in LOG1P_MODALITIES:
            df = np.log1p(df.clip(lower=0))
        out = df.reset_index().rename(columns={"index": "patient_id"})
        out_path = os.path.join(out_dir, f"{mod}.tsv")
        out.to_csv(out_path, sep="\t", index=False)
        print(f"Wrote {out_path}  ({out.shape[0]} x {out.shape[1] - 1})")

    targets = ann_balanced.reset_index()[["patient_id", "project", "tumor_purity"]]
    targets_path = os.path.join(out_dir, "targets.tsv")
    targets.to_csv(targets_path, sep="\t", index=False)
    print(f"Wrote {targets_path}")


if __name__ == "__main__":
    main()
