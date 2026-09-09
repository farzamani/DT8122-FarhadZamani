"""Loader for the bundled real-TCGA subset (``data/tcga/*.tsv``).

One unified, class-balanced cohort (five large TCGA projects with strong
tumor-purity coverage: BRCA, HNSC, LGG, THCA, LUAD; 403 patients each)
used for BOTH prototype tasks — cancer-type clustering and tumor-purity
regression — so there is only one dataset to reason about, not two. Built
offline by ``scripts/prepare_data.py`` and checked into the repository;
loading it here requires no network access.
"""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MODALITIES = ["mrna", "mirna", "methylation", "cnv_gene"]
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tcga")


def load_tcga_data(
    data_dir: str = DEFAULT_DATA_DIR,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, List[str]]:
    """Load the bundled real TCGA cohort.

    Returns
    -------
    data : Dict[str, np.ndarray]
        ``{modality_name: (n_samples, n_features)}`` float32 array. Row
        order is identical across modalities and matches ``labels``/``purity``.
    labels : np.ndarray
        Integer cancer-type label per sample.
    purity : np.ndarray
        Consensus tumor purity estimate (CPE) in [0, 1], float32.
    class_names : List[str]
        ``class_names[i]`` is the TCGA project id for label ``i``.
    """
    data_dir = os.path.abspath(data_dir)
    targets_df = pd.read_csv(os.path.join(data_dir, "targets.tsv"), sep="\t")
    patient_order = targets_df["patient_id"].tolist()

    class_names = sorted(targets_df["project"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    labels = targets_df["project"].map(class_to_idx).to_numpy(dtype=np.int64)
    purity = targets_df["tumor_purity"].to_numpy(dtype=np.float32)

    data: Dict[str, np.ndarray] = {}
    for mod in MODALITIES:
        df = pd.read_csv(os.path.join(data_dir, f"{mod}.tsv"), sep="\t")
        df = df.set_index("patient_id").loc[patient_order]
        data[mod] = df.to_numpy(dtype=np.float32)

    return data, labels, purity, class_names
