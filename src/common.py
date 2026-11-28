"""Shared paths, constants and helpers for the scGPT brain-atlas reproduction.

All scripts read and write under PROJECT (default: the Google Drive folder used
in Colab). Override with the environment variable SCGPT_BRAIN_DIR.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import diags
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

PROJECT = Path(os.environ.get("SCGPT_BRAIN_DIR", "/content/drive/MyDrive/scgpt_brain"))
H5AD = Path(os.environ.get("BRAIN_H5AD", "/content/brain_atlas.h5ad"))
H5AD_URL = "https://datasets.cellxgene.cziscience.com/0ab54d91-066c-4223-a9ea-6a3b0d1adef4.h5ad"
MODEL_DIR = PROJECT / "scGPT-human"            # args.json, vocab.json, best_model.pt
HF_MODEL = "https://huggingface.co/wanglab/scGPT-human/resolve/main"

N_FOLDS = 5
N_HVG = 1200
N_CELLS = 75_583
FIRST_SEED = 0          # outer-split seed search starts here; seed 2 was the first valid one
VASCULAR = ["endothelial cell", "pericyte", "perivascular cell"]
IMMUNE = ["microglial cell", "central nervous system macrophage"]

# Historical file names of the first-pass (untuned, C = 1) comparison per fold.
UNTUNED_FILE = {1: "first_fold_comparison.npz", 2: "second_fold_comparison.npz",
                3: "fold3_comparison.npz", 4: "fold4_comparison.npz", 5: "fold5_comparison.npz"}


def fold_dir(k: int) -> Path:
    return PROJECT / f"fold{k}_seed2"


def download_h5ad():
    from urllib.request import urlretrieve
    if not H5AD.exists():
        tmp = H5AD.with_suffix(".part")
        urlretrieve(H5AD_URL, tmp)
        tmp.replace(H5AD)
    return H5AD


def log_norm(counts):
    """CP10k + log1p on a sparse count matrix (library size over the matched genes)."""
    lib = np.asarray(counts.sum(1)).ravel()
    X = (diags(1e4 / np.maximum(lib, 1)) @ counts).tocsr()
    X.data = np.log1p(X.data)
    return X


def load_embeddings(fdir: Path, n: int) -> np.ndarray:
    """Concatenate cached scGPT embedding chunks (train rows first, then test rows)."""
    files = [p for p in (fdir / "scgpt_t4_batches").glob("cells_*.npy") if ".tmp" not in p.name]
    files.sort(key=lambda p: int(p.stem.split("_")[1]))
    X = np.concatenate([np.load(p) for p in files])
    assert len(X) == n, f"{fdir.name}: {len(X)} embedding rows, expected {n}"
    return X


def inner_partitions(y, groups, seed=2):
    """Paper protocol: five donor-grouped inner folds; one class-complete fold for
    validation, another for calibration (unused here), the rest for fitting."""
    classes = set(y)
    for s in range(seed, seed + 100):
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=s)
                     .split(np.zeros(len(y)), y, groups))
        full = [te for _, te in folds if set(y[te]) == classes]
        if len(full) >= 2:
            val, cal = full[0], full[1]
            fit = np.setdiff1d(np.arange(len(y)), np.concatenate([val, cal]))
            if set(y[fit]) == classes:
                return fit, val
    raise RuntimeError("no class-complete inner partition found")


def cap(idx, y, n=50_000):
    """Class-stratified subsample to at most n cells."""
    if len(idx) <= n:
        return idx
    keep, _ = train_test_split(idx, train_size=n, stratify=y[idx], random_state=0)
    return np.sort(keep)


def donor_ids():
    """Donor ID per cell (row of the h5ad)."""
    import anndata as ad
    a = ad.read_h5ad(download_h5ad(), backed="r")
    donors = a.obs["donor_id"].to_numpy(str)
    a.file.close()
    return donors


# ---------- pooled Macro F1 and paired donor-cluster bootstrap ----------

def donor_confusions(df: pd.DataFrame, col: str, classes) -> np.ndarray:
    """One confusion matrix per donor: array (n_donors, K, K)."""
    K = len(classes)
    pos = {c: i for i, c in enumerate(classes)}
    y = df["y"].map(pos).to_numpy()
    p = df[col].map(pos).to_numpy()
    donors = df["donor"].to_numpy()
    return np.stack([np.bincount(y[m] * K + p[m], minlength=K * K).reshape(K, K)
                     for m in (donors == d for d in pd.unique(donors))])


def macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = (cm.sum(0) + cm.sum(1)) > 0
    return float(np.mean((2 * tp / np.maximum(2 * tp + fp + fn, 1))[present]))


def bootstrap_weights(n_donors: int, n_boot=5000, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_donors, n_donors), minlength=n_donors)
                     for _ in range(n_boot)])


def paired_delta(cm_a, cm_b, W):
    """Observed and 95% CI of Macro F1(a) - Macro F1(b), resampling donors."""
    obs = macro_f1(cm_a.sum(0)) - macro_f1(cm_b.sum(0))
    boot = [macro_f1(np.tensordot(w, cm_a, 1)) - macro_f1(np.tensordot(w, cm_b, 1)) for w in W]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs, lo, hi
