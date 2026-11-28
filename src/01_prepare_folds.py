"""Step 1 - donor-held-out folds, training-only HVGs, vocabulary matching and
the first-pass expression baseline (logistic regression, C = 1).

Writes per fold (PROJECT/fold{k}_seed2/):
  raw_counts.npz              raw counts, all cells x matched genes (HVG-rank order)
  genes.csv                   matched genes (Ensembl ID -> scGPT symbol)
  split_and_predictions.npz   train/test indices, labels, untuned expression predictions

Run on a CPU runtime:  python src/01_prepare_folds.py
"""
import json

import anndata as ad
import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix, save_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from common import FIRST_SEED, MODEL_DIR, N_FOLDS, N_HVG, download_h5ad, fold_dir, log_norm


def outer_folds(labels, donors):
    """First seed whose five donor-grouped folds contain every class on both sides."""
    all_labels = set(labels)
    for seed in range(FIRST_SEED, FIRST_SEED + 100):
        folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
                     .split(labels, labels, groups=donors))
        if all(set(labels[tr]) == all_labels and set(labels[te]) == all_labels for tr, te in folds):
            return seed, folds
    raise RuntimeError("no valid seed in 100 tries")


def match_symbol(symbol, vocab):
    if symbol in vocab:
        return symbol
    return symbol.upper() if symbol.upper() in vocab else None


def main():
    vocab = json.loads((MODEL_DIR / "vocab.json").read_text())
    adata = ad.read_h5ad(download_h5ad(), backed="r")
    try:
        labels = adata.obs["cell_type"].to_numpy(str)
        donors = adata.obs["donor_id"].to_numpy(str)
        seed, folds = outer_folds(labels, donors)
        print("outer-split seed:", seed)
        raw = adata.raw
        for k, (train, test) in enumerate(folds, start=1):
            out = fold_dir(k)
            if (out / "split_and_predictions.npz").is_file():
                print(f"fold {k}: exists, skipped")
                continue
            assert set(donors[train]).isdisjoint(donors[test])

            # HVGs on training cells only
            train_counts = raw.X[train, :]
            keep = np.asarray(train_counts.sum(axis=0)).ravel() >= 3
            hvg_data = ad.AnnData(X=train_counts[:, keep], var=raw.var.iloc[keep].copy())
            del train_counts
            sc.pp.highly_variable_genes(hvg_data, flavor="seurat_v3", n_top_genes=N_HVG)
            hvg = hvg_data.var.loc[hvg_data.var["highly_variable"]].sort_values("highly_variable_rank").copy()
            del hvg_data

            # scGPT vocabulary match; duplicates keep the highest-ranked HVG
            hvg["feature_name"] = adata.var["feature_name"].reindex(hvg.index)
            symbols = hvg["feature_name"].astype("string").fillna("").str.strip()
            hvg["scgpt_symbol"] = symbols.map(lambda s: match_symbol(s, vocab))
            genes = hvg.dropna(subset=["scgpt_symbol"]).drop_duplicates("scgpt_symbol")

            cols = raw.var_names.get_indexer(genes.index)
            assert (cols >= 0).all()
            order = np.argsort(cols)
            counts = csr_matrix(raw.X[:, cols[order]])[:, np.argsort(order)]

            # drop cells with no counts on the shared genes, symmetrically
            has = np.asarray(counts.sum(axis=1)).ravel() > 0
            tr, te = train[has[train]], test[has[test]]

            X = log_norm(counts.astype("float32"))
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000).fit(X[tr], labels[tr])
            pred = model.predict(X[te])

            out.mkdir(parents=True, exist_ok=True)
            save_npz(out / "raw_counts.npz", counts)
            genes[["scgpt_symbol"]].to_csv(out / "genes.csv")
            np.savez_compressed(out / "split_and_predictions.npz", train_idx=tr, test_idx=te,
                                y_train=labels[tr], y_test=labels[te],
                                expression_pred=np.asarray(pred, dtype=str))
            print(f"fold {k}: {len(genes)} genes, train {len(tr):,}, test {len(te):,}, "
                  f"untuned expression Macro F1 {f1_score(labels[te], pred, average='macro'):.4f}")
    finally:
        adata.file.close()


if __name__ == "__main__":
    main()
