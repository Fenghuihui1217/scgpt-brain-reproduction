"""Step 3 - logistic regression tuned separately for each representation (paper protocol).

Grid: C in {1e-3, ..., 1e3} x {native scale, feature-wise standardisation}; sparse
expression is scaled without centring. Selection by validation Macro F1 on a
donor-grouped inner split (common.inner_partitions), fitting and validation sets
capped at 50,000 cells, then refit on all outer-training cells.

Writes PROJECT/fold{k}_seed2/paper_tuned_comparison.npz. CPU runtime.
"""
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import N_FOLDS, cap, donor_ids, fold_dir, inner_partitions, load_embeddings, log_norm

warnings.filterwarnings("ignore")
GRID = [(C, scale) for scale in (False, True) for C in (1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)]


def model(C, scale, is_sparse):
    steps = [StandardScaler(with_mean=not is_sparse)] if scale else []
    return make_pipeline(*steps, LogisticRegression(C=C, max_iter=5000))


def select_and_fit(X_tr, y_tr, g_tr, X_te, seed=2):
    is_sparse = hasattr(X_tr, "tocsr")
    fit, val = inner_partitions(y_tr, g_tr, seed)
    fit, val = cap(fit, y_tr), cap(val, y_tr)

    def score(C, scale):
        m = model(C, scale, is_sparse).fit(X_tr[fit], y_tr[fit])
        return f1_score(y_tr[val], m.predict(X_tr[val]), average="macro")

    scores = Parallel(n_jobs=-1)(delayed(score)(C, sc) for C, sc in GRID)
    C, scale = GRID[int(np.argmax(scores))]                    # ties: first candidate
    final = model(C, scale, is_sparse).fit(X_tr, y_tr)
    return final.predict(X_te), C, scale


def main():
    donors = donor_ids()
    for k in range(1, N_FOLDS + 1):
        fdir = fold_dir(k)
        out = fdir / "paper_tuned_comparison.npz"
        if out.is_file():
            print(f"fold {k}: exists, skipped")
            continue
        with np.load(fdir / "split_and_predictions.npz") as f:
            tr, te, y_tr, y_te = f["train_idx"], f["test_idx"], f["y_train"], f["y_test"]
        g = donors[tr]

        emb = load_embeddings(fdir, len(tr) + len(te))
        s_pred, s_C, s_sc = select_and_fit(emb[:len(tr)], y_tr, g, emb[len(tr):])
        X = log_norm(load_npz(fdir / "raw_counts.npz").tocsr())
        e_pred, e_C, e_sc = select_and_fit(X[tr], y_tr, g, X[te])

        np.savez_compressed(out, test_idx=te, y_test=y_te, expr_pred=e_pred, scgpt_pred=s_pred,
                            expr_C=e_C, expr_scale=e_sc, scgpt_C=s_C, scgpt_scale=s_sc, inner_seed=2)
        print(f"fold {k} | expression C={e_C} scaled={e_sc} F1={f1_score(y_te, e_pred, average='macro'):.4f}"
              f" | scGPT C={s_C} scaled={s_sc} F1={f1_score(y_te, s_pred, average='macro'):.4f}")


if __name__ == "__main__":
    main()
