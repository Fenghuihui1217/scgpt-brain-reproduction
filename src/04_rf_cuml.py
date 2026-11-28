"""Step 4 - random forest tuned separately for each representation, on GPU with cuML.

Paper grid: 300 trees, bootstrap, Gini, max_features in {sqrt, 0.25} x
min_samples_leaf in {1, 5}. The paper used scikit-learn; scikit-learn on Colab's two
CPU cores needed an estimated 30-45 h, so this arm uses cuML (max_depth 40, 256 bins)
as an approximation. Same inner-split protocol as step 3; each candidate score and
each arm's predictions are checkpointed so the run can resume.

Writes PROJECT/fold{k}_seed2/rfgpu_comparison.npz. GPU runtime with RAPIDS cuML.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from cuml.ensemble import RandomForestClassifier as cuRF
from scipy.sparse import load_npz
from sklearn.metrics import f1_score

from common import N_FOLDS, PROJECT, cap, fold_dir, inner_partitions, load_embeddings, log_norm

warnings.filterwarnings("ignore")
GRID = [(mf, leaf) for mf in ("sqrt", 0.25) for leaf in (1, 5)]


def rf(mf, leaf):
    return cuRF(n_estimators=300, max_features=mf, min_samples_leaf=leaf, bootstrap=True,
                split_criterion="gini", max_depth=40, n_bins=256, random_state=0, n_streams=1)


def donors_from_pooled():
    """Donor IDs recovered from the pooled out-of-fold file (no h5ad needed on the GPU
    runtime). One cell never appears as a test cell; it is left out of the inner split
    but kept for the final refit."""
    path = PROJECT / "pooled_predictions.csv"      # written by step 5; run step 5 once before step 4
    if not path.is_file():
        from common import donor_ids
        return donor_ids()
    p = pd.read_csv(path, usecols=["idx", "donor"])
    donors = np.full(75_583, "", dtype=object)
    donors[p["idx"].to_numpy()] = p["donor"].to_numpy()
    return donors.astype(str)


def select_and_fit(X_tr, y_tr, g_tr, X_te, ckpt):
    known = np.flatnonzero(g_tr != "")
    fit, val = inner_partitions(y_tr[known], g_tr[known], 2)
    fit, val = cap(known[fit], y_tr), cap(known[val], y_tr)
    scores = json.loads(ckpt.read_text()) if ckpt.is_file() else {}
    for mf, leaf in GRID:
        key = f"{mf}|{leaf}"
        if key in scores:
            continue
        t = time.time()
        m = rf(mf, leaf).fit(X_tr[fit], y_tr[fit])
        scores[key] = float(f1_score(y_tr[val], np.asarray(m.predict(X_tr[val])), average="macro"))
        ckpt.write_text(json.dumps(scores))
        print(f"    {key}: validation F1 {scores[key]:.4f} ({(time.time() - t) / 60:.1f} min)")
    best = max(GRID, key=lambda g: (scores[f"{g[0]}|{g[1]}"], -GRID.index(g)))
    final = rf(*best).fit(X_tr, y_tr)
    return np.asarray(final.predict(X_te)), best


def main():
    donors = donors_from_pooled()
    for k in range(1, N_FOLDS + 1):
        fdir = fold_dir(k)
        out = fdir / "rfgpu_comparison.npz"
        if out.is_file():
            print(f"fold {k}: exists, skipped")
            continue
        with np.load(fdir / "split_and_predictions.npz") as f:
            tr, te = f["train_idx"], f["test_idx"]
            y_tr_s, y_te = f["y_train"].astype(str), f["y_test"].astype(str)
        classes = np.unique(y_tr_s)
        enc = {c: i for i, c in enumerate(classes)}
        y_tr = np.array([enc[c] for c in y_tr_s], dtype=np.int32)      # cuML wants integer labels
        g = donors[tr]
        print(f"fold {k}: train {len(tr):,}, test {len(te):,}")
        parts = {}
        for arm in ["scgpt", "expr"]:
            part = fdir / f"rfgpu_{arm}.npz"
            if part.is_file():
                with np.load(part, allow_pickle=True) as z:
                    parts[arm] = z["pred"]
                continue
            if arm == "scgpt":
                X = load_embeddings(fdir, len(tr) + len(te)).astype(np.float32)
                X_tr, X_te = X[:len(tr)], X[len(tr):]
            else:
                X = log_norm(load_npz(fdir / "raw_counts.npz").tocsr()).astype(np.float32)
                X_tr, X_te = X[tr].toarray(), X[te].toarray()
            pred, best = select_and_fit(X_tr, y_tr, g, X_te, fdir / f"rfgpu_{arm}_scores.json")
            pred = classes[pred.astype(int)]
            np.savez_compressed(part, pred=pred.astype(str), best=np.array(best, dtype=object))
            parts[arm] = pred
            print(f"  {arm}: selected {best}")
        np.savez_compressed(out, test_idx=te, y_test=y_te, expr_pred=parts["expr"].astype(str),
                            scgpt_pred=parts["scgpt"].astype(str))
        print(f"fold {k} | expression {f1_score(y_te, parts['expr'], average='macro'):.4f}"
              f" | scGPT {f1_score(y_te, parts['scgpt'], average='macro'):.4f}")


if __name__ == "__main__":
    main()
