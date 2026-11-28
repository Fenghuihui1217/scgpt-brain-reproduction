"""Step 2 - frozen scGPT embeddings and the first-pass scGPT baseline (LR, C = 1).

Embeds every cell of each fold (training rows first, then test rows) in chunks of
4,096, caching each chunk in PROJECT/fold{k}_seed2/scgpt_t4_batches/ so the run can
resume after a disconnect. Then fits the untuned LR on the embeddings and writes the
first-pass comparison file (historical names in common.UNTUNED_FILE).

Run on a GPU runtime after:
  pip install "git+https://github.com/bowang-lab/scGPT.git@cebd6fae655b9c585a4807daa3ac31bb764f06b4" \
              "scanpy==1.11.5" "pandas==2.2.3"
(restart the session after installing)
"""
from shutil import copytree

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from scgpt.tasks import embed_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import MODEL_DIR, N_FOLDS, UNTUNED_FILE, fold_dir

LOCAL_MODEL = "/content/scGPT-human"
CHUNK = 4096


def main():
    assert torch.cuda.is_available(), "a GPU runtime is required"
    copytree(MODEL_DIR, LOCAL_MODEL, dirs_exist_ok=True)       # avoid reading weights from Drive per chunk
    for k in range(1, N_FOLDS + 1):
        fdir = fold_dir(k)
        out = fdir / UNTUNED_FILE[k]
        if out.is_file():
            print(f"fold {k}: exists, skipped")
            continue
        counts = load_npz(fdir / "raw_counts.npz").tocsr()
        genes = pd.read_csv(fdir / "genes.csv", index_col=0)
        with np.load(fdir / "split_and_predictions.npz") as s:
            tr, te, y_tr, y_te, expr_pred = (s[x] for x in
                                             ["train_idx", "test_idx", "y_train", "y_test", "expression_pred"])
        cache = fdir / "scgpt_t4_batches"
        cache.mkdir(exist_ok=True)
        rows = np.concatenate([tr, te])
        parts = []
        for start in range(0, len(rows), CHUNK):
            end = min(start + CHUNK, len(rows))
            path = cache / f"cells_{start:05d}_{end:05d}.npy"
            if path.is_file():
                emb = np.load(path)
            else:
                np.random.seed(2 + start)
                torch.manual_seed(2 + start)
                res = embed_data(ad.AnnData(X=counts[rows[start:end]], var=genes.copy()), LOCAL_MODEL,
                                 gene_col="scgpt_symbol", device="cuda", use_fast_transformer=False,
                                 batch_size=16, return_new_adata=True)
                emb = np.asarray(res.X, dtype=np.float32)
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, emb)
                tmp.replace(path)
            assert emb.shape == (end - start, 512) and np.isfinite(emb).all()
            parts.append(emb)
        emb = np.concatenate(parts)

        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000).fit(emb[:len(tr)], y_tr)
        scgpt_pred = clf.predict(emb[len(tr):])
        np.savez_compressed(out, test_idx=te, y_test=y_te, expression_pred=expr_pred,
                            scgpt_pred=np.asarray(scgpt_pred, dtype=str))
        print(f"fold {k}: untuned Macro F1 expression {f1_score(y_te, expr_pred, average='macro'):.4f}"
              f" | scGPT {f1_score(y_te, scgpt_pred, average='macro'):.4f}")


if __name__ == "__main__":
    main()
