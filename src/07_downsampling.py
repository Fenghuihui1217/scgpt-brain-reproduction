"""Step 7 - does sequencing depth alone cause vascular -> oligodendrocyte errors?

Takes vascular nuclei that (a) both tuned LR models classified correctly, (b) have
>= 2,500 UMIs and (c) do not come from ALS_7. Each UMI is kept independently with
probability target / depth (binomial thinning; equivalent on the matched genes to
thinning the whole transcriptome), for targets 2,000 ... 400. The thinned cells are
re-embedded with scGPT and re-classified with each fold's tuned LR.

Two stages, because fitting scikit-learn before scGPT's DataLoader forks worker
processes can deadlock:
  python src/07_downsampling.py embed      # GPU runtime with scGPT installed
  python src/07_downsampling.py classify   # any runtime

Writes PROJECT/downsampling/ and PROJECT/downsampling_results.csv.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz, vstack

from common import MODEL_DIR, N_FOLDS, PROJECT, VASCULAR, fold_dir, load_embeddings, log_norm

warnings.filterwarnings("ignore")
TARGETS = [None, 2000, 1500, 1000, 800, 600, 400]      # None = original depth (sanity check)
OUT = PROJECT / "downsampling"


def eligible(k, dep):
    fdir = fold_dir(k)
    with np.load(fdir / "split_and_predictions.npz") as f:
        te = f["test_idx"]
    with np.load(fdir / "paper_tuned_comparison.npz") as b:
        assert np.array_equal(b["test_idx"], te)
        y, ep, sp = (b[x].astype(str) for x in ["y_test", "expr_pred", "scgpt_pred"])
    keep = [i for i, c in enumerate(te)
            if y[i] in VASCULAR and ep[i] == y[i] and sp[i] == y[i] and c in dep.index
            and dep.loc[c, "depth"] >= 2500 and dep.loc[c, "donor"] != "ALS_7"]
    return te[keep], y[keep]


def embed():
    import anndata as ad
    import torch
    from shutil import copytree
    from scgpt.tasks import embed_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = "/content/scGPT-human"
    copytree(MODEL_DIR, local, dirs_exist_ok=True)
    dep = pd.read_csv(PROJECT / "vascular_depth.csv").set_index("idx")
    OUT.mkdir(exist_ok=True)
    for k in range(1, N_FOLDS + 1):
        if (OUT / f"fold{k}_emb.npz").is_file():
            continue
        cells, y = eligible(k, dep)
        depth = dep.loc[cells, "depth"].to_numpy()
        counts = load_npz(fold_dir(k) / "raw_counts.npz").tocsr()
        genes = pd.read_csv(fold_dir(k) / "genes.csv", index_col=0)
        base = counts[cells].copy()
        base.data = np.rint(base.data).astype(np.int64)
        mats, tags = [], []
        for T in TARGETS:
            thin = base.copy()
            if T is not None:
                rng = np.random.default_rng(1000 * k + T)
                thin.data = rng.binomial(thin.data, np.repeat(np.minimum(1.0, T / depth), np.diff(thin.indptr)))
                thin.eliminate_zeros()
            mats.append(thin)
            tags += ["original" if T is None else str(T)] * len(cells)
        allc = vstack(mats).tocsr()
        nz = np.asarray(allc.sum(1)).ravel() > 0
        emb = np.full((allc.shape[0], 512), np.nan, dtype=np.float32)
        torch.manual_seed(0)
        np.random.seed(0)
        r = embed_data(ad.AnnData(X=allc[nz].astype(np.float32), var=genes.copy()), local,
                       gene_col="scgpt_symbol", device=device, use_fast_transformer=False,
                       batch_size=16, return_new_adata=True)
        emb[nz] = np.asarray(r.X, dtype=np.float32)
        save_npz(OUT / f"fold{k}_thin.npz", allc)
        np.savez_compressed(OUT / f"fold{k}_emb.npz", cells=np.tile(cells, len(TARGETS)),
                            y=np.tile(y, len(TARGETS)), depth=np.tile(depth, len(TARGETS)),
                            target=np.array(tags), emb=emb, nz=nz)
        print(f"fold {k}: {len(cells)} cells x {len(TARGETS)} depths embedded")


def classify():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def model(C, scale, is_sparse):
        steps = [StandardScaler(with_mean=not is_sparse)] if scale else []
        return make_pipeline(*steps, LogisticRegression(C=C, max_iter=5000))

    for k in range(1, N_FOLDS + 1):
        out = OUT / f"fold{k}.csv"
        if out.is_file():
            continue
        fdir = fold_dir(k)
        with np.load(fdir / "split_and_predictions.npz") as f:
            tr, te, y_tr = f["train_idx"], f["test_idx"], f["y_train"]
        with np.load(fdir / "paper_tuned_comparison.npz") as b:     # refit the selected tuned models
            eC, esc, sC, ssc = b["expr_C"].item(), bool(b["expr_scale"]), b["scgpt_C"].item(), bool(b["scgpt_scale"])
        A = np.load(OUT / f"fold{k}_emb.npz", allow_pickle=True)
        allc = load_npz(OUT / f"fold{k}_thin.npz").astype(np.float32)
        nz = A["nz"]
        s_model = model(sC, ssc, False).fit(load_embeddings(fdir, len(tr) + len(te))[:len(tr)], y_tr)
        e_model = model(eC, esc, True).fit(log_norm(load_npz(fdir / "raw_counts.npz").tocsr())[tr], y_tr)
        e_hat = np.full(len(nz), "no signal", dtype=object)
        s_hat = e_hat.copy()
        e_hat[nz] = e_model.predict(log_norm(allc[nz]))
        s_hat[nz] = s_model.predict(A["emb"][nz])
        pd.DataFrame({"fold": k, "idx": A["cells"], "y": A["y"], "orig_depth": A["depth"],
                      "target": A["target"], "expr": e_hat, "scgpt": s_hat}).to_csv(out, index=False)
        print(f"fold {k}: classified")

    res = pd.concat([pd.read_csv(OUT / f"fold{k}.csv") for k in range(1, N_FOLDS + 1)])
    res.to_csv(PROJECT / "downsampling_results.csv", index=False)
    res["target"] = res["target"].astype(str)
    order = ["original", "2000", "1500", "1000", "800", "600", "400"]
    g = res.assign(**{f"{m}_correct": res[m] == res["y"] for m in ["expr", "scgpt"]},
                   **{f"{m}_to_oligo": res[m] == "oligodendrocyte" for m in ["expr", "scgpt"]}).groupby("target")
    summary = g[["expr_correct", "scgpt_correct", "expr_to_oligo", "scgpt_to_oligo"]].mean().reindex(order)
    summary.insert(0, "n_cells", g.size().reindex(order))
    (PROJECT / "results").mkdir(exist_ok=True)
    summary.to_csv(PROJECT / "results" / "downsampling_summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    {"embed": embed, "classify": classify}[sys.argv[1]]()
