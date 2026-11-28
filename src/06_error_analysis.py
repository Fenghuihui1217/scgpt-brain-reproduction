"""Step 6 - where do the remaining (tuned LR) errors come from?

1. Per-donor Macro F1 by disease status (ALS vs control) - descriptive only;
   per-donor Macro F1 is unstable when a donor has only a handful of rare cells.
2. Where rare classes go (confusion rows for vascular and immune classes).
3. Vascular -> oligodendrocyte errors by donor.
4. Marker genes and UMI depth of vascular nuclei, misclassified vs correct.

Writes PROJECT/vascular_depth.csv (needed by step 7) and tables under PROJECT/results/.
"""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import f1_score

from common import IMMUNE, PROJECT, VASCULAR, download_h5ad

MARKERS = {
    "oligodendrocyte": ["MBP", "PLP1", "MOBP", "ST18"],
    "pericyte / mural": ["PDGFRB", "RGS5", "ACTA2"],
    "endothelial": ["CLDN5", "FLT1"],
    "fibroblast-like": ["DCN", "COL1A2"],
    "microglia / macrophage": ["P2RY12", "CX3CR1", "MRC1", "CD163"],
}


def main():
    out = PROJECT / "results"
    df = pd.read_csv(out / "pooled_predictions_all.csv")
    a = ad.read_h5ad(download_h5ad(), backed="r")
    obs = a.obs
    assert (obs["cell_type"].to_numpy(str)[df["idx"]] == df["y"]).all()

    # 1. per donor
    disease = obs.groupby("donor_id", observed=True)["disease"].first()
    per_donor = pd.DataFrame([{"donor": d, "disease": disease[d], "n_cells": len(g),
                               "f1_expr": f1_score(g["y"], g["expr_tuned"], average="macro"),
                               "f1_scgpt": f1_score(g["y"], g["scgpt_tuned"], average="macro")}
                              for d, g in df.groupby("donor")])
    per_donor.to_csv(out / "per_donor_f1.csv", index=False)
    print(per_donor.groupby("disease")[["f1_expr", "f1_scgpt"]].mean().round(3))

    # 2. rare-class confusion rows
    rare = df["y"].isin(VASCULAR + IMMUNE)
    for col in ["expr_tuned", "scgpt_tuned"]:
        tab = pd.crosstab(df.loc[rare, "y"], df.loc[rare, col])
        tab.to_csv(out / f"rare_class_confusion_{col}.csv")
        print(f"\n{col}\n", tab.to_string())

    # 3. vascular -> oligodendrocyte by donor
    v = df[df["y"].isin(VASCULAR)].copy()
    v["mis"] = (v["expr_tuned"] == "oligodendrocyte") | (v["scgpt_tuned"] == "oligodendrocyte")
    by_donor = v.groupby("donor").agg(n=("y", "size"),
                                      expr_to_oligo=("expr_tuned", lambda s: (s == "oligodendrocyte").sum()),
                                      scgpt_to_oligo=("scgpt_tuned", lambda s: (s == "oligodendrocyte").sum()))

    # 4. depth and markers (full-transcriptome UMIs)
    rows = np.sort(v["idx"].to_numpy())
    X = sparse.csr_matrix(a.raw.X[rows, :])
    total = pd.Series(np.asarray(X.sum(1)).ravel(), index=rows)
    v["depth"] = total.loc[v["idx"]].to_numpy()
    v[["idx", "donor", "y", "depth"]].to_csv(PROJECT / "vascular_depth.csv", index=False)
    by_donor["median_depth"] = v.groupby("donor")["depth"].median()
    by_donor.to_csv(out / "vascular_errors_by_donor.csv")
    print("\n", by_donor.sort_values("median_depth").to_string())

    sym = a.var["feature_name"].astype(str)
    sym2ens = pd.Series(sym.index, index=sym.values)
    genes = [g for gs in MARKERS.values() for g in gs if g in sym2ens.index]
    ref = df[df["y"] == "oligodendrocyte"].sample(300, random_state=0).assign(group="oligodendrocyte (reference)")
    v["group"] = v["y"] + np.where(v["mis"], " | predicted oligodendrocyte", " | correct")
    sel = pd.concat([v[["idx", "group"]], ref[["idx", "group"]]])
    r = np.sort(sel["idx"].to_numpy())
    Xs = sparse.csr_matrix(a.raw.X[r, :])
    lib = np.asarray(Xs.sum(1)).ravel()
    expr = np.log1p(Xs[:, a.raw.var_names.get_indexer(sym2ens[genes].to_numpy())].toarray() / lib[:, None] * 1e4)
    E = pd.DataFrame(expr, columns=genes, index=r)
    E["umis"] = lib
    E["group"] = sel.set_index("idx").loc[r, "group"].to_numpy()
    markers = E.groupby("group").mean()
    markers.insert(0, "n_cells", E.groupby("group").size())
    markers.to_csv(out / "vascular_marker_means.csv")
    print("\n", markers.round(2).to_string())
    a.file.close()


if __name__ == "__main__":
    main()
