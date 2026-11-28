"""Step 5 - pooled out-of-fold Macro F1 and paired donor-cluster bootstrap.

Pools the five folds for three settings (untuned LR, tuned LR, tuned RF), resamples
the 12 donors 5,000 times (summing per-donor confusion matrices) and reports
expression - scGPT with a 95% interval, as in the paper.

Writes:
  PROJECT/pooled_predictions.csv          untuned predictions + donor (used by step 4)
  PROJECT/results/pooled_predictions_all.csv
  PROJECT/results/macro_f1_summary.csv
  PROJECT/results/per_class_f1.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import (N_FOLDS, PROJECT, UNTUNED_FILE, bootstrap_weights, donor_confusions, donor_ids,
                    fold_dir, macro_f1, paired_delta)

SETTINGS = {"C1": "LR, untuned (C = 1)", "tuned": "LR, tuned", "rf": "RF, tuned (cuML)"}
PAPER = {"tuned": (0.911, 0.940, -0.0285, -0.0720, 0.0039), "rf": (0.870, 0.908, -0.0387, -0.066, -0.014)}


def collect(donors):
    parts = []
    for k in range(1, N_FOLDS + 1):
        d = fold_dir(k)
        with np.load(d / UNTUNED_FILE[k]) as a, np.load(d / "paper_tuned_comparison.npz") as b:
            idx = a["test_idx"]
            assert np.array_equal(idx, b["test_idx"])
            frame = pd.DataFrame({"fold": k, "idx": idx, "donor": donors[idx], "y": a["y_test"].astype(str),
                                  "expr_C1": a["expression_pred"].astype(str), "scgpt_C1": a["scgpt_pred"].astype(str),
                                  "expr_tuned": b["expr_pred"].astype(str), "scgpt_tuned": b["scgpt_pred"].astype(str)})
        if (d / "rfgpu_comparison.npz").is_file():
            with np.load(d / "rfgpu_comparison.npz") as c:
                assert np.array_equal(idx, c["test_idx"])
                frame["expr_rf"] = c["expr_pred"].astype(str)
                frame["scgpt_rf"] = c["scgpt_pred"].astype(str)
        parts.append(frame)
    df = pd.concat(parts, ignore_index=True)
    assert df["idx"].is_unique
    return df


def main():
    df = collect(donor_ids())
    out = PROJECT / "results"
    out.mkdir(exist_ok=True)
    df[["fold", "idx", "donor", "y", "expr_C1", "scgpt_C1"]].rename(
        columns={"expr_C1": "expr", "scgpt_C1": "scgpt"}).to_csv(PROJECT / "pooled_predictions.csv", index=False)
    df.to_csv(out / "pooled_predictions_all.csv", index=False)

    classes = np.unique(df["y"])
    W = bootstrap_weights(df["donor"].nunique())
    rows, per_class = [], {"n_cells": df["y"].value_counts().reindex(classes)}
    for key, name in SETTINGS.items():
        if f"expr_{key}" not in df:
            continue
        cm = {r: donor_confusions(df, f"{r}_{key}", classes) for r in ["expr", "scgpt"]}
        d, lo, hi = paired_delta(cm["expr"], cm["scgpt"], W)
        rows.append({"setting": name,
                     "accuracy_expr": accuracy_score(df["y"], df[f"expr_{key}"]),
                     "accuracy_scgpt": accuracy_score(df["y"], df[f"scgpt_{key}"]),
                     "macro_f1_expr": macro_f1(cm["expr"].sum(0)), "macro_f1_scgpt": macro_f1(cm["scgpt"].sum(0)),
                     "delta_expr_minus_scgpt": d, "ci_low": lo, "ci_high": hi,
                     **({"paper_expr": PAPER[key][0], "paper_scgpt": PAPER[key][1], "paper_delta": PAPER[key][2],
                         "paper_ci_low": PAPER[key][3], "paper_ci_high": PAPER[key][4]} if key in PAPER else {})})
        for r in ["expr", "scgpt"]:
            per_class[f"{r}_{key}"] = f1_score(df["y"], df[f"{r}_{key}"], labels=classes, average=None)

    cm_t = donor_confusions(df, "scgpt_tuned", classes)
    cm_u = donor_confusions(df, "scgpt_C1", classes)
    d, lo, hi = paired_delta(cm_t, cm_u, W)
    rows.append({"setting": "scGPT: tuned LR - untuned LR", "delta_expr_minus_scgpt": d, "ci_low": lo, "ci_high": hi})

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "macro_f1_summary.csv", index=False)
    pd.DataFrame(per_class, index=classes).to_csv(out / "per_class_f1.csv")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
