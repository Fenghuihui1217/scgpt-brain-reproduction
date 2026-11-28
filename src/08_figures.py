"""Step 8 - figures 1-5, report (7.2 in wide) and slide (16:9, larger type) versions.

Reads results/pooled_predictions_all.csv, vascular_depth.csv, downsampling_results.csv
and the h5ad (UMAP coordinates). Writes PNG (300 dpi) + SVG to
PROJECT/figures/report/ and PROJECT/figures/slide/. CPU runtime.
"""
import subprocess

import anndata as ad
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import f1_score

from common import (IMMUNE, PROJECT, VASCULAR, bootstrap_weights, donor_confusions, download_h5ad,
                    macro_f1)

# ---------- style ----------
subprocess.run("apt-get -qq install -y fonts-liberation > /dev/null 2>&1", shell=True)
for f in fm.findSystemFonts():
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
FONT = next(f for f in ["Arial", "Liberation Sans", "DejaVu Sans"] if f in {x.name for x in fm.fontManager.ttflist})

EXPR, EXPR_L = "#7088D0", "#DCE3F3"        # matched expression
SCGPT, SCGPT_L = "#3FB58E", "#CFEEE2"      # frozen scGPT
VASC = "#C0609A"                           # vascular cells / error focus
IMM, OTHER, EDGE, INK, INK2, BAND = "#4F587D", "#D9D9D9", "#2b2b2b", "#1a1a1a", "#666666", "#F6F6F6"
PAPER = {"lr": {"expr": 0.911, "scgpt": 0.940, "d": (-0.0285, (-0.0720, 0.0039))},
         "rf": {"expr": 0.870, "scgpt": 0.908, "d": (-0.0387, (-0.066, -0.014))}}


def theme(mode):
    s = 1.0 if mode == "report" else 1.5
    mpl.rcParams.update({
        "font.family": FONT, "font.size": 8.5 * s, "text.color": INK,
        "axes.edgecolor": INK, "axes.linewidth": 0.8 * s, "axes.labelcolor": INK, "axes.labelsize": 9 * s,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10.5 * s, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3 * s, "ytick.major.size": 3 * s,
        "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.width": 0.8 * s, "ytick.major.width": 0.8 * s,
        "xtick.labelsize": 8 * s, "ytick.labelsize": 8 * s, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "legend.fontsize": 8 * s, "legend.handlelength": 1.3, "legend.handleheight": 1.0,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
        "svg.fonttype": "none", "pdf.fonttype": 42})
    return s


def head(ax, title, sub, s):
    ax.set_title(title, pad=20 * s)
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 7 * s), textcoords="offset points",
                fontsize=7.5 * s, color=INK2, va="bottom")


def save(fig, name, mode):
    out = PROJECT / "figures" / mode
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def short(t):
    return t.replace("central nervous system", "CNS").replace("oligodendrocyte precursor cell", "OPC")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


# ---------- data ----------
df = pd.read_csv(PROJECT / "results" / "pooled_predictions_all.csv")
a = ad.read_h5ad(download_h5ad(), backed="r")
ct = a.obs["cell_type"].astype(str).to_numpy()
U = np.asarray(a.obsm[next(k for k in a.obsm.keys() if "umap" in k.lower())])[:, :2]
a.file.close()
classes = np.unique(df["y"])
ncls = df["y"].value_counts()

SET = ["C1", "tuned", "rf"]
cols = [f"{r}_{s_}" for s_ in SET for r in ["expr", "scgpt"]]
CM = {c: donor_confusions(df, c, classes) for c in cols}
W = bootstrap_weights(df["donor"].nunique())
pt = {c: macro_f1(CM[c].sum(0)) for c in cols}
band = {c: np.percentile([macro_f1(np.tensordot(w, CM[c], 1)) for w in W], [2.5, 97.5]) for c in cols}
fold_f1 = {c: np.array([f1_score(g["y"], g[c], average="macro") for _, g in df.groupby("fold")]) for c in cols}
dlt = {}
for s_ in SET:
    b = [macro_f1(np.tensordot(w, CM[f"expr_{s_}"], 1)) - macro_f1(np.tensordot(w, CM[f"scgpt_{s_}"], 1)) for w in W]
    dlt[s_] = (pt[f"expr_{s_}"] - pt[f"scgpt_{s_}"], tuple(np.percentile(b, [2.5, 97.5])))
f1c = {c: pd.Series(f1_score(df["y"], df[c], labels=classes, average=None), index=classes)
       for c in ["scgpt_C1", "scgpt_tuned", "expr_tuned"]}

dep = pd.read_csv(PROJECT / "vascular_depth.csv")
v = df[df["y"].isin(VASCULAR)].merge(dep[["idx", "depth"]], on="idx")
v["mis"] = (v["expr_tuned"] == "oligodendrocyte") | (v["scgpt_tuned"] == "oligodendrocyte")
als7 = v[v["donor"] == "ALS_7"]
ALS7 = {"depth": als7["depth"].median(),
        "expr": (als7["expr_tuned"] == "oligodendrocyte").mean(),
        "scgpt": (als7["scgpt_tuned"] == "oligodendrocyte").mean()}

res = pd.read_csv(PROJECT / "downsampling_results.csv")
res["target"] = res["target"].astype(str)
orig_med = res.loc[res["target"] == "original", "orig_depth"].median()
xmap = {"original": orig_med, **{t: float(t) for t in ["2000", "1500", "1000", "800", "600", "400"]}}
ds = {}
for m in ["expr", "scgpt"]:
    rows = []
    for t, g in res.groupby("target"):
        for kind, k in [("correct", (g[m] == g["y"]).sum()), ("oligo", (g[m] == "oligodendrocyte").sum())]:
            lo, hi = wilson(k, len(g))
            rows.append({"x": xmap[t], "kind": kind, "p": k / len(g), "lo": lo, "hi": hi})
    ds[m] = pd.DataFrame(rows).sort_values("x")


for mode in ["report", "slide"]:
    s = theme(mode)
    Wd = 7.2 if mode == "report" else 13.3
    L = (lambda x, y: f"{x}  {y}") if mode == "report" else (lambda x, y: y)
    jit = np.random.default_rng(1)

    # ---------- Figure 1: data overview ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(Wd, Wd * 0.47), gridspec_kw={"width_ratios": [1.15, 1]})
    grp = np.where(np.isin(ct, VASCULAR), "v", np.where(np.isin(ct, IMMUNE), "i", "o"))
    for g, col, sz in [("o", OTHER, 0.35), ("i", IMM, 3), ("v", VASC, 10)]:
        m = grp == g
        ax1.scatter(U[m, 0], U[m, 1], s=sz * s, c=col, lw=0, rasterized=True)
    span = np.ptp(U, axis=0)
    callout = {"perivascular cell": (0.0, 0.17), "pericyte": (0.10, 0.09),
               "endothelial cell": (0.06, -0.07), "central nervous system macrophage": (0.10, -0.12)}
    for t in np.unique(ct):
        c = np.median(U[ct == t], axis=0)
        halo = [pe.withStroke(linewidth=2.2 * s, foreground="white")]
        if t in callout:
            ax1.annotate(short(t), xy=c, xytext=c + np.array(callout[t]) * span, fontsize=6.8 * s, weight="bold",
                         color=INK, ha="left", va="center", path_effects=halo,
                         arrowprops=dict(arrowstyle="-", lw=0.6 * s, color=INK, shrinkA=1, shrinkB=2))
        else:
            if t == "microglial cell":
                c = c + np.array([0, -0.07]) * span
            ax1.text(*c, short(t), fontsize=6.8 * s, ha="center", va="center", color=INK,
                     weight="bold" if t in VASCULAR + IMMUNE else "normal", path_effects=halo)
    for sp in ax1.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8 * s)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_xlabel("UMAP1", weight="bold")
    ax1.set_ylabel("UMAP2", weight="bold")
    ax1.legend(handles=[Patch(color=VASC, label="Vascular"), Patch(color=IMM, label="Immune"),
                        Patch(color=OTHER, label="Neurons & glia")], loc="lower left", fontsize=7 * s)
    head(ax1, L("a", "Primary motor cortex atlas"), "75,583 nuclei · 6 ALS + 6 control donors", s)

    cnt = pd.Series(ct).value_counts().sort_values()
    fc = [VASC if t in VASCULAR else IMM if t in IMMUNE else OTHER for t in cnt.index]
    ax2.barh([short(t) for t in cnt.index], cnt.values, color=fc, edgecolor=EDGE, linewidth=0.5 * s, height=0.66)
    ax2.set_xscale("log")
    ax2.set_xlim(60, cnt.max() * 5)
    for i, n in enumerate(cnt.values):
        ax2.text(n * 1.15, i, f"{n:,}", va="center", fontsize=7 * s, color=INK2)
    ax2.set_xlabel("Nuclei (log scale)")
    head(ax2, L("b", "Rare vascular and immune classes"), "Class sizes span >300-fold", s)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1_overview", mode)

    # ---------- Figure 2: the verdict depends on the classifier ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(Wd, Wd * 0.46), gridspec_kw={"width_ratios": [1.35, 1]})
    cats = [("LR\nuntuned", "C1", None), ("LR\ntuned", "tuned", None), ("LR\npaper", None, "lr"),
            ("RF\ntuned", "rf", None), ("RF\npaper", None, "rf")]
    ax1.axvline(2.5, color="#cfcfcf", lw=0.8 * s, ls=(0, (3, 3)))
    for i, (lab, key, paper) in enumerate(cats):
        for rep, col, light, dx in [("expr", EXPR, EXPR_L, -0.17), ("scgpt", SCGPT, SCGPT_L, 0.17)]:
            if key:
                c = f"{rep}_{key}"
                lo, hi = band[c]
                ax1.scatter(i + dx + jit.uniform(-0.05, 0.05, 5), fold_f1[c], s=13 * s, c=light,
                            edgecolors=EDGE, linewidths=0.4 * s, zorder=3)
                ax1.plot([i + dx] * 2, [lo, hi], color=col, lw=2 * s, solid_capstyle="round", zorder=2)
                ax1.scatter(i + dx, pt[c], s=52 * s, c=col, marker="D", edgecolors=EDGE, linewidths=0.7 * s, zorder=4)
            else:
                ax1.scatter(i + dx, PAPER[paper][rep], s=52 * s, c="white", edgecolors=col,
                            linewidths=1.6 * s, zorder=4)
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels([c[0] for c in cats])
    ax1.set_xlim(-0.6, 4.6)
    ax1.set_ylabel("Macro F1")
    ax1.set_ylim(0.72, 1.0)
    ax1.legend(handles=[Patch(color=EXPR, label="Expression"), Patch(color=SCGPT, label="scGPT")], loc="lower right")
    head(ax1, L("a", "Same embeddings, different classifiers"),
         "Diamond: pooled · bar: 95% donor bootstrap · dots: folds · ring: paper", s)

    rows = [("LR untuned", *dlt["C1"], False), ("LR tuned", *dlt["tuned"], False),
            ("LR paper", *PAPER["lr"]["d"], True), ("RF tuned", *dlt["rf"], False), ("RF paper", *PAPER["rf"]["d"], True)]
    ax2.axvline(0, color=INK2, lw=0.8 * s, ls=(0, (3, 3)))
    ax2.axhline(2.5, color="#cfcfcf", lw=0.8 * s, ls=(0, (3, 3)))
    for i, (lab, d, (lo, hi), is_paper) in enumerate(rows):
        ax2.plot([lo, hi], [i, i], color=INK, lw=1.8 * s, solid_capstyle="round")
        ax2.scatter(d, i, s=52 * s, marker="o" if is_paper else "D", c="white" if is_paper else "#BDBDBD",
                    edgecolors=INK, linewidths=1.2 * s if is_paper else 0.8 * s, zorder=3)
        tx = max(hi, 0) + 0.015
        ax2.text(tx, i - 0.12, f"{d:+.3f}{'' if lo < 0 < hi else ' *'}", va="center", fontsize=7.5 * s, weight="bold")
        ax2.text(tx, i + 0.22, f"[{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=6 * s, color=INK2)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlim(-0.09, 0.22)
    ax2.set_ylim(4.6, -0.6)
    ax2.set_xlabel("Δ Macro F1 (expression − scGPT)")
    head(ax2, L("b", "The verdict depends on the classifier"), "Left of 0 favours scGPT · * 95% interval excludes 0", s)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig2_sensitivity", mode)

    # ---------- Figure 3: per-class F1 ----------
    order = ncls.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(Wd * (0.78 if mode == "report" else 0.62), Wd * 0.5))
    for i, t in enumerate(order):
        if ncls[t] < 300:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)
        ax.plot([f1c["scgpt_C1"][t], f1c["scgpt_tuned"][t]], [i, i], color=SCGPT_L, lw=4 * s,
                solid_capstyle="round", zorder=1)
        ax.scatter(f1c["scgpt_C1"][t], i, s=48 * s, c="white", edgecolors=SCGPT, linewidths=1.5 * s, zorder=2)
        ax.scatter(f1c["scgpt_tuned"][t], i, s=48 * s, c=SCGPT, edgecolors=EDGE, linewidths=0.6 * s, zorder=3)
        ax.scatter(f1c["expr_tuned"][t], i, s=40 * s, c=EXPR, marker="D", edgecolors=EDGE, linewidths=0.6 * s, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.invert_yaxis()
    ax.set_yticklabels([f"{short(t)}  ({ncls[t]:,})" for t in order])
    ax.set_xlim(0.55, 1.005)
    ax.set_xlabel("Per-class F1")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=SCGPT, mew=1.5 * s, ms=6.5 * s, label="scGPT, untuned"),
                       Line2D([], [], marker="o", ls="", mfc=SCGPT, mec=EDGE, mew=0.6 * s, ms=6.5 * s, label="scGPT, tuned"),
                       Line2D([], [], marker="D", ls="", mfc=EXPR, mec=EDGE, mew=0.6 * s, ms=5.5 * s, label="Expression, tuned")],
              loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, columnspacing=1.2)
    head(ax, "Over-regularisation hits rare classes", "Shaded rows: <300 nuclei · class size in brackets", s)
    fig.tight_layout()
    save(fig, "fig3_per_class", mode)

    # ---------- Figure 4: depth of vascular nuclei ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(Wd, Wd * 0.44), gridspec_kw={"width_ratios": [1.15, 1]})
    med = v.groupby("donor")["depth"].median().sort_values()
    ax1.bar(range(len(med)), med.values, width=0.68, edgecolor=EDGE, linewidth=0.5 * s,
            color=[VASC if d == "ALS_7" else OTHER for d in med.index])
    for i, (d, m) in enumerate(med.items()):
        ax1.text(i, m + med.max() * 0.02, f"{m / 1000:.1f}k", ha="center", fontsize=6.5 * s,
                 weight="bold" if d == "ALS_7" else "normal", color=INK if d == "ALS_7" else INK2)
    ax1.set_xticks(range(len(med)))
    ax1.set_xticklabels(med.index, rotation=45, ha="right")
    ax1.set_ylabel("Median UMIs per vascular nucleus")
    head(ax1, L("a", "One donor has shallow vascular nuclei"), "Vascular nuclei only, by donor", s)
    for i, t in enumerate(VASCULAR):
        for mis, fill, dx in [(False, "#EDEDED", -0.18), (True, VASC, 0.18)]:
            d = v[(v["y"] == t) & (v["mis"] == mis)]["depth"]
            ax2.scatter(i + dx + jit.uniform(-0.08, 0.08, len(d)), d, s=13 * s, c=fill,
                        edgecolors=EDGE, linewidths=0.35 * s, alpha=0.9, zorder=2)
            ax2.plot([i + dx - 0.13, i + dx + 0.13], [d.median()] * 2, color=INK, lw=2 * s,
                     solid_capstyle="round", zorder=3)
    ax2.set_yscale("log")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([t.replace(" cell", "") for t in VASCULAR])
    ax2.set_ylabel("UMIs per nucleus")
    ax2.legend(handles=[Line2D([], [], marker="o", ls="", mfc="#EDEDED", mec=EDGE, ms=6 * s, label="Correct"),
                        Line2D([], [], marker="o", ls="", mfc=VASC, mec=EDGE, ms=6 * s, label="Predicted oligodendrocyte")],
               loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    head(ax2, L("b", "Errors are shallow, not contaminated"), "Lines: medians · oligodendrocyte markers not elevated", s)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig4_depth", mode)

    # ---------- Figure 5: downsampling ----------
    fig, axes = plt.subplots(1, 2, figsize=(Wd, Wd * 0.42))
    for ax, kind, ylab in [(axes[0], "correct", "Still correctly classified (%)"),
                           (axes[1], "oligo", "Predicted oligodendrocyte (%)")]:
        ax.axvspan(700, 1150, color=VASC, alpha=0.08, lw=0)
        for m, col, mk, dx in [("expr", EXPR, "D", 0.985), ("scgpt", SCGPT, "o", 1.015)]:
            d = ds[m][ds[m]["kind"] == kind]
            ax.fill_between(d["x"], d["lo"] * 100, d["hi"] * 100, color=col, alpha=0.12, lw=0)
            ax.plot(d["x"], d["p"] * 100, color=col, lw=1.8 * s, zorder=2)
            ax.scatter(d["x"] * dx, d["p"] * 100, s=36 * s, marker=mk, c=col, edgecolors=EDGE, linewidths=0.6 * s, zorder=3)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ticks = [orig_med, 2000, 1000, 600, 400]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["Original"] + [f"{t:,}" for t in ticks[1:]])
        ax.minorticks_off()
        ax.set_xlabel("UMIs per nucleus after downsampling")
        ax.set_ylabel(ylab)
    axes[0].set_ylim(60, 103)
    axes[1].set_ylim(-1, 30)
    for m, col, mk in [("expr", EXPR, "D"), ("scgpt", SCGPT, "o")]:
        axes[1].scatter(ALS7["depth"] * (0.97 if m == "expr" else 1.03), ALS7[m] * 100, s=60 * s, marker=mk,
                        c="white", edgecolors=col, linewidths=1.6 * s, zorder=4)
    axes[0].text(np.sqrt(700 * 1150), 61.5, "ALS_7\ndepth", ha="center", va="bottom", fontsize=6.5 * s, color=VASC)
    axes[1].text(np.sqrt(700 * 1150), 29.5, "ALS_7\ndepth", ha="center", va="top", fontsize=6.5 * s, color=VASC)
    axes[1].text(1300, 17.7, "ALS_7\nobserved", ha="right", va="center", fontsize=6.8 * s, color=INK2)
    axes[0].legend(handles=[Line2D([], [], marker="D", color=EXPR, mec=EDGE, ms=6 * s, lw=1.8 * s, label="Expression"),
                            Line2D([], [], marker="o", color=SCGPT, mec=EDGE, ms=6 * s, lw=1.8 * s, label="scGPT")],
                   loc="lower left")
    head(axes[0], L("a", "Depth alone degrades rare-class calls"),
         f"{res['idx'].nunique()} deep, correctly classified vascular nuclei from 11 donors · band: 95% Wilson CI", s)
    head(axes[1], L("b", "…and pulls them towards the majority class"),
         "Depth explains part, not all, of ALS_7's error rate", s)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig5_downsampling", mode)

print("figures written to", PROJECT / "figures")
