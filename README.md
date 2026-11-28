# scGPT embeddings vs. gene expression on a human motor cortex atlas

A reproduction of the brain-atlas part of Khosravi et al., *Scientific Reports* (2026)
([paper](https://www.nature.com/articles/s41598-026-77853-3)), plus some follow-up analysis of where the
remaining errors come from.

The paper asks whether frozen scGPT cell embeddings are better features for cell-type annotation than the
log-normalised expression of the same genes, using donor-held-out cross-validation. I reran their protocol on the
human primary motor cortex atlas from CELLxGENE: 75,583 nuclei from 12 donors (6 ALS, 6 controls), 10 cell types.

## Results

My first pass used a plain logistic regression (C = 1) on both inputs, and scGPT came out clearly worse
(Macro F1 0.859 vs 0.923). After going back to the paper's methods I tuned the classifier separately for each
input, as they did. The scGPT embeddings are unit-norm, so at C = 1 they were heavily over-regularised: tuning
always picked either standardised features with C = 0.01 or raw features with C = 1000. With tuning, scGPT
reached 0.939 (paper: 0.940) and the difference to expression was no longer significant. With random forests
scGPT was better than expression, which is the one significant brain result in the paper.

Pooled Macro F1 over the five folds; delta = expression minus scGPT, with a 95% interval from resampling donors
(5,000 bootstrap draws).

| Classifier | Expression | scGPT | Delta [95% CI] | Paper delta [95% CI] |
| --- | --- | --- | --- | --- |
| Logistic regression, C = 1 | 0.923 | 0.859 | +0.064 [+0.025, +0.107] | - |
| Logistic regression, tuned | 0.926 | 0.939 | -0.013 [-0.029, +0.006] | -0.029 [-0.072, +0.004] |
| Random forest, tuned | 0.860 | 0.911 | -0.050 [-0.071, -0.021] | -0.039 [-0.066, -0.014] |

The paper's pooled scores are 0.911 / 0.940 (LR) and 0.870 / 0.908 (RF) for expression / scGPT.

![Macro F1 by classifier](figures/fig2_sensitivity.png)

Nearly all of these differences come from four small classes: pericytes, perivascular cells, endothelial cells
and CNS macrophages (104 to 247 nuclei each). The large classes sit at 0.98-0.99 F1 in every setting. Going from
C = 1 to the tuned model raised scGPT's F1 on perivascular cells from 0.60 to 0.90 and on pericytes from 0.61 to
0.92, while the overall accuracy barely moved.

![Per-class F1](figures/fig3_per_class.png)

## Where the remaining errors come from

About 30% of CNS macrophages are called microglia by both models. The paper reports the same
confusion, and the two populations are closely related, so I did not look further into it. I also found no sign
that ALS donors are harder to annotate than controls, though with six donors per group that is a weak statement.

Most vascular nuclei predicted as oligodendrocytes come from one donor, ALS_7 (36 of 167 with expression, 23 of 167
with scGPT; 0 to 2 in every other donor). My first guess was ambient RNA from oligodendrocytes, but the
misclassified nuclei carry no more MBP or PLP1 than the correctly classified ones. What stands out is depth: ALS_7's
vascular nuclei have a median of about 1.1k UMIs, half of any other donor, and within ALS_7 the misclassified
ones are shallower still (808 vs 1,377). Their own markers (CLDN5, PDGFRB, DCN) are weaker too.

![Depth of vascular nuclei](figures/fig4_depth.png)

Because depth and donor are confounded here, I downsampled 141 deep, correctly classified vascular nuclei from
the other donors (binomial thinning of the counts), re-embedded them with scGPT and re-classified them. At 1,500
UMIs and above almost nothing changes. Below that both models start to drift towards oligodendrocyte, the largest class:
about 3% at 1,000 UMIs and about 20% at 400. So low depth alone produces this kind of error, but at ALS_7's depth
it accounts for only part of that donor's error rate. scGPT was not more robust to low depth than expression.

![Downsampling](figures/fig5_downsampling.png)

## Differences from the paper

- scGPT `embed_data` was run with batch size 16 and without the fast transformer (paper: 256, fast transformer on).
- Fold 1 kept 959 genes after vocabulary matching; the paper reports 930-953.
- Random forests were trained with cuML on a GPU (max depth 40, 256 bins). scikit-learn on Colab's two CPU cores
  would have taken more than a day, so this part is an approximation of the paper's setup.
- XGBoost and the calibration analysis (ECE, temperature scaling) are not reproduced.

## Limitations and next steps

This is one atlas from one brain region with 12 donors, so the intervals are wide. The downsampling only used
nuclei that were already classified correctly, with one random draw per depth, and I did not look into what else
is special about ALS_7. I also did not fine-tune scGPT.

The two things I would look at next: training on this atlas and testing on an independent brain atlas, which the
paper leaves open and where pretrained embeddings should matter most; and letting the classifier abstain on
low-depth nuclei instead of defaulting to the majority class.

## Code

The analysis was done in Google Colab with intermediate files on Google Drive (`SCGPT_BRAIN_DIR`, default
`/content/drive/MyDrive/scgpt_brain`). The scripts in `src/` are the cleaned-up versions of what I ran:

- `01_prepare_folds.py` - donor-grouped folds, HVGs on training cells, scGPT vocabulary matching, C = 1 baseline (CPU)
- `02_embed_scgpt.py` - scGPT embeddings, cached in chunks so a disconnect does not lose progress (GPU)
- `03_lr_paper_protocol.py` - logistic regression tuned per input (CPU)
- `04_rf_cuml.py` - random forest tuned per input (GPU, cuML)
- `05_evaluate.py` - pooled Macro F1 and donor bootstrap (run once before step 4, which reads the donor IDs it writes)
- `06_error_analysis.py` - per-donor errors, marker genes and depth
- `07_downsampling.py` - `embed` on a GPU, then `classify`; split in two because fitting scikit-learn before
  scGPT's data loader starts its workers could deadlock the session
- `08_figures.py` - figures in `figures/` (report size) and `figures/slide/`

scGPT needs `scanpy==1.11.5` and `pandas==2.2.3` (restart the session after installing). The model weights
(`args.json`, `vocab.json`, `best_model.pt`) are from [wanglab/scGPT-human](https://huggingface.co/wanglab/scGPT-human).

`results/` holds the out-of-fold predictions behind the numbers above, and `notebooks/analysis.ipynb` rebuilds the
tables from them on a CPU in a few seconds. Counts and embeddings are not in the repository.

## Reference

Khosravi A., Khosravi A., Łangowski K., Sieczczyński M., Pastuszak K., Supernat A., Żaczek A. J. An accuracy and
calibration benchmark of scGPT pipelines and matched classical models for cell type annotation.
*Scientific Reports* (2026). https://doi.org/10.1038/s41598-026-77853-3
