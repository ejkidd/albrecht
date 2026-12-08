# Checks on public data

Run on 2026-12-08 with the data named below. Nothing here comes from the data the whole-blood models were trained on.

## Spatial: 10x Visium CytAssist FFPE human breast cancer (Janesick et al., Nat Commun 2023)

- Spots: `CytAssist_FFPE_Human_Breast_Cancer` (10x Genomics, Space Ranger 2.0), 4,992 spots under tissue.
- Reference: the matched Chromium Flex scFFPE-seq sample (GEO GSE243275, GSM7782698), labelled with the
  authors' `scFFPE-Seq` annotations from `GSE243275_Barcode_Cell_Type_Matrices.xlsx`, hybrid labels removed:
  17 cell types, built with `albrecht spatial-reference`.
- Truth: the authors' own spot annotations (the `Visium` sheet of the same workbook), which ALBRECHT never sees.
- Leukocytes = B, CD4+ T, CD8+ T, IRF7+ DCs, LAMP3+ DCs, macrophages 1 and 2, mast cells.

| Annotated region | Spots | Mean leukocyte share of RNA |
| --- | ---: | ---: |
| immune | 263 | 0.551 |
| stromal/endothelial/immune | 594 | 0.279 |
| stromal | 555 | 0.245 |
| myoepithelial/stromal/immune | 110 | 0.234 |
| adipocytes | 505 | 0.226 |
| mixed | 438 | 0.174 |
| stromal/endothelial | 1005 | 0.151 |
| mixed/invasive | 369 | 0.125 |
| DCIS #2 | 210 | 0.111 |
| DCIS #1 | 344 | 0.088 |
| invasive | 599 | 0.046 |

Leukocyte share separates spots annotated `immune` from tumour spots (invasive, DCIS) with ROC AUC 0.995.
Adipocyte spots read 0.23: the scFFPE reference has no adipocytes and these spots have few UMIs, so a reference must
cover the tissue's cell types. (An earlier version, before shares were corrected for each type's marker mass, gave
AUC 0.994 but read invasive tumour at 0.095.)

## Bulk tissue: Tabula Sapiens, donors held out

References were built from per-donor, per-cell-type pseudobulks of Tabula Sapiens (CC BY 4.0) with types collapsed
by `tissue.COARSE_RULES`. Each donor in turn was left out of the reference, its cells were summed into one bulk
library, and the fit was compared with that donor's share of reads per type.

| Organ | Donors (most for any type) | Coarse types (with error) | Median RMSE | Fine types (with error) | Median RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| bladder | 6 | 11 (10) | 0.018 | 20 (19) | 0.010 |
| blood | 8 | 9 (8) | 0.035 | 18 (16) | 0.023 |
| bone marrow | 7 | 12 (12) | 0.036 | 19 (18) | 0.030 |
| eye | 4 | 21 (15) | 0.038 | 25 (18) | 0.032 |
| fat | 6 | 13 (11) | 0.026 | 21 (18) | 0.023 |
| heart | 6 | 11 (10) | 0.030 | 15 (14) | 0.026 |
| large intestine | 5 | 15 (14) | 0.036 | 23 (20) | 0.018 |
| liver | 4 | 13 (13) | 0.055 | 20 (16) | 0.048 |
| lymph node | 6 | 12 (9) | 0.036 | 21 (18) | 0.016 |
| lung | 4 | 15 (14) | 0.028 | 29 (28) | 0.017 |
| mammary | 2 | 8 (0) | – | 12 (0) | – |
| muscle | 6 | 15 (14) | 0.023 | 23 (21) | 0.020 |
| pancreas | 2 | 10 (3) | 0.086 | 13 (3) | 0.092 |
| prostate | 3 | 9 (9) | 0.057 | 12 (12) | 0.032 |
| salivary gland | 4 | 14 (12) | 0.029 | 23 (17) | 0.013 |
| skin | 4 | 11 (10) | 0.024 | 16 (15) | 0.020 |
| small intestine | 5 | 18 (16) | 0.012 | 28 (26) | 0.007 |
| spleen | 6 | 9 (9) | 0.025 | 20 (20) | 0.024 |
| thymus | 5 | 15 (14) | 0.040 | 27 (23) | 0.032 |
| tongue | 5 | 14 (11) | 0.015 | 19 (16) | 0.011 |
| trachea | 5 | 13 (13) | 0.027 | 17 (17) | 0.022 |
| uterus | 2 | 10 (0) | – | 16 (0) | – |
| vasculature | 4 | 11 (11) | 0.020 | 20 (20) | 0.018 |

RMSE is of the RNA share, per cell type, over held-out donors; the median is over types. A type gets an error
only if at least three held-out donors had it; mammary and uterus have two donors, so theirs ship unvalidated.
Every type's error is in `docs/tissue_errors.csv` and travels with the reference, so `albrecht tissue
--intervals` reports it per type.

Cell shares (`--cells`, dividing by UMIs per cell) were less accurate, 7 to 10 points, because mRNA per cell
estimated from single-cell data varies between donors. Neutrophils, which carry little RNA, were missed in all
three organs. Kidney was not shipped: its pseudobulk has one donor and a single epithelial label. Pseudobulk mixtures
share the reference's technology, so error on real bulk RNA-seq will be larger.

## miRNA: miR-Blood (GEO GSE225872)

The bundled reference was fitted back to the 52 EDTA whole-blood libraries in the same study (log2(RPM+1) values
turned back into RPM). Red cells, platelets and plasma took 96% (SD 1.3%) of the miRNA signal. The split of the
remaining 4% among leukocytes depended on marker settings: mean neutrophil share of leukocytes ranged from 2% to 42%
across six reasonable settings, against roughly 60% expected in adult blood. ALBRECHT therefore reports only the
component signal shares and the miR-223-3p/miR-150-5p index by default (mean 4.3, SD 0.8 log2 units across the 52
libraries), and leukocyte fractions only with `--fractions`.

## Ligand-receptor potential

No ground truth exists for communication in blood. On the bundled example, the top-ranked pairs are neutrophil
CXCL8 to CXCR1/CXCR2 and SELPLG-SELL, which matches what neutrophils express; pairs built on mitochondrial rRNA
reads (humanin) are excluded.

## Whole-blood estimates against mass cytometry: COMBAT

COMBAT (Zenodo 6120249, CC BY 4.0) measured whole-blood composition by mass cytometry and sequenced whole-blood
RNA from the same draws: 127 matched libraries from 8 healthy volunteers and patients with COVID-19 (mild to
critical) or sepsis. Raw counts were read with `albrecht.load` (Ensembl IDs) and compared with CyTOF frequencies
among classified leukocytes.

| Population | Measured mean | RMSE | Bias | r |
| --- | ---: | ---: | ---: | ---: |
| Neutrophils | 0.813 | 0.069 | -0.020 | 0.90 |
| Lymphocytes | 0.131 | 0.053 | +0.008 | 0.90 |
| Monocytes (CyTOF myeloid) | 0.046 | 0.021 | -0.002 | 0.76 |
| Eosinophils | 0.008 | 0.010 | +0.005 | 0.81 |
| Basophils | 0.002 | 0.002 | +0.001 | 0.76 |
| T cells | 0.102 | 0.051 | +0.009 | 0.86 |
| NK cells | 0.015 | 0.014 | +0.012 | 0.89 |
| B cells | 0.010 | 0.006 | +0.003 | 0.85 |
| pDC | 0.0005 | 0.0006 | -0.0002 | 0.74 |
| Plasma cells (plasmablasts) | 0.004 | 0.008 | -0.004 | 0.78 |
| Lineage B (B + plasmablasts) | 0.014 | 0.046 | +0.043 | 0.64 |

These errors feed the prediction intervals. The lineage B estimate runs about 4 points high in this cohort, where
B cells are rare. PBMC flow cytometry in COMBAT (frozen cells, monocyte subsets) did not agree with the monocyte
subset estimates (r near 0); freezing and PBMC isolation change monocyte subsets, so this was not used.

### Subsets

The subsets were gated within the COMBAT major cell types (`combat_cytof_gate.R`). Density valleys ignore the zero
spike and are floored at 0.75 arcsinh. Each gate was checked against expected blood frequencies before use. v2
gave CD4 T, CD8 T, gamma-delta T, B and CD16-monocyte gates. v3 gave Treg (CD25+ CD127lo, 4% of CD4), naive and
memory CD8 (CD45RA and CD27), and CD56-bright NK (CD16lo, CD56 above the 90th centile of CD16+ NK; 9% of NK). MAIT
(Va7.2+ CD161+) is 0.7% of T cells, low but expected in COVID-19 and sepsis. v4 gave naive and memory CD4 (CD45RA
cut between zeros and positives, CD27; 19% naive, low but expected in these patients) and CD14 and intermediate
monocytes (92% and 2% of monocytes). cDC (1.1% of leukocytes, against an expected 0.1–0.5%) did not give a plausible
gate and keeps a stability interval. As fractions of
leukocytes:

| Population | Measured mean | RMSE | Bias | r |
| --- | ---: | ---: | ---: | ---: |
| CD4 T | 0.0645 | 0.0370 | +0.0167 | 0.85 |
| CD8 T | 0.0304 | 0.0310 | -0.0160 | 0.86 |
| Gamma-delta T | 0.0020 | 0.0034 | +0.0003 | 0.57 |
| Naive B (IgD+ CD27−) | 0.0049 | 0.0044 | +0.0016 | 0.74 |
| Other B (memory) | 0.0049 | 0.0043 | -0.0012 | 0.70 |
| Treg (CD25+ CD127lo) | 0.0025 | 0.0021 | +0.0016 | 0.80 |
| MAIT (Va7.2+ CD161+) | 0.0010 | 0.0025 | +0.0015 | 0.77 |
| Naive CD8 T (CD45RA+ CD27+) | 0.0047 | 0.0052 | -0.0028 | 0.84 |
| Memory CD8 T (CD45RA−) | 0.0222 | 0.0215 | -0.0105 | 0.81 |
| CD56-bright NK | 0.0014 | 0.0015 | -0.0001 | 0.52 |
| CD56-dim NK | 0.0137 | 0.0136 | +0.0106 | 0.87 |
| Naive CD4 T (CD45RA+ CD27+) | 0.0128 | 0.0279 | +0.0218 | 0.85 |
| Memory CD4 T | 0.0491 | 0.0335 | -0.0059 | 0.79 |
| CD14 monocytes | 0.0239 | 0.0260 | +0.0230 | 0.71 |
| Intermediate monocytes (CD14+ CD16+) | 0.0008 | 0.0039 | +0.0036 | 0.35 |
| CD16 monocytes (CD14− CD16+) | 0.0020 | 0.0075 | +0.0061 | 0.42 |

These errors feed the prediction intervals for the same names in the leukocytes table. The subsets table, whose
shares are within each parent population, keeps stability intervals.
