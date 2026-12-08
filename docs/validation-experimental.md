# Checks of the experimental modules on public data

Run on 2026-12-08 with the data named below. Nothing here comes from the data the whole-blood models were trained on.

## Spatial: 10x Visium CytAssist FFPE human breast cancer (Janesick et al., Nat Commun 2023)

- Spots: `CytAssist_FFPE_Human_Breast_Cancer` (10x Genomics, Space Ranger 2.0), 4,992 spots under tissue.
- Reference: the matched Chromium Flex scFFPE-seq sample (GEO GSE243275, GSM7782698), labelled with the
  authors' `scFFPE-Seq` annotations from `GSE243275_Barcode_Cell_Type_Matrices.xlsx`, hybrid labels removed:
  17 cell types, built with `albrecht spatial-reference`.
- Truth: the authors' own spot annotations (the `Visium` sheet of the same workbook), which ALBRECHT never sees.
- Leukocytes = B, CD4+ T, CD8+ T, IRF7+ DCs, LAMP3+ DCs, macrophages 1 and 2, mast cells.

| Annotated region | Spots | Mean leukocyte fraction |
| --- | ---: | ---: |
| immune | 263 | 0.653 |
| stromal/endothelial/immune | 594 | 0.436 |
| stromal | 555 | 0.429 |
| myoepithelial/stromal/immune | 110 | 0.370 |
| stromal/endothelial | 1005 | 0.291 |
| mixed | 438 | 0.281 |
| mixed/invasive | 369 | 0.240 |
| DCIS #1 | 344 | 0.156 |
| DCIS #2 | 210 | 0.151 |
| invasive | 599 | 0.095 |

Leukocyte fraction separates spots annotated `immune` from tumour spots (invasive, DCIS) with ROC AUC 0.994
(0.986 with `--neighbours 1`). Adipocyte spots read 0.43: the scFFPE reference has no adipocytes and these spots
have few UMIs (median about 145 marker UMIs), so the fit has nothing better to give them. A reference must cover
the tissue's cell types.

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
