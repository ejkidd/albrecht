# Reference data

Public reference profiles used to build and test ALBRECHT. This branch holds data only; the package lives on `main`.

## monaco/

Sorted immune-cell RNA-seq from Monaco et al., Cell Reports 2019 (GEO GSE107011).

- `GSE107011_TPM.txt.gz`: the TPM table as distributed on GEO. 58,310 genes (Ensembl IDs with version) by
  127 libraries. Column names are `<donor>_<cell type>`, covering 29 sorted populations plus PBMC.
- `monaco_9type_symbol.csv.gz`: the same data collapsed to gene symbols and to nine whole-blood types (B, CD4T,
  CD8T, Treg, NK, Monocyte, DC, Neutrophil, Basophil). Each column is the median over donors of the sorted
  populations in that type, restricted to the 18,479 genes of the ALBRECHT gene panel. Values are on the TPM scale
  (columns sum to roughly one million). This is the matrix used to make the synthetic example on `main`.

Please cite the original study when using these files.
