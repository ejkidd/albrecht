# ALBRECHT

ALBRECHT estimates the leukocyte composition of whole-blood bulk RNA-seq: neutrophils, lymphocytes, monocytes,
eosinophils, basophils and their main subsets, as fractions of all leukocytes. Each sample is estimated from its own
expression, so a result does not change with the other samples in the file, and a single library works as well as a
cohort.

It can be used three ways:

- from the **command line** or from **Python**;
- by an AI assistant through an **MCP server** (Claude Desktop, Claude Code, Cursor and other MCP clients);
- through a small **agent harness** that lets models from Anthropic, OpenAI, Google or a local Ollama server answer
  questions by running ALBRECHT on your files.

## Install

Python 3.10 or newer.

```bash
pip install "albrecht @ git+https://github.com/ejkidd/albrecht"
```

For the MCP server and the agent harness, install the extras:

```bash
pip install "albrecht[agents] @ git+https://github.com/ejkidd/albrecht"
```

## Input

`albrecht run` and `albrecht.load()` read the output of common pipelines directly, from a file or from a folder
holding one output per library:

| Pipeline | What is read | Decisions made for you |
| --- | --- | --- |
| Salmon | `quant.sf`, `quant.genes.sf`, `aux_info/meta_info.json` | Transcripts summed to genes as `NumReads` (never TPM). Gene from GENCODE headers, or `--tx2gene` (table or GTF). Low mapping rate flagged. |
| kallisto | `abundance.tsv`, `run_info.json` | As Salmon, with `est_counts`. |
| STAR | `ReadsPerGene.out.tab`, `Log.final.out` | Strandedness inferred from the two stranded columns (≥80% on one strand is stranded; dUTP/TruSeq Stranded is `reverse`); unclear libraries use the unstranded column and are flagged. |
| featureCounts, htseq-count, RSEM | their standard outputs | Library names taken from the BAM names; `__` summary rows dropped; RSEM `expected_count`. |
| Cell Ranger | `filtered_feature_bc_matrix` (folder or `.h5`, `count` or `multi`) | Summed over called cells to a pseudobulk; antibody and CRISPR features dropped; raw matrices refused (empty droplets). Neutrophils are under-captured by droplet methods, which is reported. |
| nf-core/rnaseq | merged `gene_counts` tables | `gene_id` used, `gene_name` where HGNC has no match. |

Counts per million are computed over every feature before identifiers are mapped. Ensembl IDs (versioned, GENCODE
`_PAR_Y` included) and renamed symbols are mapped with a bundled HGNC table (downloaded 2026-12-08), and genes the
model knows under an older name are matched to it. `albrecht inspect` shows what was detected, the pipeline QC and
how identifiers were resolved; `run -o` writes the same to `input.json`.

A plain table works as before: genes as rows and samples as columns, as CSV or TSV (optionally gzipped). Row names are HGNC gene
symbols (`CD14`, `FCGR3B`, ...) or Ensembl gene IDs. Values are either raw read counts or counts per million
computed over all genes. Counts are detected when every value is an integer and converted to CPM; pass
`--units counts` or `--units cpm` to say which explicitly. TPM is not CPM, and `--units tpm` is refused with the
reason: give the counts it came from.

Genes the table lacks are filled with reference values. The number filled per sample is reported, and a large
number means the estimate rests on fewer genes than the model was trained with.

## Command line

```bash
albrecht run examples/whole_blood_counts.csv.gz -o results/
```

writes four files to `results/`:

| File | Contents |
| --- | --- |
| `leukocytes.csv` | Neutrophils, Lymphocytes, Monocytes, Eosinophils, Basophils and 22 subsets (T, CD4 T, CD8 T, NK, B, Treg, MAIT, gdT, CD14, CD16 and intermediate monocytes, naive and memory T and B cells, NK bright and dim, plasma cells, pDC, cDC), each as a fraction of all leukocytes. Each population is estimated separately, so a row does not sum to 1. |
| `lineages.csv` | Neutrophil, B, CD4T, CD8T, NK and Mono as fractions of all leukocytes. Rows sum to 1. |
| `subsets.csv` | Sixteen mononuclear subsets as fractions of mononuclear cells. Rows sum to 1. |
| `genes_filled.csv` | Model genes missing from each sample. |

Without `-o`, the leukocyte table is printed to standard output (`--table lineages` or `--table subsets` for the
others). `albrecht info` describes the populations and the input.

### Uncertainty

`albrecht run --intervals` adds `intervals.csv`: an estimate, standard deviation and 90% interval for every
population. Twenty populations get **prediction** intervals that include the error measured against held-out
truth (`albrecht/data/calibration.json`): neutrophils, lymphocytes and monocytes against differential counts in
four cohorts and whole-blood mass cytometry in COMBAT (pooled RMSE 0.096, 0.079, 0.024); eosinophils, basophils,
T, NK and B cells, pDC, plasma cells, four lineages, and the CD4 T, CD8 T, gamma-delta T, naive B, memory B and
CD16 monocyte fractions of leukocytes against COMBAT alone (127 libraries, mostly COVID-19 and
sepsis). Most of the error is an offset shared by a cohort. The remaining subsets get **stability** intervals
(resampling reads and marker genes), which leave out model error; the `interval` column says which.

### Immune states and sample checks

`run -o` also writes `states.csv` and `checks.csv` (`albrecht states` prints both). States are short published gene
sets (six-gene type I interferon score, IFN-gamma, neutrophil granule proteins, acute inflammation, plasmablast,
proliferation, platelet, erythroid), scored per library as mean z against the whole-blood training cohort: 0 is the
cohort average. Checks report globin, mitochondrial and ribosomal shares and the sex indicated by XIST and Y genes.

### Experimental modules

These run and are tested on simulated data. `docs/validation-experimental.md` reports how they did on public
data; none has been validated against measured composition.

- `albrecht comms`: ligand-receptor communication potential between lineages. Each library's expression is
  allocated to lineages by fraction × reference profile, then scored with CellPhoneDB v5.0.0 (downloaded on first
  use, checked by hash, not redistributed). Lineage profiles from Monaco et al. 2019 (GSE107011) are shipped.
- `albrecht spatial`: cell-type and leukocyte fractions per Visium spot, by a Poisson fit against a tissue
  reference that covers non-immune cells as well (`albrecht spatial-reference` builds one from labelled single-cell
  counts). `--neighbours 1` pools adjacent spots. On a public Visium breast cancer sample it separated immune from
  tumour regions with AUC 0.99.
- `albrecht tissue`: cell composition of bulk RNA-seq from 23 organs (Tabula Sapiens references, CC BY 4.0, shipped
  coarse and fine: `--organ lung` or `--organ lung_fine`). Output is the share of RNA per cell type; `--intervals`
  adds each type's held-out-donor error, measured on pseudobulk mixtures (real bulk will be worse).
- `albrecht mirna`: for whole-blood small RNA-seq, the share of miRNA signal from leukocytes, red cells, platelets
  and plasma (miR-Blood reference, GSE225872, shipped) and a myeloid:lymphoid index. Leukocyte fractions from miRNA
  proved unstable and need `--fractions`.

## Python

```python
import albrecht

counts = albrecht.read_expression("counts.csv")
cpm, units = albrecht.to_cpm(counts)
result = albrecht.deconvolve(cpm)

result.leukocytes["Neutrophils"]
result.lineages
result.subsets
result.genes_filled
```

`deconvolve` takes a pandas DataFrame of linear CPM (genes x samples) and returns the three tables above as
DataFrames.

## Use with an AI assistant (MCP)

`albrecht mcp` serves four tools over stdio: `inspect_expression` checks input (format, pipeline QC, units,
identifier mapping, how many of the model's genes it has), `deconvolve` runs ALBRECHT on it (optionally with
intervals), `immune_states` scores states and runs the sample checks, and `describe_model` explains the outputs. Files are
read from the machine the server runs on.

Claude Code:

```bash
claude mcp add albrecht -- albrecht mcp
```

Claude Desktop and other clients that take a JSON configuration:

```json
{
  "mcpServers": {
    "albrecht": { "command": "albrecht", "args": ["mcp"] }
  }
}
```

If `albrecht` is installed in a virtual environment, give the full path to its `albrecht` executable as the
command.

## Use with other AI providers

`albrecht ask` hands a question to a language model along with the same tools, runs the tools the model asks
for, and prints its answer. Tool calls are shown on standard error as they happen.

```bash
albrecht ask "What are the neutrophil fractions in examples/whole_blood_counts.csv.gz?"
albrecht ask --provider openai --model <model> "..."
albrecht ask --provider gemini --model <model> "..."
albrecht ask --provider ollama --model <model> "..."
```

| Provider | Credentials |
| --- | --- |
| `anthropic` (default, `claude-opus-5-5` unless `--model` is given) | `ant auth login`, or `ANTHROPIC_API_KEY` |
| `openai` | `OPENAI_API_KEY`. `--base-url` points it at any OpenAI-compatible server (vLLM, LM Studio, OpenRouter). |
| `ollama` | A local Ollama server at `http://localhost:11434`; pick a model that supports tool calling. |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |

The same loop is available from Python:

```python
from albrecht.agent import run

print(run("Summarise the lineages in counts.csv", provider="anthropic"))
```

To connect ALBRECHT to another framework, `albrecht.tools.TOOLS` holds each tool's name, description and JSON
schema, and `albrecht.tools.call(name, arguments)` runs one and returns its JSON result.

## How it works

Neutrophil, lymphocyte and monocyte fractions, and the eosinophil, basophil and subset fractions in the leukocyte
table, come from ridge regressions on log-scaled expression, trained on whole-blood RNA-seq cohorts with measured
cell composition. Every sample is scaled against reference statistics fixed at training time rather than against the
other samples in the file.

The lineage and subset tables combine three estimates: a robust non-negative fit of the neutrophil share against
sorted-cell and single-cell reference profiles, a robust fit of the mononuclear lineages against markers that are
stable between donors, and gradient-boosted regressors trained on simulated single-cell mixtures for the sixteen
subsets.

## Limitations

- The models were trained on whole blood. PBMC, sorted cells and other tissues are outside what they have seen.
- Eosinophil and basophil levels stay close to the training mean; differences between samples carry more
  information than the absolute level.
- The leukocyte table estimates each population separately, so its rows need not sum to 1.
- A subset near zero can come out slightly negative (a few thousandths).
- Subset results are reproducible to the last digit with scikit-learn 1.7, which the package requires.

## Development

```bash
pip install -e ".[dev]"
pytest
```

`examples/whole_blood_counts.csv.gz` holds six synthetic libraries made by mixing published sorted-cell profiles
(Monaco et al., GSE107011) in the proportions given in `examples/whole_blood_mixing_fractions.csv` and drawing
Poisson counts at 20 million reads.

## License

MIT. See [LICENSE](LICENSE).
