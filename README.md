# ALBRECHT

ALBRECHT estimates the leukocyte composition of whole-blood bulk RNA-seq: neutrophils, lymphocytes, monocytes,
eosinophils, basophils and their main subsets, as fractions of all leukocytes. By default each sample is estimated from its own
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

A table with genes as rows and samples as columns, as CSV or TSV (optionally gzipped). Row names are HGNC gene
symbols (`CD14`, `FCGR3B`, ...); Ensembl IDs are refused. Values are either raw read counts or counts per million
computed over all genes. Counts are detected when every value is an integer and converted to CPM; pass
`--units counts` or `--units cpm` to say which explicitly. TPM is not CPM.

Genes the table lacks are filled with reference values. The number filled per sample is reported, and a large
number means the estimate rests on fewer genes than the model was trained with.

## Command line

```bash
albrecht run examples/GSE253782_counts.csv.gz -o results/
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

## Batch mode

When the libraries in a file were sequenced and processed together as one cohort (at least 10 of them), batch mode
can rank samples within that cohort more closely:

```bash
albrecht run counts.csv --mode batch -o results/
```

```python
result = albrecht.deconvolve(cpm, mode="batch")
```

Batch mode changes only the Neutrophils, Lymphocytes and Monocytes columns of the leukocytes table. Every other
column, and the lineages and subsets tables, are the single-sample estimates. Unlike single-sample mode, its results
depend on which libraries are in the file: every gene is normalised within the cohort, and a ridge model is refitted
on the training cohorts each time it runs. The cohort's mean level is taken from the lineage engine run on the same
cohort; batch mode adds the variation between libraries around that level. On a desktop it took 25 s for 77
libraries and 36 s for 493.

The training data (about 210 MB) is not part of the package. On first use it is downloaded from this repository's
release page and checked against its SHA-256. Set `ALBRECHT_CACHE` to choose where it is kept (default
`~/.cache/albrecht`), or `ALBRECHT_BATCH_DATA` to the path of a copy you already have.

Held-out cohorts (neither was used in training), Pearson r with measured counts and mean absolute error:

| Cohort | Population | n | Single r | Single MAE | Batch r | Batch MAE |
| --- | --- | --- | --- | --- | --- | --- |
| GSE124400 (SRA SRP174638, recount3) | Neutrophils | 430 | 0.833 | 0.085 | 0.875 | 0.050 |
| GSE124400 (SRA SRP174638, recount3) | Lymphocytes | 430 | 0.821 | 0.068 | 0.861 | 0.053 |
| GSE253782 (example data) | Neutrophils | 73 | 0.884 | 0.055 | 0.881 | 0.136 |
| GSE253782 (example data) | Lymphocytes | 73 | 0.908 | 0.040 | 0.906 | 0.144 |
| GSE253782 (example data) | Monocytes | 73 | 0.859 | 0.011 | 0.856 | 0.029 |

In GSE253782 (cardiac surgery before and after bypass) the batch estimates rank samples as well as single-sample
mode but sit at a lower neutrophil level, because the cohort level comes from the lineage engine. Use batch mode for
the ranking within a cohort; for absolute fractions in an acute-illness cohort, compare with single-sample mode.
`python examples/score_GSE253782.py batch` reproduces the GSE253782 rows.

Batch-mode training cohorts, all public: GEO GSE279552 (Sound Life cohort, Allen Institute for Immunology; blood
counts from the Allen Institute for Immunology's Sound Life data release), GEO GSE158699 (COPDGene), GEO GSE115823,
SRA SRP429744, and GEO GSE324136 (ECLIPSE, Affymetrix whole blood, used for the monocyte model only). Please cite
these sources along with ALBRECHT when you use batch mode.

## Use with an AI assistant (MCP)

`albrecht mcp` serves three tools over stdio: `inspect_expression` checks a file (units, missing values, how many of
the model's genes it has), `deconvolve` runs ALBRECHT on it, and `describe_model` explains the outputs. Files are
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

`albrecht ask` hands a question to a language model along with the same three tools, runs the tools the model asks
for, and prints its answer. Tool calls are shown on standard error as they happen.

```bash
albrecht ask "What are the neutrophil fractions in examples/GSE253782_counts.csv.gz?"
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
- Batch mode needs at least 10 libraries from one cohort, and its results change if libraries are added or removed.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Example data

`examples/GSE253782_counts.csv.gz` holds whole-blood RNA-seq read counts for 77 libraries from GEO GSE253782
(Martin et al., Clinical & Translational Immunology 2024; cardiac surgery patients sampled before and after
cardiopulmonary bypass), taken from the ARCHS4 uniform pipeline with duplicate gene symbols summed.
`examples/GSE253782_flow_fractions.csv` gives neutrophils, lymphocytes and monocytes as fractions of leukocytes,
from the whole-blood flow cytometry counts in the GEO sample records (73 libraries have them). This cohort was not
used to train ALBRECHT.

```bash
python examples/score_GSE253782.py
```

prints, for each population, the Pearson correlation with flow cytometry and the mean and mean absolute error:

| Population | n | Pearson r | Mean absolute error | Mean error |
| --- | --- | --- | --- | --- |
| Neutrophils | 73 | 0.884 | 0.055 | 0.051 |
| Lymphocytes | 73 | 0.908 | 0.040 | -0.036 |
| Monocytes | 73 | 0.859 | 0.011 | -0.009 |

## License

MIT. See [LICENSE](LICENSE).
