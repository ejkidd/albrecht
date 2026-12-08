"""Pipeline outputs built from the example libraries must give the same composition as the table they came from."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

import albrecht
from albrecht import cli, genes, tools
from albrecht.ingest import STAR_SPECIAL, discover, load, star_strandedness

LIBS = ["sample1", "sample2"]


@pytest.fixture(scope="session")
def example(counts):
    return counts[LIBS]


@pytest.fixture(scope="session")
def ensembl_ids(example):
    t = genes._table()
    sym2ens = {s: e for s, e in zip(t["symbol"], t["ensembl_gene_id"]) if e}
    return [sym2ens[g] + ".7" if g in sym2ens else g for g in example.index]


@pytest.fixture(scope="session")
def reference(tmp_path_factory, example):
    path = tmp_path_factory.mktemp("table") / "counts.csv"
    example.to_csv(path)
    return albrecht.deconvolve(load(path).cpm)


@pytest.fixture(scope="session")
def outputs(tmp_path_factory, example, ensembl_ids):
    root = tmp_path_factory.mktemp("pipelines")
    rng = np.random.default_rng(1)
    n = len(example)
    tx = [f"ENST{i:011d}" for i in range(2 * n)]
    pd.DataFrame({"tx": tx, "gene": ensembl_ids * 2}).to_csv(root / "tx2gene.tsv", sep="\t", index=False,
                                                              header=False)
    for lib in LIBS:
        c = example[lib].to_numpy(dtype=float)
        share = rng.uniform(0.2, 0.8, n)
        d = root / "salmon" / lib
        (d / "aux_info").mkdir(parents=True)
        pd.DataFrame({"Name": [t + ".3" for t in tx], "Length": 1500, "EffectiveLength": 1300.0, "TPM": 1.0,
                      "NumReads": np.r_[c * share, c * (1 - share)]}).to_csv(d / "quant.sf", sep="\t", index=False)
        (d / "aux_info" / "meta_info.json").write_text(json.dumps({"percent_mapped": 31.5}))
        # GENCODE headers kept whole
        g = root / "salmon_gencode" / lib
        g.mkdir(parents=True)
        names = [f"{t}.3|{e}|OTTHUMG|OTTHUMT|X-201|{s}|1500|protein_coding|"
                 for t, e, s in zip(tx[:n], ensembl_ids, example.index)]
        pd.DataFrame({"Name": names, "Length": 1500, "EffectiveLength": 1300.0, "TPM": 1.0,
                      "NumReads": c}).to_csv(g / "quant.sf", sep="\t", index=False)
        s = root / "star"
        s.mkdir(exist_ok=True)
        fwd = np.round(c * 0.03)
        tab = pd.DataFrame({0: list(STAR_SPECIAL) + ensembl_ids, 1: [10, 20, 30, 40] + list(c + fwd),
                            2: [10, 20, 30, 40] + list(fwd), 3: [10, 20, 30, 40] + list(c)})
        tab.astype({1: int, 2: int, 3: int}).to_csv(s / f"{lib}_ReadsPerGene.out.tab", sep="\t", header=False,
                                                    index=False)
        m = root / "cellranger" / lib / "outs" / "filtered_feature_bc_matrix"
        m.mkdir(parents=True)
        cells = 40
        M = rng.multinomial(c.astype(int), np.ones(cells) / cells)
        M = csr_matrix(np.vstack([M, np.full((1, cells), 500)]))
        with gzip.open(m / "matrix.mtx.gz", "wb") as fh:
            mmwrite(fh, M)
        pd.DataFrame({0: ensembl_ids + ["CD3"], 1: list(example.index) + ["CD3_ab"],
                      2: ["Gene Expression"] * n + ["Antibody Capture"]}).to_csv(
            m / "features.tsv.gz", sep="\t", header=False, index=False)
        pd.Series([f"C{i}-1" for i in range(cells)]).to_csv(m / "barcodes.tsv.gz", header=False, index=False)
        h = root / "htseq"
        h.mkdir(exist_ok=True)
        ht = pd.Series(list(c.astype(int)) + [5, 6], index=ensembl_ids + ["__no_feature", "__ambiguous"])
        ht.to_csv(h / f"{lib}.counts.txt", sep="\t", header=False)
        r = root / "rsem"
        r.mkdir(exist_ok=True)
        pd.DataFrame({"gene_id": ensembl_ids, "transcript_id(s)": "x", "length": 1000.0, "effective_length": 900.0,
                      "expected_count": c, "TPM": 1.0, "FPKM": 1.0}).to_csv(r / f"{lib}.genes.results", sep="\t",
                                                                           index=False)
        k = root / "kallisto" / lib
        k.mkdir(parents=True)
        pd.DataFrame({"target_id": names, "length": 1500, "eff_length": 1300.0, "est_counts": c,
                      "tpm": 1.0}).to_csv(k / "abundance.tsv", sep="\t", index=False)
    fc = example.copy()
    fc.index = pd.Index(ensembl_ids, name="Geneid")
    for i, col in enumerate(["Chr", "Start", "End", "Strand", "Length"]):
        fc.insert(i, col, 1)
    fc.columns = list(fc.columns[:5]) + [f"/data/{lib}.Aligned.sortedByCoord.out.bam" for lib in LIBS]
    with open(root / "featurecounts.txt", "w") as fh:
        fh.write('# Program:featureCounts v2.0.6; Command:"featureCounts"\n')
        fc.to_csv(fh, sep="\t")
    ens = example.copy()
    ens.index = ensembl_ids
    ens.to_csv(root / "ensembl.csv")
    return root


def _close(a, b, tol=1e-6):
    for name in ("leukocytes", "lineages", "subsets"):
        pd.testing.assert_frame_equal(a.tables()[name], b.tables()[name], atol=tol, check_names=False)


@pytest.mark.parametrize("sub", ["star", "featurecounts.txt", "ensembl.csv", "salmon_gencode", "cellranger", "rsem",
                                 "kallisto"])
def test_pipelines_match_the_table(outputs, reference, sub):
    _close(albrecht.deconvolve(load(outputs / sub).cpm), reference)


def test_salmon_with_tx2gene(outputs, reference):
    loaded = load(outputs / "salmon", tx2gene=outputs / "tx2gene.tsv")
    _close(albrecht.deconvolve(loaded.cpm), reference)
    assert loaded.qc["sample1"]["percent_mapped"] == 31.5
    assert any("mapped only" in n for n in loaded.notes)


def test_salmon_transcripts_need_a_gene_map(outputs):
    with pytest.raises(ValueError, match="transcript-to-gene"):
        load(outputs / "salmon")


def test_star_strandedness_is_inferred(outputs):
    loaded = load(outputs / "star")
    assert {q["column_used"] for q in loaded.qc.values()} == {"reverse"}
    tab = pd.read_csv(outputs / "star" / "sample1_ReadsPerGene.out.tab", sep="\t", header=None, index_col=0)
    assert star_strandedness(tab)[0] == "reverse"
    swapped = tab[[1, 3, 2]]
    assert star_strandedness(swapped)[0] == "forward"
    even = tab[[1, 3, 3]]
    assert star_strandedness(even)[0] == "unstranded"


def test_star_wrong_strand_is_flagged(outputs):
    loaded = load(outputs / "star", strandedness="forward")
    assert any("look reverse" in n for n in loaded.notes)


def test_cellranger_drops_antibodies_and_warns(outputs):
    loaded = load(outputs / "cellranger")
    assert loaded.qc["sample1"]["non_gene_expression_features_dropped"] == 1
    assert loaded.qc["sample1"]["cells"] == 40
    assert any("neutrophils poorly" in n for n in loaded.notes)


def test_cellranger_raw_is_refused(tmp_path):
    d = tmp_path / "s" / "outs" / "raw_feature_bc_matrix"
    d.mkdir(parents=True)
    (d / "matrix.mtx.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="empty droplets"):
        load(d)


def test_featurecounts_names_come_from_bams(outputs):
    assert list(load(outputs / "featurecounts.txt").cpm.columns) == LIBS


def test_mixed_folder_needs_a_format(outputs):
    with pytest.raises(ValueError, match="several pipelines"):
        discover(outputs)
    assert discover(outputs, "star")[0] == "star"


def test_tpm_is_refused_with_a_reason(outputs, tmp_path, example):
    p = tmp_path / "tpm.csv"
    (example / example.sum() * 1e6).to_csv(p)
    with pytest.raises(ValueError, match="TPM is not CPM"):
        load(p, units="tpm")


def test_symbol_rules():
    assert genes.current_symbol("ENSG00000141510.17") == "TP53"
    assert genes.current_symbol("CTGF") == "CCN2"
    assert genes.current_symbol("ENSG00000002586.20_PAR_Y") == "CD99"
    assert genes.current_symbol("not_a_gene") == "not_a_gene"


def test_model_labels_are_kept():
    df = pd.DataFrame({"s": [1.0, 2.0]}, index=["CTGF", "TP53"])
    out, _ = genes.to_symbols(df, keep=frozenset({"CTGF"}))
    assert list(out.index) == ["CTGF", "TP53"]


def test_cli_and_tools_read_pipelines(outputs, tmp_path):
    assert cli.main(["run", str(outputs / "star"), "-o", str(tmp_path)]) == 0
    info = json.loads((tmp_path / "input.json").read_text())
    assert info["format"] == "star"
    text, is_error = tools.call("inspect_expression", {"path": str(outputs / "salmon"), "format": "salmon",
                                                       "tx2gene": str(outputs / "tx2gene.tsv")})
    assert not is_error and json.loads(text)["input"]["format"] == "salmon"


def test_htseq_files(outputs, reference):
    files = sorted((outputs / "htseq").glob("*.txt"))
    loaded = load(files)
    assert list(loaded.cpm.columns) == LIBS
    _close(albrecht.deconvolve(loaded.cpm), reference)


def test_cellranger_h5(outputs, tmp_path):
    h5py = pytest.importorskip("h5py")
    from scipy.io import mmread
    from scipy.sparse import csc_matrix

    d = outputs / "cellranger" / "sample1" / "outs" / "filtered_feature_bc_matrix"
    with gzip.open(d / "matrix.mtx.gz") as fh:
        M = csc_matrix(mmread(fh))
    f = pd.read_csv(d / "features.tsv.gz", sep="\t", header=None)
    out = tmp_path / "sample1" / "outs"
    out.mkdir(parents=True)
    with h5py.File(out / "filtered_feature_bc_matrix.h5", "w") as h:
        g = h.create_group("matrix")
        g["shape"], g["data"], g["indices"], g["indptr"] = np.array(M.shape), M.data, M.indices, M.indptr
        for key, col in (("id", 0), ("name", 1), ("feature_type", 2)):
            g[f"features/{key}"] = f[col].astype(bytes).to_numpy()
    pd.testing.assert_series_equal(load(tmp_path).cpm["sample1"], load(d).cpm["sample1"])
