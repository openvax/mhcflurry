# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tempfile
import os

import pandas
from mhcflurry import parallelism, pytorch_sizing
import pytest
from numpy.testing import assert_array_less

import mhcflurry.cli.predict_scan_command as predict_scan_command

from . import data_path

from .testing_utils import cleanup, startup

@pytest.fixture(autouse=True, scope="module")
def setup_module():
    startup()
    yield
    cleanup()



FLANK_COLUMNS = ["n_flank", "c_flank"]


def read_output_csv(filename):
    """
    Read a predict-scan output CSV with every cell kept as written.

    A peptide at either end of its source sequence has an empty flank, and a
    flank such as ``NA`` is a residue string, so missing-value detection is
    off: pandas 3.1 turns an empty cell into NaN before ``converters`` run.
    pandas writes a missing value as an empty cell, which
    ``assert_no_missing_values`` checks for outside the flank columns.

    Parameters
    ----------
    filename : str
        Path of the CSV written by ``mhcflurry-predict-scan --out``.

    Returns
    -------
    pandas.DataFrame
    """
    return pandas.read_csv(filename, keep_default_na=False)


def assert_no_missing_values(result):
    """
    Assert that every cell outside the flank columns is populated.

    Parameters
    ----------
    result : pandas.DataFrame
        Output read with ``read_output_csv``.

    Raises
    ------
    AssertionError
        If a non-flank cell is empty.
    """
    others = result.drop(columns=FLANK_COLUMNS)
    empty = others.astype(str) == ""
    assert not empty.any().any(), list(others.columns[empty.any()])


def test_fasta():
    args = [
        data_path("example.fasta"),
        "--alleles",
        "HLA-A*02:01,HLA-A*03:01,HLA-B*57:01,HLA-B*45:01,HLA-C*02:03,HLA-C*07:02",
    ]
    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        full_args = args + ["--out", fd_out.name]
        print("Running with args: %s" % full_args)
        predict_scan_command.run(full_args)
        result = read_output_csv(fd_out.name)
        print(result)
        assert_no_missing_values(result)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert (
        result.best_allele.nunique() ==
        6), str(list(result.best_allele.unique()))
    assert result.sequence_name.nunique() == 3
    assert_array_less(result.affinity_percentile, 2.0)
    # Peptides ending at a sequence's C-terminus have no C-terminal flank;
    # the empty string must survive the CSV round trip (#510).
    assert (result.c_flank == "").any()


def test_fasta_50nm():
    args = [
        data_path("example.fasta"),
        "--alleles",
        "HLA-A*02:01,HLA-A*03:01,HLA-B*57:01,HLA-B*45:01,HLA-C*02:02,HLA-C*07:02",
        "--threshold-affinity", "50",
    ]
    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        full_args = args + ["--out", fd_out.name]
        print("Running with args: %s" % full_args)
        predict_scan_command.run(full_args)
        result = read_output_csv(fd_out.name)
        print(result)
        assert_no_missing_values(result)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert len(result) > 0
    assert_array_less(result.affinity, 50.0001)


def test_fasta_percentile():
    args = [
        data_path("example.fasta"),
        "--alleles",
        "HLA-A*02:01,HLA-A*03:01,HLA-B*57:01,HLA-B*45:01,HLA-C*02:02,HLA-C*07:02",
        "--threshold-affinity-percentile", "5.0",
    ]
    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        full_args = args + ["--out", fd_out.name]
        print("Running with args: %s" % full_args)
        predict_scan_command.run(full_args)
        result = read_output_csv(fd_out.name)
        print(result)
        assert_no_missing_values(result)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert len(result) > 0
    assert_array_less(result.affinity_percentile, 5.0001)


def test_commandline_sequences():
    args = [
        "--sequences", "ASDFGHKL", "QWERTYIPCVNM",
        "--alleles", "HLA-A0201;HLA-A0301", "H-2-Kb",
        "--peptide-lengths", "8",
        "--results-all",
    ]

    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        full_args = args + ["--out", fd_out.name]
        print("Running with args: %s" % full_args)
        predict_scan_command.run(full_args)
        result = read_output_csv(fd_out.name)
        print(result)
    finally:
        for delete in deletes:
            os.unlink(delete)

    print(result)

    assert result.sequence_name.nunique() == 2
    assert result.best_allele.nunique() == 3
    assert result.sample_name.nunique() == 2
    assert (result.peptide == "ASDFGHKL").sum() == 2
    assert (result.peptide != "ASDFGHKL").sum() == 10


def test_no_affinity_percentile_does_not_crash_with_default_threshold():
    """Regression: default-threshold path filters by affinity_percentile,
    but --no-affinity-percentile leaves that column out, so the filter
    used to KeyError. We now skip filters whose column is missing."""
    args = [
        "--sequences", "ASDFGHKL", "QWERTYIPCVNM",
        "--alleles", "HLA-A0201,HLA-A0301",
        "--peptide-lengths", "8",
        "--no-affinity-percentile",
    ]
    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        full_args = args + ["--out", fd_out.name]
        predict_scan_command.run(full_args)
        result = read_output_csv(fd_out.name)
    finally:
        for delete in deletes:
            os.unlink(delete)
    assert "affinity_percentile" not in result.columns
    assert len(result) > 0


def test_empty_input_csv_does_not_crash():
    """Regression: empty input used to produce a schema-less DataFrame,
    then any threshold filter on a missing column raised AttributeError.
    We now seed the empty result with the expected schema."""
    deletes = []
    try:
        fd_in = tempfile.NamedTemporaryFile(
            delete=False, suffix=".csv", mode="w")
        fd_in.write("sequence\n")
        fd_in.close()
        deletes.append(fd_in.name)
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        args = [
            fd_in.name,
            "--alleles", "HLA-A0201",
            "--peptide-lengths", "8",
            "--out", fd_out.name,
        ]
        predict_scan_command.run(args)
        result = read_output_csv(fd_out.name)
    finally:
        for delete in deletes:
            os.unlink(delete)
    assert len(result) == 0


def test_empty_and_populated_schemas_match():
    """Empty-input fast-path must emit the same column set as the
    populated path. If the predictor's output schema gains a column,
    we want CI to flag the empty path before users see drift."""
    common = [
        "--alleles", "HLA-A0201",
        "--peptide-lengths", "9",
        "--results-all",
    ]
    deletes = []
    try:
        # Empty input.
        empty_in = tempfile.NamedTemporaryFile(
            delete=False, suffix=".csv", mode="w")
        empty_in.write("sequence\n")
        empty_in.close()
        empty_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.extend([empty_in.name, empty_out.name])
        predict_scan_command.run(
            [empty_in.name, "--out", empty_out.name] + common)
        empty_df = read_output_csv(empty_out.name)

        # Populated input.
        full_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(full_out.name)
        predict_scan_command.run(
            ["--sequences", "MKVAVLAVALLVCLLI", "--out", full_out.name]
            + common)
        full_df = read_output_csv(full_out.name)
    finally:
        for d in deletes:
            os.unlink(d)

    assert len(empty_df) == 0
    assert len(full_df) > 0
    assert list(empty_df.columns) == list(full_df.columns), (
        f"empty schema {list(empty_df.columns)} "
        f"!= populated schema {list(full_df.columns)}")


def test_parallel_path_does_not_load_predictor_before_pool(monkeypatch):
    """Parallel pools must be created before PyTorch predictor state loads."""
    captured = {}

    class FakePool:
        def __init__(self):
            self.closed = False
            self.joined = False

        def imap_unordered(self, fn, work_items, chunksize=1):
            del fn, chunksize
            return [
                predict_scan_command.ChunkResult(
                    chunk_num=item["chunk_num"],
                    predictions=pandas.DataFrame({
                        "sequence_name": ["sequence_0"],
                        "pos": [0],
                        "peptide": ["ASDFGHKL"],
                        "sample_name": ["genotype_00"],
                        "presentation_score": [0.5],
                    }),
                    comparison_quantity="presentation_score",
                )
                for item in work_items
            ]

        def close(self):
            self.closed = True

        def join(self):
            self.joined = True

    def fail_parent_predictor_load(models_dir):
        raise AssertionError(
            "parallel scan should not load predictor in parent")

    def fake_worker_pool(
            args,
            workload_name,
            workload_hints,
            start_method=None):
        del workload_name
        captured["workload_hints"] = dict(workload_hints)
        assert start_method == "spawn"
        args.num_jobs = 2
        args.max_workers_per_gpu = 1
        return FakePool()

    monkeypatch.setattr(
        predict_scan_command,
        "_load_predictor_for_command",
        fail_parent_predictor_load)
    monkeypatch.setattr(
        parallelism,
        "worker_pool_with_gpu_assignments_from_args",
        fake_worker_pool)
    monkeypatch.setattr(
        pytorch_sizing,
        "default_prediction_batch_is_auto",
        lambda: False,
    )

    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        predict_scan_command.run([
            "--sequences", "ASDFGHKL",
            "--alleles", "HLA-A0201",
            "--peptide-lengths", "8",
            "--results-all",
            "--num-jobs", "2",
            "--backend", "cpu",
            "--out", fd_out.name,
        ])
        result = read_output_csv(fd_out.name)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert result.peptide.tolist() == ["ASDFGHKL"]
    assert captured["workload_hints"]["elastic_batch"] is False


def test_parallel_affinity_only_output_globally_sorted(monkeypatch):
    """Parallel affinity-only output must be sorted strongest-first globally."""
    class FakePool:
        def imap_unordered(self, fn, work_items, chunksize=1):
            del fn, work_items, chunksize
            return [
                predict_scan_command.ChunkResult(
                    chunk_num=1,
                    predictions=pandas.DataFrame({
                        "sequence_name": ["sequence_1"],
                        "pos": [0],
                        "peptide": ["BEST"],
                        "sample_name": ["genotype_00"],
                        "best_allele": ["HLA-A*02:01"],
                        "affinity": [10.0],
                    }),
                    comparison_quantity="affinity",
                ),
                predict_scan_command.ChunkResult(
                    chunk_num=0,
                    predictions=pandas.DataFrame({
                        "sequence_name": ["sequence_0"],
                        "pos": [0],
                        "peptide": ["WORST"],
                        "sample_name": ["genotype_00"],
                        "best_allele": ["HLA-A*02:01"],
                        "affinity": [500.0],
                    }),
                    comparison_quantity="affinity",
                ),
            ]

        def close(self):
            pass

        def join(self):
            pass

    def fail_parent_predictor_load(models_dir):
        raise AssertionError(
            "parallel scan should not load predictor in parent")

    def fake_worker_pool(
            args,
            workload_name,
            workload_hints,
            start_method=None):
        del workload_name, workload_hints
        assert start_method == "spawn"
        args.num_jobs = 2
        args.max_workers_per_gpu = 1
        return FakePool()

    monkeypatch.setattr(
        predict_scan_command,
        "_load_predictor_for_command",
        fail_parent_predictor_load)
    monkeypatch.setattr(
        parallelism,
        "worker_pool_with_gpu_assignments_from_args",
        fake_worker_pool)

    deletes = []
    try:
        fd_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_out.name)
        predict_scan_command.run([
            "--sequences", "AAAAAAAA", "CCCCCCCC",
            "--alleles", "HLA-A0201",
            "--peptide-lengths", "8",
            "--results-all",
            "--num-jobs", "2",
            "--backend", "cpu",
            "--out", fd_out.name,
        ])
        result = read_output_csv(fd_out.name)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert result.peptide.tolist() == ["BEST", "WORST"]
    assert result.affinity.tolist() == [10.0, 500.0]


@pytest.mark.slow
@pytest.mark.integration
def test_parallel_output_globally_sorted():
    """Regression: parallel scan used to concat per-chunk sorted outputs
    without re-sorting globally, so output ranking diverged from serial.
    We now re-sort by presentation_score after concat to match serial."""
    seqs = [
        "ASDFGHKLPLPLPLPL",
        "QWERTYIPCVNMLLLM",
        "MKVAVLAVALLVCLLI",
        "GVRDDQYRSPVDPAPL",
    ]
    alleles = "HLA-A0201,HLA-A0301"
    common = [
        "--sequences"] + seqs + [
        "--alleles", alleles,
        "--peptide-lengths", "9",
        "--results-all",
    ]
    deletes = []
    try:
        fd_serial = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_serial.name)
        predict_scan_command.run(common + ["--out", fd_serial.name])
        serial_df = read_output_csv(fd_serial.name)

        fd_parallel = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.append(fd_parallel.name)
        predict_scan_command.run(common + [
            "--num-jobs", "2", "--backend", "cpu",
            "--out", fd_parallel.name])
        parallel_df = read_output_csv(fd_parallel.name)
    finally:
        for delete in deletes:
            os.unlink(delete)

    assert len(serial_df) == len(parallel_df)
    # Both should be sorted descending by presentation_score globally.
    score_col = "presentation_score"
    if score_col in serial_df.columns:
        serial_scores = serial_df[score_col].values
        parallel_scores = parallel_df[score_col].values
        assert (serial_scores[:-1] >= serial_scores[1:]).all(), (
            "serial output not globally sorted")
        assert (parallel_scores[:-1] >= parallel_scores[1:]).all(), (
            "parallel output not globally sorted")


@pytest.mark.slow
@pytest.mark.integration
def test_parallel_output_tie_break_is_deterministic():
    """Parallel output sorts ties by ``peptide`` ascending, so two runs
    with the same input produce identical row order even when several
    peptides share the same presentation_score."""
    seqs = ["ASDFGHKLPLPLPLPL", "QWERTYIPCVNMLLLM",
            "MKVAVLAVALLVCLLI", "GVRDDQYRSPVDPAPL"]
    common = [
        "--sequences"] + seqs + [
        "--alleles", "HLA-A0201,HLA-A0301",
        "--peptide-lengths", "9",
        "--results-all",
        "--num-jobs", "2", "--backend", "cpu",
    ]
    deletes = []
    try:
        out_a = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        out_b = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        deletes.extend([out_a.name, out_b.name])
        predict_scan_command.run(common + ["--out", out_a.name])
        predict_scan_command.run(common + ["--out", out_b.name])
        df_a = read_output_csv(out_a.name)
        df_b = read_output_csv(out_b.name)
    finally:
        for d in deletes:
            os.unlink(d)

    assert df_a["peptide"].tolist() == df_b["peptide"].tolist(), (
        "parallel output row order differs between runs")
    if "presentation_score" in df_a.columns:
        score = df_a["presentation_score"].values
        peptide = df_a["peptide"].values
        # On ties, peptide must be ascending.
        for i in range(len(score) - 1):
            if score[i] == score[i + 1]:
                assert peptide[i] <= peptide[i + 1], (
                    f"tie not sorted by peptide at row {i}: "
                    f"{peptide[i]!r} > {peptide[i + 1]!r}")


def test_stdout_contains_only_parseable_csv(capsys):
    import io

    predict_scan_command.run([
        "--sequences", "MGYINVFAFPFTIYSLLLCRMNSRNYIAQVDVVNFNLT",
        "--alleles", "HLA-A*02:01", "--threshold-affinity", "50000"])
    output = capsys.readouterr()
    frame = pandas.read_csv(io.StringIO(output.out))
    assert len(frame) > 0
    assert frame.affinity.notna().all()
    assert "Predicting" not in output.out
    assert "Predicting affinities." in output.err


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_chunk_size_fasta_matches_unchunked(tmp_path, chunk_size):
    """Streaming --chunk-size on FASTA must match unchunked rows & values (#175)."""
    unchunked_out = tmp_path / "unchunked.csv"
    chunked_out = tmp_path / f"chunked_{chunk_size}.csv"
    common = [
        data_path("example.fasta"),
        "--alleles",
        "HLA-A*02:01,HLA-A*03:01,HLA-B*57:01",
        "--peptide-lengths", "9",
        "--threshold-affinity-percentile", "5.0",
    ]
    predict_scan_command.run(common + ["--out", str(unchunked_out)])
    predict_scan_command.run(
        common + ["--chunk-size", str(chunk_size), "--out", str(chunked_out)])

    unchunked = read_output_csv(str(unchunked_out))
    chunked = read_output_csv(str(chunked_out))
    assert list(chunked.columns) == list(unchunked.columns)
    assert len(chunked) == len(unchunked) > 0

    key_cols = ["sequence_name", "pos", "peptide", "sample_name"]
    unchunked_sorted = unchunked.sort_values(key_cols).reset_index(drop=True)
    chunked_sorted = chunked.sort_values(key_cols).reset_index(drop=True)
    pandas.testing.assert_frame_equal(chunked_sorted, unchunked_sorted)


def test_chunk_size_csv_and_sequences_and_empty_chunks(tmp_path):
    """Test --chunk-size on CSV (with/without IDs), --sequences, and 0-hit chunks."""
    seqs = [
        "MGYINVFAFPFTIYSLLLCRMNSRNYIAQVDVVNFNLT",
        "ASDFGHKLPLPLPLPL",
        "QWERTYIPCVNMLLLM",
    ]
    csv_in = tmp_path / "input.csv"
    pandas.DataFrame({"sequence": seqs}).to_csv(csv_in, index=False)

    # CSV without sequence_id column: generated sequence_0/1/2 IDs must match.
    out_unchunked = tmp_path / "csv_unchunked.csv"
    out_chunked = tmp_path / "csv_chunked.csv"
    common_csv = [
        str(csv_in),
        "--alleles", "HLA-A*02:01",
        "--peptide-lengths", "9",
        "--results-all",
    ]
    predict_scan_command.run(common_csv + ["--out", str(out_unchunked)])
    predict_scan_command.run(
        common_csv + ["--chunk-size", "2", "--out", str(out_chunked)])
    key_cols = ["sequence_name", "pos", "peptide", "sample_name"]
    pandas.testing.assert_frame_equal(
        read_output_csv(str(out_chunked)).sort_values(key_cols).reset_index(drop=True),
        read_output_csv(str(out_unchunked)).sort_values(key_cols).reset_index(drop=True),
    )

    # --sequences with --chunk-size 1
    out_seq_unchunked = tmp_path / "seq_unchunked.csv"
    out_seq_chunked = tmp_path / "seq_chunked.csv"
    common_seq = [
        "--sequences", *seqs,
        "--alleles", "HLA-A*02:01",
        "--peptide-lengths", "9",
        "--results-all",
    ]
    predict_scan_command.run(common_seq + ["--out", str(out_seq_unchunked)])
    predict_scan_command.run(
        common_seq + ["--chunk-size", "1", "--out", str(out_seq_chunked)])
    pandas.testing.assert_frame_equal(
        read_output_csv(str(out_seq_chunked)).sort_values(key_cols).reset_index(drop=True),
        read_output_csv(str(out_seq_unchunked)).sort_values(key_cols).reset_index(drop=True),
    )

    # All chunks filtered out by an impossible threshold must still write header.
    out_filtered = tmp_path / "filtered_empty.csv"
    predict_scan_command.run([
        "--sequences", *seqs,
        "--alleles", "HLA-A*02:01",
        "--peptide-lengths", "9",
        "--threshold-affinity", "0.0001",
        "--chunk-size", "1",
        "--out", str(out_filtered),
    ])
    filtered_df = read_output_csv(str(out_filtered))
    assert len(filtered_df) == 0
    assert list(filtered_df.columns) == list(read_output_csv(str(out_seq_unchunked)).columns)

    # Empty CSV input with --chunk-size must emit matching schema without crashing.
    empty_in = tmp_path / "empty.csv"
    empty_in.write_text("sequence\n")
    out_empty = tmp_path / "empty_out.csv"
    predict_scan_command.run([
        str(empty_in),
        "--alleles", "HLA-A*02:01",
        "--peptide-lengths", "9",
        "--chunk-size", "2",
        "--out", str(out_empty),
    ])
    empty_df = read_output_csv(str(out_empty))
    assert len(empty_df) == 0
    assert list(empty_df.columns) == list(read_output_csv(str(out_seq_unchunked)).columns)

    # Non-positive --chunk-size is rejected by argparse.
    with pytest.raises(SystemExit) as exc:
        predict_scan_command.parser.parse_args(["--chunk-size", "0", "--sequences", "SIINFEKL"])
    assert exc.value.code == 2


@pytest.mark.parametrize("chunk", [None, 1, 2])
@pytest.mark.parametrize("file_format", ["csv", "fa"])
def test_repeated_sequence_ids(tmp_path, chunk, file_format):
    source = tmp_path / ("input." + file_format)
    if file_format == "csv":
        source.write_text("sequence_id,sequence\nrep,AAAAAAAA\nrep,CCCCCCCC\n")
    else:
        source.write_text(">rep\nAAAAAAAA\n>rep\nCCCCCCCC\n")
    out = tmp_path / "scan.csv"
    args = [str(source), "--results-all", "--peptide-lengths", "8", "--out", str(out)]
    if chunk:
        args.extend(["--chunk-size", str(chunk)])
    predict_scan_command.run(args)
    result = read_output_csv(out)
    assert result.sequence_name.tolist() == ["rep", "rep"]
    assert sorted(result.peptide) == ["AAAAAAAA", "CCCCCCCC"]


@pytest.mark.parametrize("suffix", [".gz", ".bz2"])
def test_chunked_scan_compresses_csv(tmp_path, suffix):
    out = tmp_path / ("scan.csv" + suffix)
    predict_scan_command.run([
        "--sequences", "AAAAAAAA", "CCCCCCCC", "--results-all",
        "--peptide-lengths", "8", "--chunk-size", "1", "--out", str(out),
    ])
    assert read_output_csv(out).peptide.tolist() == ["AAAAAAAA", "CCCCCCCC"]
