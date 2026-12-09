"""Tests for the generic integration toolkit on a tiny synthetic dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import pytest

from ihds_balance import __version__
from ihds_balance.integration import (
    PARQUET_OPTIONS,
    TEXT_TYPE_CANDIDATES,
    IntegrationError,
    ReleaseStaging,
    check_column_names,
    check_keys,
    check_signals,
    check_text_table,
    column_dictionary,
    fingerprint,
    inventory,
    is_snake_case,
    opt_bool,
    opt_float,
    opt_int,
    opt_str,
    provenance,
    read_headers,
    read_tsv_records,
    rename_table,
    require,
    sha256_file,
    source_manifest,
    sql_identifier,
    sql_list,
    sql_literal,
    sql_struct,
    to_snake_case,
    validate_release,
    write_manifest,
    write_parquet,
)

HEADER = "Time[s]\tFx[N]\tCOPx[cm]"


def make_dataset(root: Path, *, trials=("T01", "T02", "T03"), n=5, fs=10, extra_files=()) -> Path:
    """Write a metadata file and one tab-separated signal file per trial."""
    root.mkdir(parents=True, exist_ok=True)
    meta = ["Trial\tSubject\tVision\tIllness"]
    for i, trial in enumerate(trials):
        meta.append(f"{trial}\t{i // 2 + 1}\t{'Open' if i % 2 else 'Closed'}\t{'Yes' if i else 'No'}")
        rows = [HEADER] + [f"{(j + 1) / fs:.3f}\t{i + j * 0.5:.6f}\t{-j / 3:.6f}" for j in range(n)]
        (root / f"{trial}.txt").write_text("\n".join(rows) + "\n")
    (root / "info.txt").write_text("\n".join(meta) + "\n")
    for name in extra_files:
        (root / name).write_text("x")
    return root


def load(con, root: Path, inv) -> None:
    con.execute(
        "CREATE OR REPLACE TABLE trials AS SELECT * FROM read_csv(?, delim='\t', header=true, "
        f"sample_size=-1, auto_type_candidates={list(TEXT_TYPE_CANDIDATES)})",
        [str(root / "info.txt")],
    )
    columns = sql_struct({"Time[s]": "DOUBLE", "Fx[N]": "DOUBLE", "COPx[cm]": "DOUBLE"})
    con.execute(
        "CREATE OR REPLACE TABLE signals AS SELECT parse_filename(filename, true) AS Trial, "
        f"* EXCLUDE (filename) FROM read_csv({sql_list(inv.paths(inv.data))}, delim='\t', "
        f"header=true, columns={columns}, filename=true)"
    )


@pytest.fixture
def con():
    with duckdb.connect() as connection:
        yield connection


def test_sql_quoting():
    assert sql_literal("it's") == "'it''s'"
    assert sql_identifier('a"b') == '"a""b"'
    assert sql_list(["a", "b"]) == "['a', 'b']"
    assert sql_struct({"k": "v"}) == "{'k': 'v'}"


def test_inventory_classifies_files(tmp_path):
    root = make_dataset(tmp_path, extra_files=("info.xlsx", "notes.pdf"))
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt", ignored={"info.xlsx": "copy"})
    assert inv.data == ("T01.txt", "T02.txt", "T03.txt")
    assert inv.metadata == ("info.txt",)
    assert inv.ignored == {"info.xlsx": "copy"}
    assert inv.unrecognized == ("notes.pdf",)
    assert [c.ok for c in inv.checks()] == [True, True, False]


def test_inventory_reports_missing_metadata(tmp_path):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt", "subjects.txt"], data_pattern=r"T\d{2}\.txt")
    assert inv.missing_metadata == ("subjects.txt",)
    assert not inv.checks()[0].ok


def test_manifest_hashes_match_hashlib(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    table = source_manifest(con, inv)
    rows = con.sql(f"SELECT file, role, bytes, sha256 FROM {table} ORDER BY file").fetchall()
    assert [r[0] for r in rows] == ["T01.txt", "T02.txt", "T03.txt", "info.txt"]
    for file, role, size, digest in rows:
        data = (root / file).read_bytes()
        assert role == ("metadata" if file == "info.txt" else "data")
        assert size == len(data)
        assert digest == hashlib.sha256(data).hexdigest()


def test_read_headers_groups_files(tmp_path):
    root = make_dataset(tmp_path)
    (root / "T03.txt").write_text("Time\tFx\tCOPx\n0.1\t0\t0\n")
    headers = read_headers(root / f"T0{i}.txt" for i in (1, 2, 3))
    assert headers == {HEADER: ["T01.txt", "T02.txt"], "Time\tFx\tCOPx": ["T03.txt"]}


def test_text_types_are_kept_as_text(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    types = dict(con.sql("DESCRIBE trials").fetchall()[i][:2] for i in range(4))
    assert types == {"Trial": "VARCHAR", "Subject": "BIGINT", "Vision": "VARCHAR", "Illness": "VARCHAR"}


def test_text_table_check_detects_one_ulp(tmp_path, con):
    root = make_dataset(tmp_path)
    with (root / "info.txt").open("a") as f:
        f.write("T04\t2\t\t\n")  # empty fields must read as NULL
    con.execute(
        "CREATE TABLE trials AS SELECT * REPLACE (Subject::DOUBLE / 3 AS Subject) FROM read_csv(?, "
        f"delim='\t', header=true, sample_size=-1, auto_type_candidates={list(TEXT_TYPE_CANDIDATES)})",
        [str(root / "info.txt")],
    )
    # Store the exact text of Subject / 3, so the table is a faithful parse of the file.
    lines = (root / "info.txt").read_text().splitlines()
    rows = [lines[0]] + [
        "\t".join([c[0], repr(int(c[1]) / 3), *c[2:]]) for c in (line.split("\t") for line in lines[1:])
    ]
    (root / "info.txt").write_text("\n".join(rows) + "\n")
    require(check_text_table(con, "trials", root / "info.txt"))
    con.execute("UPDATE trials SET Subject = nextafter(Subject, 10) WHERE Trial = 'T02'")
    failed = [c for c in check_text_table(con, "trials", root / "info.txt") if not c.ok]
    assert [(c.name, c.observed) for c in failed] == [("info.txt: every value equals its source text", "Subject: 1")]


def test_clean_dataset_passes_all_checks(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    checks = check_keys(con, "trials", "signals", "Trial") + check_signals(
        con, "signals", key="Trial", time="Time[s]", sampling_rate=10, samples_per_key=5, start_time=0.1
    )
    require(checks)


def test_key_mismatch_is_reported(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    con.execute("DELETE FROM signals WHERE Trial = 'T02'")
    con.execute("INSERT INTO trials SELECT * REPLACE ('T01' AS Trial) FROM trials WHERE Trial = 'T03'")
    failed = {c.name: c.observed for c in check_keys(con, "trials", "signals", "Trial") if not c.ok}
    assert failed == {
        "Trial is unique in the metadata": "3",
        "distinct Trial counts match": "2",
        "every Trial in the metadata has signals": "1",
    }


def test_irregular_sampling_and_bad_values_are_reported(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    con.execute("""UPDATE signals SET "Time[s]" = 0.45 WHERE Trial = 'T01' AND "Time[s]" = 0.5""")
    con.execute("""UPDATE signals SET "Fx[N]" = NULL WHERE Trial = 'T02' AND "Time[s]" = 0.1""")
    con.execute("""UPDATE signals SET "COPx[cm]" = 'nan'::DOUBLE WHERE Trial = 'T03' AND "Time[s]" = 0.2""")
    con.execute("""DELETE FROM signals WHERE Trial = 'T03' AND "Time[s]" = 0.1""")
    checks = check_signals(
        con, "signals", key="Trial", time="Time[s]", sampling_rate=10, samples_per_key=5, start_time=0.1
    )
    failed = {c.name for c in checks if not c.ok}
    assert failed == {
        "no missing values",
        "no NaN or infinite values",
        "constant sampling at 10 Hz",
        "samples per Trial",
        "first Time[s] of every Trial",
    }


def test_fingerprint_ignores_row_order_but_not_values(con):
    a = "(SELECT * FROM (VALUES (1, 'x', 0.5), (2, 'y', 1.5)) t(a, b, c))"
    b = "(SELECT * FROM (VALUES (2, 'y', 1.5), (1, 'x', 0.5)) t(a, b, c))"
    c = "(SELECT * FROM (VALUES (2, 'y', 1.5), (1, 'x', 0.25)) t(a, b, c))"
    assert fingerprint(con, a) == fingerprint(con, b)
    assert fingerprint(con, a) != fingerprint(con, c)


def test_write_parquet_round_trips_and_stores_metadata(tmp_path, con):
    root = make_dataset(tmp_path / "src")
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    out = tmp_path / "out" / "signals.parquet"
    written = write_parquet(con, "signals", out, order_by=["Trial", "Time[s]"], metadata={"ihds.dataset": "X"})
    assert out.is_file() and not out.with_name("signals.parquet.partial").exists()
    assert (written.rows, written.columns) == (15, 4)
    assert all(c.ok for c in written.checks)
    assert fingerprint(con, f"read_parquet({sql_literal(out)})") == fingerprint(con, "signals")
    kv = dict(con.sql(f"SELECT decode(key), decode(value) FROM parquet_kv_metadata({sql_literal(out)})").fetchall())
    assert kv["ihds.dataset"] == "X"
    first = con.sql(f"SELECT Trial, \"Time[s]\" FROM read_parquet({sql_literal(out)}) LIMIT 2").fetchall()
    assert first == [("T01", 0.1), ("T01", 0.2)]


def test_failed_write_keeps_previous_file(tmp_path, con, monkeypatch):
    con.execute("CREATE TABLE t AS SELECT range AS a FROM range(10)")
    out = tmp_path / "t.parquet"
    out.write_bytes(b"previous")

    import ihds_balance.integration as integration

    real = integration.fingerprint
    monkeypatch.setattr(
        integration, "fingerprint", lambda con, source: (0, 0) if "partial" in source else real(con, source)
    )
    with pytest.raises(IntegrationError, match="rows and content"):
        write_parquet(con, "t", out)
    assert out.read_bytes() == b"previous"
    assert not (tmp_path / "t.parquet.partial").exists()


def test_parquet_v1_pinned_and_provenance_records_toolkit_version(tmp_path, con):
    assert PARQUET_OPTIONS["PARQUET_VERSION"] == "v1"
    meta = provenance("X", "integration", "test", data="https://example.org")
    assert meta["ihds.toolkit_version"] == __version__
    assert meta["ihds.data"] == "https://example.org"
    con.execute("CREATE TABLE t AS SELECT range::DOUBLE AS a FROM range(10)")
    out = tmp_path / "t.parquet"
    write_parquet(con, "t", out, metadata=meta)
    ver = con.sql(f"SELECT format_version FROM parquet_file_metadata({sql_literal(out)})").fetchall()[0][0]
    assert ver == 1


def test_check_signals_detects_nonfinite_alongside_null_on_same_row(con):
    con.execute(
        """
        CREATE TABLE s AS SELECT * FROM (VALUES
            ('T1', 0.1::DOUBLE, NULL::DOUBLE, 'nan'::DOUBLE),
            ('T1', 0.2::DOUBLE, 1.0::DOUBLE, 2.0::DOUBLE)
        ) t(Trial, "Time[s]", "Fx[N]", "COPx[cm]")
        """
    )
    by_name = {c.name: c for c in check_signals(con, "s", key="Trial", time="Time[s]", sampling_rate=10)}
    assert not by_name["no missing values"].ok and by_name["no missing values"].observed == "1"
    assert not by_name["no NaN or infinite values"].ok and by_name["no NaN or infinite values"].observed == "1"


def test_check_signals_handles_empty_table_and_decimal_time(con):
    con.execute('CREATE TABLE empty_s (Trial VARCHAR, "Time[s]" DOUBLE, "Fx[N]" DOUBLE)')
    checks = check_signals(con, "empty_s", key="Trial", time="Time[s]", sampling_rate=10, samples_per_key=5, start_time=0.1)
    failed = {c.name for c in checks if not c.ok}
    assert failed == {
        "constant sampling at 10 Hz",
        "samples per Trial",
        "first Time[s] of every Trial",
        "series found",
    }

    con.execute(
        """
        CREATE TABLE dec_s AS SELECT * FROM (VALUES
            ('T1', 0.1::DECIMAL(9,3), 1.0::DOUBLE),
            ('T1', 0.2::DECIMAL(9,3), 2.0::DOUBLE)
        ) t(Trial, "Time[s]", "Fx[N]")
        """
    )
    require(check_signals(con, "dec_s", key="Trial", time="Time[s]", sampling_rate=10, samples_per_key=2, start_time=0.1))


def test_check_signals_counts_null_keys_and_rejects_single_sample_series(con):
    con.execute(
        """
        CREATE TABLE null_k AS SELECT * FROM (VALUES
            (NULL::VARCHAR, 0.1::DOUBLE, 1.0::DOUBLE),
            (NULL::VARCHAR, 0.2::DOUBLE, 2.0::DOUBLE),
            (NULL::VARCHAR, 0.3::DOUBLE, 3.0::DOUBLE),
            ('T1', 0.1::DOUBLE, 1.0::DOUBLE),
            ('T1', 0.2::DOUBLE, 2.0::DOUBLE)
        ) t(Trial, "Time[s]", "Fx[N]")
        """
    )
    by_name = {
        c.name: c
        for c in check_signals(con, "null_k", key="Trial", time="Time[s]", sampling_rate=10, samples_per_key=2)
    }
    assert not by_name["Trial has no missing values in the signals"].ok
    assert by_name["Trial has no missing values in the signals"].observed == "3"
    assert by_name["samples per Trial"].ok

    con.execute(
        """
        CREATE TABLE one_sample AS SELECT * FROM (VALUES
            ('T1', 0.1::DOUBLE, 1.0::DOUBLE),
            ('T2', 0.1::DOUBLE, 1.0::DOUBLE),
            ('T2', 0.2::DOUBLE, 2.0::DOUBLE)
        ) t(Trial, "Time[s]", "Fx[N]")
        """
    )
    by_name = {c.name: c for c in check_signals(con, "one_sample", key="Trial", time="Time[s]", sampling_rate=10)}
    assert not by_name["constant sampling at 10 Hz"].ok
    assert "1 series with < 2 samples" in by_name["constant sampling at 10 Hz"].observed


def test_check_text_table_edge_cases(tmp_path, con):
    # NaN in DOUBLE matches cleanly.
    p_nan = tmp_path / "nan.txt"
    p_nan.write_text("Trial\tVal\nT1\tNaN\nT2\t1.5\n")
    con.execute(
        "CREATE OR REPLACE TABLE t_nan AS SELECT * FROM read_csv(?, delim='\t', header=true, "
        f"sample_size=-1, auto_type_candidates={list(TEXT_TYPE_CANDIDATES)})",
        [str(p_nan)],
    )
    require(check_text_table(con, "t_nan", p_nan))

    # Extra column with supported types fails cleanly without crashing zip().
    con.execute("CREATE OR REPLACE TABLE t_extra AS SELECT 'T1'::VARCHAR AS Trial, 1.5::DOUBLE AS Val, 2::BIGINT AS Extra")
    checks = check_text_table(con, "t_extra", p_nan)
    assert [c.ok for c in checks] == [False, False, False]

    # Empty file fails cleanly without crashing unpack.
    p_empty = tmp_path / "empty.txt"
    p_empty.write_text("")
    checks = check_text_table(con, "t_nan", p_empty)
    assert all(not c.ok for c in checks)

    # Unparseable non-empty text (e.g. nullstr 'NA' parsed as NULL) is reported as a mismatch, not ValueError.
    p_na = tmp_path / "na.txt"
    p_na.write_text("Trial\tVal\nT1\tNA\nT2\t2\n")
    con.execute("CREATE OR REPLACE TABLE t_na AS SELECT 'T1'::VARCHAR AS Trial, NULL::BIGINT AS Val UNION ALL SELECT 'T2', 2")
    failed = [c for c in check_text_table(con, "t_na", p_na) if not c.ok]
    assert [(c.name, c.observed) for c in failed] == [("na.txt: every value equals its source text", "Val: 1")]


def test_write_manifest_opens_with_readdata_release(tmp_path, con):
    import json

    from readdata import Release

    root = make_dataset(tmp_path / "src")
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    out = tmp_path / "out"
    written = {
        "trials": write_parquet(con, "trials", out / "trials.parquet", order_by=["Trial"]),
        "signals": write_parquet(con, "signals", out / "signals.parquet", order_by=["Trial", "Time[s]"]),
    }
    manifest = write_manifest(
        out,
        written,
        dataset="synthetic",
        stage="integration",
        producer="test",
        extra={"references": {"data": "https://example.org"}},
    )
    assert manifest == out / "metadata.json" and manifest.is_file()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["toolkit_version"] == __version__
    assert doc["resources"]["signals"]["sha256"] == hashlib.sha256((out / "signals.parquet").read_bytes()).hexdigest()

    rel = Release.local(out)
    assert rel.metadata["dataset"] == "synthetic"
    assert set(rel.verify(require_hash=True)) == {"trials", "signals"}
    assert rel.table_names() == ["trials", "signals"]
    assert rel.lazyframe("signals").collect().height == 15
    with rel.connect() as rcon:
        n_trials = rcon.sql("SELECT count(*) FROM trials").fetchall()[0][0]
        n_joined = rcon.sql("SELECT count(*) FROM trials JOIN signals USING (Trial)").fetchall()[0][0]
    assert (n_trials, n_joined) == (3, 15)


def test_snake_case_helpers_and_column_name_check(con):
    assert to_snake_case("Time[s]") == "time"
    assert to_snake_case("Fx[N]") == "fx"
    assert to_snake_case("AgeGroup") == "age_group"
    assert to_snake_case("Ortho-Prosthesis") == "ortho_prosthesis"
    assert to_snake_case("TMT_timeA") == "tmt_time_a"
    assert to_snake_case("Weight (kg)") == "weight"
    assert is_snake_case("cop_x") and is_snake_case("best_3l") and is_snake_case("falls_12m")
    assert not is_snake_case("Time[s]") and not is_snake_case("AgeGroup") and not is_snake_case("cop__x")

    con.execute('CREATE TABLE raw_t ("Trial" VARCHAR, "Time[s]" DOUBLE, "COPx[cm]" DOUBLE)')
    assert not check_column_names(con, "raw_t")[0].ok

    renamed = rename_table(con, "raw_t", "clean_t", {"Trial": "trial", "Time[s]": "time", "COPx[cm]": "cop_x"})
    assert renamed == {"Trial": "trial", "Time[s]": "time", "COPx[cm]": "cop_x"}
    require(check_column_names(con, "clean_t"))

    with pytest.raises(ValueError, match="not in raw_t"):
        rename_table(con, "raw_t", "bad_t", {"Missing": "missing"})
    with pytest.raises(ValueError, match="duplicate"):
        rename_table(con, "raw_t", "bad_t", {"Trial": "x", "Time[s]": "x"})


def test_check_text_table_with_column_map(tmp_path, con):
    root = make_dataset(tmp_path)
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    col_map = {"Trial": "trial", "Subject": "subject", "Vision": "vision", "Illness": "illness"}
    rename_table(con, "trials", "trials_clean", col_map)
    require(check_text_table(con, "trials_clean", root / "info.txt", column_map=col_map))


def test_enriched_manifest_with_column_dictionary_and_readdata(tmp_path, con):
    import json

    from readdata import Release

    root = make_dataset(tmp_path / "src")
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    trial_map = {"Trial": "trial", "Subject": "subject", "Vision": "vision", "Illness": "illness"}
    signal_map = {"Trial": "trial", "Time[s]": "time", "Fx[N]": "fx", "COPx[cm]": "cop_x"}
    trial_renames = rename_table(con, "trials", "trials_clean", trial_map)
    signal_renames = rename_table(con, "signals", "signals_clean", signal_map)
    require(check_column_names(con, "trials_clean") + check_column_names(con, "signals_clean"))

    sig_cols = column_dictionary(
        con,
        "signals_clean",
        {
            "trial": {"description": "Trial key."},
            "time": {"description": "Elapsed time.", "unit": "s"},
            "fx": {"description": "Anterior-posterior force.", "unit": "N", "axis": "x"},
            "cop_x": {"description": "Anterior-posterior COP.", "unit": "cm", "axis": "x"},
        },
        source_names={v: k for k, v in signal_renames.items()},
    )
    assert sig_cols["time"] == {"type": "double", "description": "Elapsed time.", "unit": "s", "source_name": "Time[s]"}
    assert sig_cols["cop_x"]["source_name"] == "COPx[cm]"

    with pytest.raises(ValueError, match="missing specs"):
        column_dictionary(con, "signals_clean", {"trial": {"description": "only one"}})

    out = tmp_path / "out"
    written = {
        "trials": write_parquet(con, "trials_clean", out / "trials.parquet", order_by=["trial"]),
        "signals": write_parquet(con, "signals_clean", out / "signals.parquet", order_by=["trial", "time"]),
    }
    with pytest.raises(ValueError, match="snake_case"):
        write_manifest(out, written, dataset="Synthetic", stage="integration", producer="test")

    manifest = write_manifest(
        out,
        written,
        dataset="synthetic",
        stage="integration",
        producer="test",
        coordinate_system={"handedness": "right", "axes": {"x": "anterior", "y": "right", "z": "down"}},
        modifications=[
            {"kind": "column_renaming", "tables": {"trials": trial_renames, "signals": signal_renames}},
        ],
        resource_meta={
            "signals": {"description": "Force plate signals.", "primary_key": ["trial", "time"], "columns": sig_cols},
        },
    )
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["coordinate_system"]["axes"]["z"] == "down"
    assert doc["modifications"][0]["tables"]["signals"]["COPx[cm]"] == "cop_x"
    assert doc["resources"]["signals"]["column_count"] == 4
    assert doc["resources"]["signals"]["columns"]["fx"]["unit"] == "N"

    rel = Release.local(out)
    assert set(rel.verify(require_hash=True)) == {"trials", "signals"}
    with rel.connect() as rcon:
        assert rcon.sql("SELECT count(*) FROM trials JOIN signals USING (trial)").fetchall()[0][0] == 15


def test_multigroup_inventory_and_source_manifest(tmp_path, con):
    (tmp_path / "info.txt").write_text("trial\tsubject\nT01\t1\n")
    (tmp_path / "T01grf.txt").write_text("time\tfx\n0.0\t1.0\n")
    (tmp_path / "T01mkr.txt").write_text("time\tmx\n0.0\t2.0\n")
    (tmp_path / "extra.tmp").write_text("skip")

    inv = inventory(
        tmp_path,
        metadata=["info.txt"],
        data_patterns={"grf": r"T\d{2}grf\.txt", "markers": r"T\d{2}mkr\.txt"},
        ignored={"extra.tmp": "scratch"},
    )
    assert inv.groups == {"grf": ("T01grf.txt",), "markers": ("T01mkr.txt",)}
    assert inv.data == ("T01grf.txt", "T01mkr.txt")
    require(inv.checks())

    table = source_manifest(con, inv)
    rows = con.sql(f"SELECT file, role FROM {table} ORDER BY file").fetchall()
    assert rows == [("T01grf.txt", "grf"), ("T01mkr.txt", "markers"), ("info.txt", "metadata")]

    ambiguous_inv = inventory(
        tmp_path,
        metadata=["info.txt"],
        data_patterns={"a": r"T\d{2}.*\.txt", "b": r"T\d{2}grf\.txt"},
        ignored={"extra.tmp": "scratch"},
    )
    assert ambiguous_inv.ambiguous == {"T01grf.txt": ("a", "b")}
    assert any(not c.ok and "single role" in c.name for c in ambiguous_inv.checks())


def test_check_signals_allow_nulls_still_rejects_null_time_and_nan(con):
    con.execute(
        """
        CREATE TABLE mkr AS SELECT * FROM (VALUES
            ('T1', 0.0::DOUBLE, 1.0::DOUBLE),
            ('T1', 0.1::DOUBLE, NULL::DOUBLE)
        ) t(trial, time, x)
        """
    )
    require(
        check_signals(
            con, "mkr", key="trial", time="time", sampling_rate=10, samples_per_key=2, start_time=0.0, allow_nulls=True, label="markers"
        )
    )

    con.execute("CREATE TABLE bad_t AS SELECT 'T1' AS trial, NULL::DOUBLE AS time, 1.0::DOUBLE AS x UNION ALL SELECT 'T1', 0.1, 2.0")
    failed = {c.name for c in check_signals(con, "bad_t", key="trial", time="time", sampling_rate=10, allow_nulls=True, label="markers") if not c.ok}
    assert "markers: time has no missing values" in failed


def test_recursive_inventory_handles_nested_dirs(tmp_path, con):
    (tmp_path / "SHA256SUMS.txt").write_text("dummy\n")
    (tmp_path / "yng" / "S1" / "NULL").mkdir(parents=True)
    (tmp_path / "yng" / "S1" / "NULL" / "f1.txt").write_text("1.0\t2.0\n")
    inv = inventory(
        tmp_path,
        metadata=["SHA256SUMS.txt"],
        data_pattern=r"(?:yng|eh)/S\d+/(?:NULL|STIM)/f\d+\.txt",
        recursive=True,
    )
    assert inv.metadata == ("SHA256SUMS.txt",)
    assert inv.data == ("yng/S1/NULL/f1.txt",)
    require(inv.checks())
    table = source_manifest(con, inv)
    files = [r[0] for r in con.sql(f"SELECT file FROM {table} ORDER BY file").fetchall()]
    assert files == ["SHA256SUMS.txt", "yng/S1/NULL/f1.txt"]


def test_inventory_disjoint_from_ignored_and_reports_overlap(tmp_path):
    root = make_dataset(tmp_path)
    inv = inventory(
        root,
        metadata=["info.txt"],
        data_pattern=r"T\d{2}\.txt",
        ignored={"T02.txt": "corrupt", "info.txt": "skip"},
    )
    assert inv.data == ("T01.txt", "T03.txt")
    assert inv.metadata == ()
    assert inv.ignored_overlap == ("T02.txt", "info.txt")
    failed = {c.name for c in inv.checks() if not c.ok}
    assert "ignored files do not overlap metadata or data patterns" in failed


def test_rename_table_rejects_case_insensitive_collision(con):
    con.execute('CREATE TABLE raw_ci ("A" INT, "b" INT)')
    with pytest.raises(ValueError, match="duplicate"):
        rename_table(con, "raw_ci", "out_ci", {"A": "B"})


def test_check_keys_rejects_cross_type_coercion_and_signal_nulls(con):
    con.execute("CREATE TABLE t_str AS SELECT * FROM (VALUES ('1'), ('01')) t(k)")
    con.execute("CREATE TABLE s_int AS SELECT * FROM (VALUES (1::BIGINT), (1::BIGINT)) s(k)")
    failed = {c.name for c in check_keys(con, "t_str", "s_int", "k") if not c.ok}
    assert "k column types are compatible" in failed
    assert "distinct k counts match" in failed

    con.execute("CREATE TABLE t_ok AS SELECT 'T1' AS k")
    con.execute("CREATE TABLE s_null AS SELECT 'T1' AS k UNION ALL SELECT NULL::VARCHAR")
    failed_null = {c.name for c in check_keys(con, "t_ok", "s_null", "k") if not c.ok}
    assert "k has no missing values in the signals" in failed_null


def test_check_signals_detects_nonfinite_float_key(con):
    con.execute(
        """
        CREATE TABLE nan_key AS SELECT * FROM (VALUES
            ('nan'::DOUBLE, 0.1::DOUBLE, 1.0::DOUBLE),
            ('nan'::DOUBLE, 0.2::DOUBLE, 2.0::DOUBLE)
        ) t(k, time, x)
        """
    )
    by_name = {c.name: c for c in check_signals(con, "nan_key", key="k", time="time", sampling_rate=10)}
    assert not by_name["no NaN or infinite values"].ok
    assert by_name["no NaN or infinite values"].observed == "2"


def test_column_dictionary_and_manifest_protect_calculated_fields(tmp_path, con):
    con.execute("CREATE TABLE p (trial VARCHAR, x DOUBLE)")
    with pytest.raises(ValueError, match="override calculated type"):
        column_dictionary(
            con,
            "p",
            {"trial": {"description": "id"}, "x": {"type": "bigint", "description": "bad"}},
        )
    out = tmp_path / "out"
    written = {"p": write_parquet(con, "p", out / "p.parquet")}
    with pytest.raises(ValueError, match="calculated resource fields"):
        write_manifest(
            out,
            written,
            dataset="demo",
            stage="integration",
            producer="test",
            resource_meta={"p": {"sha256": "0" * 64}},
        )
    with pytest.raises(ValueError, match="reserved manifest fields"):
        write_manifest(
            out,
            written,
            dataset="demo",
            stage="integration",
            producer="test",
            extra={"resources": {}},
        )


def test_validate_release_and_transactional_staging(tmp_path, con):
    import json

    from readdata import Release

    root = make_dataset(tmp_path / "src")
    inv = inventory(root, metadata=["info.txt"], data_pattern=r"T\d{2}\.txt")
    load(con, root, inv)
    rename_table(con, "trials", "trials_c", {"Trial": "trial", "Subject": "subject", "Vision": "vision", "Illness": "illness"})
    rename_table(con, "signals", "signals_c", {"Trial": "trial", "Time[s]": "time", "Fx[N]": "fx", "COPx[cm]": "cop_x"})
    t_cols = column_dictionary(
        con,
        "trials_c",
        {"trial": {"description": "id"}, "subject": {"description": "subj"}, "vision": {"description": "vis"}, "illness": {"description": "ill"}},
    )
    s_cols = column_dictionary(
        con,
        "signals_c",
        {"trial": {"description": "id"}, "time": {"description": "t"}, "fx": {"description": "f"}, "cop_x": {"description": "c"}},
    )

    target = tmp_path / "release"
    with ReleaseStaging(target) as st:
        written = {
            "trials": write_parquet(con, "trials_c", st.stage_dir / "trials.parquet", order_by=["trial"]),
            "signals": write_parquet(con, "signals_c", st.stage_dir / "signals.parquet", order_by=["trial", "time"]),
        }
        write_manifest(
            st.stage_dir,
            written,
            dataset="synthetic",
            stage="integration",
            producer="test",
            resource_meta={
                "trials": {"primary_key": ["trial"], "columns": t_cols},
                "signals": {
                    "primary_key": ["trial", "time"],
                    "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                    "columns": s_cols,
                },
            },
        )
        checks = st.commit()
    assert all(c.ok for c in checks)
    assert set(Release.local(target).verify(require_hash=True)) == {"trials", "signals"}

    # Failed staged run (duplicate primary key) must NOT disturb existing release!
    con.execute("CREATE TABLE bad_trials AS SELECT * FROM trials_c UNION ALL SELECT * FROM trials_c WHERE trial = 'T01'")
    with pytest.raises(IntegrationError, match="primary_key"):
        with ReleaseStaging(target) as st:
            written_bad = {
                "trials": write_parquet(con, "bad_trials", st.stage_dir / "trials.parquet"),
                "signals": write_parquet(con, "signals_c", st.stage_dir / "signals.parquet"),
            }
            write_manifest(
                st.stage_dir,
                written_bad,
                dataset="synthetic",
                stage="integration",
                producer="test",
                resource_meta={"trials": {"primary_key": ["trial"], "columns": t_cols}, "signals": {"columns": s_cols}},
            )
            st.commit()

    # Existing release is completely intact and has no leftover staging directories.
    assert set(Release.local(target).verify(require_hash=True)) == {"trials", "signals"}
    assert [p.name for p in tmp_path.iterdir() if ".staging." in p.name] == []

    # Stray undeclared file (Parquet or non-Parquet) is caught by validate_release.
    (target / "stray.parquet").write_bytes((target / "trials.parquet").read_bytes())
    failed_stray = {c.name for c in validate_release(target) if not c.ok}
    assert "no undeclared files in release directory" in failed_stray
    (target / "stray.parquet").unlink()

    (target / "notes.tmp").write_text("stray", encoding="utf-8")
    failed_non_pq = {c.name for c in validate_release(target) if not c.ok}
    assert "no undeclared files in release directory" in failed_non_pq
    (target / "notes.tmp").unlink()

    # Orphan foreign key is caught by validate_release.
    con.execute("CREATE TABLE orphan_signals AS SELECT * FROM signals_c UNION ALL SELECT 'T99', 0.1, 1.0, 2.0")
    orphan_dir = tmp_path / "orphan_release"
    with pytest.raises(IntegrationError, match="foreign_key"):
        with ReleaseStaging(orphan_dir) as st:
            w_orph = {
                "trials": write_parquet(con, "trials_c", st.stage_dir / "trials.parquet", order_by=["trial"]),
                "signals": write_parquet(con, "orphan_signals", st.stage_dir / "signals.parquet", order_by=["trial", "time"]),
            }
            write_manifest(
                st.stage_dir,
                w_orph,
                dataset="synthetic",
                stage="integration",
                producer="test",
                resource_meta={
                    "trials": {"primary_key": ["trial"], "columns": t_cols},
                    "signals": {
                        "primary_key": ["trial", "time"],
                        "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                        "columns": s_cols,
                    },
                },
            )
            st.commit()

    # Missing column type produces a failed Check (not KeyError); schema drift is caught.
    meta_doc = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    del meta_doc["resources"]["trials"]["columns"]["trial"]["type"]
    (target / "metadata.json").write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    failed_missing_type = {c.name for c in validate_release(target) if not c.ok}
    assert "trials: every column spec declares a type" in failed_missing_type

    meta_doc["resources"]["trials"]["columns"]["trial"]["type"] = "bigint"
    (target / "metadata.json").write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    failed_schema = {c.name for c in validate_release(target) if not c.ok}
    assert "trials: Parquet schema matches manifest columns" in failed_schema


def test_release_staging_rollback_on_rename_failure_and_stale_backup_guard(tmp_path, con, monkeypatch):
    import os

    from ihds_balance import integration as ihds

    con.execute("CREATE TABLE t1 (id VARCHAR, v DOUBLE)")
    con.execute("INSERT INTO t1 VALUES ('a', 1.0)")
    con.execute("CREATE TABLE t2 (id VARCHAR, v DOUBLE)")
    con.execute("INSERT INTO t2 VALUES ('b', 2.0)")
    cols = column_dictionary(con, "t1", {"id": {"description": "id"}, "v": {"description": "val"}})
    target = tmp_path / "rel"

    with ReleaseStaging(target) as st:
        w = {"t": write_parquet(con, "t1", st.stage_dir / "t.parquet")}
        write_manifest(
            st.stage_dir,
            w,
            dataset="synthetic",
            stage="integration",
            producer="test",
            resource_meta={"t": {"primary_key": ["id"], "columns": cols}},
        )
        st.commit()

    real_replace = os.replace
    intercepted = {"hit": False}

    # TXN-01: specifically fail the stage_dir -> target promotion rename (not metadata.json partial rename).
    with ReleaseStaging(target) as st:
        w2 = {"t": write_parquet(con, "t2", st.stage_dir / "t.parquet")}
        write_manifest(
            st.stage_dir,
            w2,
            dataset="synthetic",
            stage="integration",
            producer="test",
            resource_meta={"t": {"primary_key": ["id"], "columns": cols}},
        )
        stage_path = st.stage_dir

        def fail_stage_to_target(src, dst):
            if Path(src) == stage_path and Path(dst) == target:
                intercepted["hit"] = True
                raise OSError("simulated stage-to-target rename failure")
            return real_replace(src, dst)

        monkeypatch.setattr(ihds.os, "replace", fail_stage_to_target)
        with pytest.raises(OSError, match="simulated stage-to-target rename failure"):
            st.commit()
    monkeypatch.undo()
    assert intercepted["hit"], "failed to intercept the actual stage_dir -> target rename"

    # Original release is restored intact and no backup/staging dirs remain.
    assert con.sql(f"SELECT id FROM read_parquet({sql_literal(target / 't.parquet')})").fetchall() == [("a",)]
    assert [p.name for p in tmp_path.iterdir() if ".backup." in p.name or ".staging." in p.name] == []

    # TXN-01: if backup cleanup fails AFTER stage -> target succeeded, commit still reports promotion cleanly.
    real_rmtree = ihds.shutil.rmtree

    def fail_backup_rmtree(p, *args, **kwargs):
        if ".backup." in Path(p).name:
            raise PermissionError("simulated backup cleanup failure")
        return real_rmtree(p, *args, **kwargs)

    monkeypatch.setattr(ihds.shutil, "rmtree", fail_backup_rmtree)
    with pytest.warns(RuntimeWarning, match="failed to remove superseded backup"):
        with ReleaseStaging(target) as st:
            w2 = {"t": write_parquet(con, "t2", st.stage_dir / "t.parquet")}
            write_manifest(
                st.stage_dir,
                w2,
                dataset="synthetic",
                stage="integration",
                producer="test",
                resource_meta={"t": {"primary_key": ["id"], "columns": cols}},
            )
            st.commit()
            assert st._committed is True
            assert isinstance(st.cleanup_error, PermissionError)
            assert st.leftover_backup is not None and st.leftover_backup.exists()
            leftover = st.leftover_backup
    monkeypatch.undo()
    assert con.sql(f"SELECT id FROM read_parquet({sql_literal(target / 't.parquet')})").fetchall() == [("b",)]
    real_rmtree(leftover)

    # Orphaned backup with missing target_dir triggers explicit safety error on __enter__.
    orphan_target = tmp_path / "crashed_rel"
    (tmp_path / ".crashed_rel.backup.999.deadbeef").mkdir()
    with pytest.raises(IntegrationError, match="Interrupted previous commit"):
        with ReleaseStaging(orphan_target):
            pass


def test_coverage_helpers_and_checksum_manifest(tmp_path):
    from ihds_balance.integration import check_checksum_manifest, check_counts, check_expected_set

    assert check_expected_set("trials", ["a", "b", "c"], ["a", "b"], allow_missing=["c"]).ok
    assert not check_expected_set("trials", ["a", "b", "c"], ["a"]).ok
    assert not check_expected_set("trials", ["a", "b"], ["a", "b"], allow_missing=["z"]).ok

    assert check_counts("per_subj", {"S1": 2, "S2": 3}, {"S1": 2, "S2": 3}).ok
    assert not check_counts("per_subj", {"S1": 2, "S2": 3}, {"S1": 2, "S2": 2}).ok

    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("alpha\n", encoding="utf-8")
    f2.write_text("beta\n", encoding="utf-8")
    h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(f2.read_bytes()).hexdigest()
    manifest = tmp_path / "SHA256SUMS.txt"
    manifest.write_text(f"{h1}  a.txt\n{h2}  b.txt\n", encoding="utf-8")
    pinned = hashlib.sha256(manifest.read_bytes()).hexdigest()

    require(check_checksum_manifest("demo", manifest, tmp_path, expected_manifest_sha256=pinned))

    # Deleting both a file and its manifest line is caught by the pinned digest.
    f2.unlink()
    manifest.write_text(f"{h1}  a.txt\n", encoding="utf-8")
    failed = {c.name for c in check_checksum_manifest("demo", manifest, tmp_path, expected_manifest_sha256=pinned) if not c.ok}
    assert "demo: pinned manifest SHA-256" in failed


def test_inventory_reports_missing_ignored(tmp_path):
    root = make_dataset(tmp_path)
    inv_default = inventory(
        root,
        metadata=["info.txt"],
        data_pattern=r"T\d{2}\.txt",
        ignored={"ghost.txt": "disappeared"},
    )
    assert inv_default.missing_ignored == ("ghost.txt",)
    assert any("absent on disk" in c.name and c.ok for c in inv_default.checks())

    inv_strict = inventory(
        root,
        metadata=["info.txt"],
        data_pattern=r"T\d{2}\.txt",
        ignored={"ghost.txt": "disappeared"},
        strict_ignored=True,
    )
    assert any("absent on disk" in c.name and not c.ok for c in inv_strict.checks())


def test_parquet_byte_reproducibility_and_catalog_manifest_source(tmp_path, con):
    import json

    from ihds_balance.integration import catalog_entry, manifest_source_block

    con.execute("CREATE TABLE rep (id VARCHAR, x DOUBLE)")
    con.execute("INSERT INTO rep VALUES ('a', 1.25), ('b', 2.5)")
    p1 = tmp_path / "r1.parquet"
    p2 = tmp_path / "r2.parquet"
    meta = provenance("santos16", "integration", "notebooks/santos16_integration.py")
    assert "ihds.created_utc" not in meta
    write_parquet(con, "rep", p1, order_by=["id"], metadata=meta)
    write_parquet(con, "rep", p2, order_by=["id"], metadata=meta)
    assert hashlib.sha256(p1.read_bytes()).hexdigest() == hashlib.sha256(p2.read_bytes()).hexdigest()

    entry = catalog_entry("santos16")
    src = manifest_source_block("santos16")
    assert src["license_spdx"] == entry["license_spdx"] == "CC-BY-4.0"
    assert src["doi_data"] == entry["doi_data"]
    assert src["attribution"]["creators"]

    out = tmp_path / "rel"
    cols = column_dictionary(con, "rep", {"id": {"description": "id"}, "x": {"description": "val"}})
    w = {"rep": write_parquet(con, "rep", out / "rep.parquet", order_by=["id"], metadata=meta)}
    mpath = write_manifest(
        out,
        w,
        dataset="santos16",
        stage="integration",
        producer="notebooks/santos16_integration.py",
        resource_meta={"rep": {"primary_key": ["id"], "columns": cols}},
        extra={"references": {"source_dataset": "https://example.org/data"}},
    )
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    assert doc["source"]["license_spdx"] == "CC-BY-4.0"
    assert doc["references"]["data"] == "https://example.org/data"
    assert "source_dataset" not in doc["references"]
    assert doc["notebook_sha256"] and len(doc["notebook_sha256"]) == 64
    assert doc["catalog_sha256"] and len(doc["catalog_sha256"]) == 64
    assert doc["toolkit_sha256"] and len(doc["toolkit_sha256"]) == 64
    assert doc["bibliography_sha256"] and len(doc["bibliography_sha256"]) == 64
    assert doc["lockfile_sha256"] and len(doc["lockfile_sha256"]) == 64
    assert doc["resources"]["rep"]["column_count"] == 2
    assert isinstance(doc["resources"]["rep"]["columns"], dict)
    require(validate_release(out, require_source=True))


def test_strict_ihds_promotion_gate_blocks_incomplete_or_forged_releases(tmp_path, con):
    """REL-01: ReleaseStaging automatically enforces strict IHDS contract for registered dataset IDs."""

    con.execute("CREATE TABLE dummy (id VARCHAR, x DOUBLE)")
    con.execute("INSERT INTO dummy VALUES ('a', 1.0)")
    cols = column_dictionary(con, "dummy", {"id": {"description": "id"}, "x": {"description": "x"}})

    # 1. Synthetic release labeled with an included dataset ID ('santos16') lacking source/trials/sources must fail.
    target = tmp_path / "santos16"
    with pytest.raises(IntegrationError):
        with ReleaseStaging(target) as st:
            w = {"dummy": write_parquet(con, "dummy", st.stage_dir / "dummy.parquet")}
            write_manifest(
                st.stage_dir,
                w,
                dataset="santos16",
                stage="integration",
                producer="test",
                auto_catalog=False,
                resource_meta={"dummy": {"primary_key": ["id"], "columns": cols}},
            )
            st.commit()
    assert not target.exists()

    # 2. Placeholder source block lacking attribution or canonical license_url must fail validate_release(require_source=True).
    fake_dir = tmp_path / "fake_source"
    fake_dir.mkdir()
    w = {"dummy": write_parquet(con, "dummy", fake_dir / "dummy.parquet")}
    write_manifest(
        fake_dir,
        w,
        dataset="synthetic",
        stage="integration",
        producer="test",
        source={"license_spdx": "CC-BY-4.0", "doi_data": "placeholder", "license_url": "https://example.org/fake"},
        resource_meta={"dummy": {"primary_key": ["id"], "columns": cols}},
    )
    failed = {c.name for c in validate_release(fake_dir, require_source=True) if not c.ok}
    assert "manifest source carries valid doi_data and canonical license_url" in failed
    assert "manifest source carries complete attribution block" in failed

    # 3. LIC-01: composite datasets carry structured component_sources in manifest_source_block.
    from ihds_balance.integration import manifest_source_block

    oslo_src = manifest_source_block("oslo_standstill26")
    assert len(oslo_src["component_sources"]) == 7  # type: ignore[arg-type]
    assert {c["component"] for c in oslo_src["component_sources"]} == {  # type: ignore[index]
        "nm2012", "nm2015", "nm2017", "nm2018", "nm2019", "ec2022", "nm2024"
    }
    lions_src = manifest_source_block("lions16")
    assert len(lions_src["component_sources"]) == 2  # type: ignore[arg-type]


def test_validator_rejects_fractional_counts_nan_pk_nonunique_fk_and_corrupt_parquet(tmp_path, con):
    """VAL-01 & VAL-02 adversarial validation probes."""
    import json

    from ihds_balance.integration import check_checksum_manifest, check_counts

    # VAL-02: check_counts does not conflate int and str keys; empty checksum manifest fails.
    assert not check_counts("typed", {1: 5}, {"1": 5}).ok
    empty_sums = tmp_path / "EMPTY_SHA256SUMS.txt"
    empty_sums.write_text("# comment only\n\n", encoding="utf-8")
    empty_checks = check_checksum_manifest("empty", empty_sums, tmp_path)
    assert any(not c.ok and ("non-empty" in c.name or ">= 1" in c.name) for c in empty_checks)

    # Build a small valid two-table release (parent has non-unique group column 'grp').
    con.execute("CREATE TABLE parent (id VARCHAR, grp VARCHAR)")
    con.execute("INSERT INTO parent VALUES ('p1', 'g1'), ('p2', 'g1')")
    con.execute("CREATE TABLE child (cid VARCHAR, grp VARCHAR)")
    con.execute("INSERT INTO child VALUES ('c1', 'g1')")
    p_cols = column_dictionary(con, "parent", {"id": {"description": "id"}, "grp": {"description": "g"}})
    c_cols = column_dictionary(con, "child", {"cid": {"description": "cid"}, "grp": {"description": "g"}})

    rel = tmp_path / "val_rel"
    rel.mkdir()
    w = {
        "parent": write_parquet(con, "parent", rel / "parent.parquet"),
        "child": write_parquet(con, "child", rel / "child.parquet"),
    }
    mpath = write_manifest(
        rel,
        w,
        dataset="synthetic",
        stage="integration",
        producer="test",
        resource_meta={
            "parent": {"primary_key": ["id"], "columns": p_cols},
            "child": {
                "primary_key": ["cid"],
                "existence_keys": [{"columns": ["grp"], "ref_table": "parent", "ref_columns": ["grp"]}],
                "columns": c_cols,
            },
        },
    )
    # existence_keys passes for non-unique parent attribute
    require(validate_release(rel))

    # foreign_keys fails when referencing non-unique parent attribute
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    doc["resources"]["child"]["foreign_keys"] = doc["resources"]["child"].pop("existence_keys")
    mpath.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    failed = {c.name for c in validate_release(rel) if not c.ok}
    assert "child: foreign_key parent parent['grp'] is unique" in failed

    # Fractional rows, wrong column_count, wrong row_groups all fail
    doc["resources"]["child"].pop("foreign_keys")
    doc["resources"]["parent"]["rows"] = 2.5
    doc["resources"]["parent"]["column_count"] = 99
    doc["resources"]["parent"]["row_groups"] = 99
    mpath.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    failed = {c.name for c in validate_release(rel) if not c.ok}
    assert "parent: manifest row count" in failed
    assert "parent: manifest column_count" in failed
    assert "parent: manifest row_groups" in failed

    # NaN in numeric primary key fails
    con.execute("CREATE TABLE nan_tbl (t DOUBLE, v DOUBLE)")
    con.execute("INSERT INTO nan_tbl VALUES (0.0, 1.0), ('NaN'::DOUBLE, 2.0)")
    nan_dir = tmp_path / "nan_rel"
    nan_dir.mkdir()
    nw = {"nan_tbl": write_parquet(con, "nan_tbl", nan_dir / "nan_tbl.parquet")}
    ncols = column_dictionary(con, "nan_tbl", {"t": {"description": "t"}, "v": {"description": "v"}})
    write_manifest(
        nan_dir,
        nw,
        dataset="synthetic",
        stage="integration",
        producer="test",
        resource_meta={"nan_tbl": {"primary_key": ["t"], "columns": ncols}},
    )
    failed_nan = {c.name for c in validate_release(nan_dir) if not c.ok}
    assert "nan_tbl: primary_key ['t'] has no NaN/Inf" in failed_nan

    # Corrupt Parquet produces a structured failed Check instead of unhandled crash
    (nan_dir / "nan_tbl.parquet").write_bytes(b"not a parquet file")
    corrupt_checks = validate_release(nan_dir)
    failed_corrupt = {c.name for c in corrupt_checks if not c.ok}
    assert "readdata manifest SHA-256 verification" in failed_corrupt
    assert "nan_tbl: Parquet file readable" in failed_corrupt

    # MAN-01: fingerprint_by_key catches swapped values across keys even when aggregate column sums are identical
    from ihds_balance.integration import fingerprint_by_key

    con.execute("CREATE TABLE fpa (k VARCHAR, x DOUBLE, y DOUBLE)")
    con.execute("INSERT INTO fpa VALUES ('t1', 1.0, 10.0), ('t2', 2.0, 20.0)")
    con.execute("CREATE TABLE fpb (k VARCHAR, x DOUBLE, y DOUBLE)")
    con.execute("INSERT INTO fpb VALUES ('t1', 2.0, 20.0), ('t2', 1.0, 10.0)")
    assert fingerprint_by_key(con, "fpa", "k") != fingerprint_by_key(con, "fpb", "k")


def test_audit_p1_p2_release_staging_validator_and_provenance_hardening(tmp_path, con):
    """REL-02, P2-01, VAL-02, TXN-01, P2-08: strict staging fail-closed, validator gates, and backup-cleanup safety."""
    import json
    import warnings
    from unittest import mock

    from ihds_balance.integration import check_counts, manifest_source_block

    # VAL-02: check_counts rejects non-integer floats, bools, and negative counts
    assert not check_counts("float_count", {"a": 2}, {"a": 2.9}).ok
    assert not check_counts("bool_count", {"a": 1}, {"a": True}).ok
    assert not check_counts("neg_count", {"a": -1}, {"a": -1}).ok

    # Build a small valid synthetic release with trials, signals, sources
    con.execute("CREATE TABLE trials (trial VARCHAR, tkey DOUBLE)")
    con.execute("INSERT INTO trials VALUES ('t1', 1.0)")
    con.execute("CREATE TABLE signals (trial VARCHAR, time DOUBLE, val DOUBLE)")
    con.execute("INSERT INTO signals VALUES ('t1', 0.0, 1.0)")
    con.execute("CREATE TABLE sources (file VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR)")
    con.execute("INSERT INTO sources VALUES ('a.txt', 'data', 10, '0000000000000000000000000000000000000000000000000000000000000000')")

    t_cols = column_dictionary(con, "trials", {"trial": {"description": "trial"}, "tkey": {"description": "k"}})
    s_cols = column_dictionary(con, "signals", {"trial": {"description": "trial"}, "time": {"description": "t"}, "val": {"description": "v"}})
    src_cols = column_dictionary(con, "sources", {"file": {"description": "f"}, "role": {"description": "r"}, "bytes": {"description": "b"}, "sha256": {"description": "h"}})

    # P2-01: reserved provenance fields cannot be overwritten via extra
    res_dir = tmp_path / "reserved_test"
    res_dir.mkdir()
    w0 = {"trials": write_parquet(con, "trials", res_dir / "trials.parquet")}
    for bad_key in ("toolkit_sha256", "bibliography_sha256", "lockfile_sha256"):
        with pytest.raises(ValueError, match="reserved"):
            write_manifest(res_dir, w0, dataset="synthetic", stage="integration", producer="test", extra={bad_key: "deadbeef"})

    # REL-02: ReleaseStaging fails closed on unreadable catalog
    with pytest.raises(IntegrationError, match="unreadable"):
        with ReleaseStaging(tmp_path / "santos16", catalog_path=tmp_path / "nonexistent_catalog.json") as st:
            w = {"trials": write_parquet(con, "trials", st.stage_dir / "trials.parquet")}
            write_manifest(
                st.stage_dir,
                w,
                dataset="santos16",
                stage="integration",
                producer="test",
                auto_catalog=False,
                resource_meta={"trials": {"primary_key": ["trial"], "columns": t_cols}},
            )
            st.commit()

    # REL-02: ReleaseStaging rejects dataset/target_dir mismatch and forces strict under data/integrated/
    with pytest.raises(IntegrationError):
        with ReleaseStaging(tmp_path / "santos16") as st:
            w = {"trials": write_parquet(con, "trials", st.stage_dir / "trials.parquet")}
            write_manifest(
                st.stage_dir,
                w,
                dataset="synthetic",
                stage="integration",
                producer="test",
                resource_meta={"trials": {"primary_key": ["trial"], "columns": t_cols}},
            )
            st.commit()

    int_parent = tmp_path / "integrated"
    with pytest.raises(IntegrationError):
        with ReleaseStaging(int_parent / "unregistered_ds") as st:
            w = {"trials": write_parquet(con, "trials", st.stage_dir / "trials.parquet")}
            write_manifest(
                st.stage_dir,
                w,
                dataset="unregistered_ds",
                stage="integration",
                producer="test",
                resource_meta={"trials": {"primary_key": ["trial"], "columns": t_cols}},
            )
            st.commit()

    # Build a full strict-valid release for validator mutation tests (using santos16 canonical source)
    strict_dir = tmp_path / "santos16_valid"
    strict_dir.mkdir()
    ws = {
        "trials": write_parquet(con, "trials", strict_dir / "trials.parquet"),
        "signals": write_parquet(con, "signals", strict_dir / "signals.parquet"),
        "sources": write_parquet(con, "sources", strict_dir / "sources.parquet"),
    }
    s16_src = manifest_source_block("santos16")
    mpath = write_manifest(
        strict_dir,
        ws,
        dataset="santos16",
        stage="integration",
        producer="ihds_balance notebooks/santos16_integration.py",
        source=s16_src,
        resource_meta={
            "trials": {"primary_key": ["trial"], "columns": t_cols},
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": s_cols,
            },
            "sources": {"primary_key": ["file"], "columns": src_cols},
        },
        extra={"references": {"data": f"https://doi.org/{s16_src['doi_data']}"}},
    )
    require(validate_release(strict_dir, require_source=True))

    # P2-08: allowed_extra_files permits README.md while default rejects it
    (strict_dir / "README.md").write_text("# Public package\n", encoding="utf-8")
    assert any(not c.ok and "no undeclared files" in c.name for c in validate_release(strict_dir, require_source=True))
    require(validate_release(strict_dir, require_source=True, allowed_extra_files=("README.md",)))
    (strict_dir / "README.md").unlink()

    # P2-01: strict validator rejects missing modality FK, missing bytes/column_count/row_groups, bad hashes, bad stage, bad references.data
    orig_doc = json.loads(mpath.read_text(encoding="utf-8"))
    mut = json.loads(json.dumps(orig_doc))
    mut["stage"] = "other"
    mut["git_commit"] = "not-a-sha"
    mut["toolkit_sha256"] = "short"
    mut["references"]["data"] = "https://example.org/wrong"
    mut["resources"]["signals"].pop("foreign_keys")
    mut["resources"]["trials"].pop("bytes")
    mut["resources"]["trials"].pop("column_count")
    mut["resources"]["trials"].pop("row_groups")
    mpath.write_text(json.dumps(mut, indent=2), encoding="utf-8")
    failed = {c.name for c in validate_release(strict_dir, strict=True) if not c.ok}
    assert "strict IHDS contract: manifest stage is integration" in failed
    assert "strict IHDS contract: git_commit is 40-char hex" in failed
    assert "strict IHDS contract: provenance SHA-256 digests valid" in failed
    assert "strict IHDS contract: references.data consistent with source.doi_data" in failed
    assert "strict IHDS contract: every modality resource declares foreign_keys or existence_keys" in failed
    assert "trials: manifest byte size" in failed
    assert "trials: manifest column_count" in failed
    assert "trials: manifest row_groups" in failed

    # VAL-02: malformed JSON in metadata.json produces a structured failed Check (no crash)
    mpath.write_text("{broken json", encoding="utf-8")
    malformed = validate_release(strict_dir)
    assert len(malformed) == 1 and not malformed[0].ok and "valid JSON" in malformed[0].name

    # P2-01: NaN in floating-point FK parent column fails validation
    con.execute("CREATE TABLE fparent (k DOUBLE)")
    con.execute("INSERT INTO fparent VALUES (1.0), ('NaN'::DOUBLE)")
    con.execute("CREATE TABLE fchild (id VARCHAR, k DOUBLE)")
    con.execute("INSERT INTO fchild VALUES ('c1', 1.0)")
    fp_dir = tmp_path / "fk_nan"
    fp_dir.mkdir()
    fw = {
        "fparent": write_parquet(con, "fparent", fp_dir / "fparent.parquet"),
        "fchild": write_parquet(con, "fchild", fp_dir / "fchild.parquet"),
    }
    write_manifest(
        fp_dir,
        fw,
        dataset="synthetic",
        stage="integration",
        producer="test",
        resource_meta={
            "fparent": {"primary_key": ["k"], "columns": column_dictionary(con, "fparent", {"k": {"description": "k"}})},
            "fchild": {
                "primary_key": ["id"],
                "foreign_keys": [{"columns": ["k"], "ref_table": "fparent", "ref_columns": ["k"]}],
                "columns": column_dictionary(con, "fchild", {"id": {"description": "id"}, "k": {"description": "k"}}),
            },
        },
    )
    fk_failed = {c.name for c in validate_release(fp_dir) if not c.ok}
    assert "fchild: foreign_key parent fparent['k'] has no NaN/Inf" in fk_failed

    # TXN-01: backup cleanup failure under warnings-as-errors still completes promotion cleanly
    txn_target = tmp_path / "txn_ds"
    txn_target.mkdir()
    (txn_target / "old.txt").write_text("old", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with ReleaseStaging(txn_target, strict=False) as st:
            wt = {"trials": write_parquet(con, "trials", st.stage_dir / "trials.parquet")}
            write_manifest(
                st.stage_dir,
                wt,
                dataset="txn_ds",
                stage="integration",
                producer="test",
                resource_meta={"trials": {"primary_key": ["trial"], "columns": t_cols}},
            )
            with mock.patch("ihds_balance.integration.shutil.rmtree", side_effect=OSError("simulated lock")):
                st.commit()
            assert st._committed is True
    assert (txn_target / "metadata.json").is_file()
    assert not (txn_target / "old.txt").exists()


def test_h1_semantic_validation_profiles(tmp_path, con):
    """H-1', H-2', H-3', H-7', H-8: validate_release profile='integration'|'public_export'|'harmonization'."""
    import json
    from ihds_balance.integration import MANIFEST_SCHEMA_VERSION, manifest_source_block

    con.execute("CREATE TABLE trials (trial VARCHAR, qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])")
    con.execute("INSERT INTO trials VALUES ('T01', TRUE, []), ('T02', FALSE, ['duplicate_trial'])")
    con.execute("CREATE TABLE signals (trial VARCHAR, time DOUBLE, cop_x DOUBLE, cop_y DOUBLE, fz DOUBLE)")
    con.execute("INSERT INTO signals VALUES ('T01', 0.0, 1.0, 2.0, 700.0), ('T02', 0.0, 1.0, 2.0, 700.0)")
    con.execute("CREATE TABLE sources (file VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR)")
    con.execute("INSERT INTO sources VALUES ('a.txt', 'data', 10, '0000')")

    rel = tmp_path / "santos16"
    rel.mkdir()
    ws = {
        "trials": write_parquet(con, "trials", rel / "trials.parquet"),
        "signals": write_parquet(con, "signals", rel / "signals.parquet"),
        "sources": write_parquet(con, "sources", rel / "sources.parquet"),
    }
    t_cols = column_dictionary(
        con,
        "trials",
        {
            "trial": {"description": "id"},
            "qc_recommended_include": {"description": "flag"},
            "qc_reasons": {"description": "reasons"},
        },
    )
    s_cols = column_dictionary(
        con,
        "signals",
        {
            "trial": {"description": "id"},
            "time": {"description": "t", "unit": "s"},
            "cop_x": {"description": "x", "unit": "cm", "axis": "x"},
            "cop_y": {"description": "y", "unit": "cm", "axis": "y"},
            "fz": {"description": "fz", "unit": "N", "axis": "z"},
        },
    )
    src_cols = column_dictionary(
        con,
        "sources",
        {
            "file": {"description": "f"},
            "role": {"description": "r"},
            "bytes": {"description": "b", "unit": "By"},
            "sha256": {"description": "h"},
        },
    )
    s16_src = manifest_source_block("santos16")
    mpath = write_manifest(
        rel,
        ws,
        dataset="santos16",
        stage="integration",
        producer="ihds_balance notebooks/santos16_integration.py",
        source=s16_src,
        resource_meta={
            "trials": {"primary_key": ["trial"], "columns": t_cols},
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": s_cols,
            },
            "sources": {"primary_key": ["file"], "columns": src_cols},
        },
        coordinate_system={"convention": "test", "axes": {"x": "ap", "y": "ml", "z": "v"}},
        extra={"references": {"data": f"https://doi.org/{s16_src['doi_data']}"}},
    )
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    assert doc["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert isinstance(doc["eligible_scope"], str) and "1,930" in doc["eligible_scope"]
    assert doc["processing_level"] == ["filtered"]
    assert "frames" in doc["coordinate_system"]
    assert doc["resources"]["signals"]["time_base"] == "uniform"
    assert doc["resources"]["signals"]["columns"]["fz"]["force_polarity"] == "on_plate"

    require(validate_release(rel, strict=True, profile="integration", expected_dataset="santos16"))

    # Unknown qc_reasons tag fails profile='integration'
    con.execute("UPDATE trials SET qc_reasons = ['not_a_registered_tag'] WHERE trial = 'T02'")
    ws["trials"] = write_parquet(con, "trials", rel / "trials.parquet")
    write_manifest(
        rel,
        ws,
        dataset="santos16",
        stage="integration",
        producer="ihds_balance notebooks/santos16_integration.py",
        source=s16_src,
        resource_meta={
            "trials": {"primary_key": ["trial"], "columns": t_cols},
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": s_cols,
            },
            "sources": {"primary_key": ["file"], "columns": src_cols},
        },
        coordinate_system={"convention": "test", "axes": {"x": "ap", "y": "ml", "z": "v"}},
        extra={"references": {"data": f"https://doi.org/{s16_src['doi_data']}"}},
    )
    failed = {c.name for c in validate_release(rel, strict=True, profile="integration") if not c.ok}
    assert "semantic contract: all emitted qc_reasons tags registered in catalog/qc_reasons.json" in failed

    # Public export profile requires README.md + release_tier + public_export_provenance
    pub_failed = {c.name for c in validate_release(rel, strict=True, profile="public_export") if not c.ok}
    assert "public_export contract: release_tier is public_export" in pub_failed
    assert "public_export contract: public_export_provenance declared" in pub_failed
    assert "public_export contract: README.md present" in pub_failed

    # Negative semantic tests (Codex H1 P1 #4 & #5): malformed frames, processing_level, upstream_filter, harmonization spoof
    bad_doc = json.loads(mpath.read_text(encoding="utf-8"))
    bad_doc["processing_level"] = [123]
    bad_doc["coordinate_system"]["frames"] = {"empty_frame": {}}
    bad_doc["coordinate_system"]["force_polarity"] = "applied_to_subject"
    bad_doc["resources"]["signals"]["frame"] = "nonexistent_frame"
    bad_doc["resources"]["signals"]["upstream_filter"] = {"applied": "invalid", "cutoff_hz": -5}
    bad_doc["resources"]["signals"]["columns"]["cop_x"].pop("frame", None)
    mpath.write_text(json.dumps(bad_doc, indent=2), encoding="utf-8")
    neg_failed = {c.name for c in validate_release(rel, strict=True, profile="integration") if not c.ok}
    assert "semantic contract: processing_level declared and valid" in neg_failed
    assert "semantic contract: coordinate_system declares convention and valid frames" in neg_failed
    assert "semantic contract: top-level coordinate_system.force_polarity valid (if present)" in neg_failed
    assert "semantic contract: every time-series resource declares valid upstream_filter" in neg_failed
    assert "semantic contract: all resource/column frame references exist in frames{}" in neg_failed
    assert "semantic contract: all axis-tagged columns declare frame, source_axis, and source_positive_direction" in neg_failed

    # Harmonization profile rejects spoofed integrated manifest with derived_from_datasets=[None]
    harm_doc = json.loads(json.dumps(bad_doc))
    harm_doc["stage"] = "harmonization"
    harm_doc["release_tier"] = "integrated"
    harm_doc["derived_from_datasets"] = [None]
    mpath.write_text(json.dumps(harm_doc, indent=2), encoding="utf-8")
    h_failed = {c.name for c in validate_release(rel, strict=True, profile="harmonization") if not c.ok}
    assert "harmonization contract: release_tier is harmonized" in h_failed
    assert "harmonization contract: derived_from_datasets valid registered IDs" in h_failed
    assert "harmonization contract: required tables (subjects, records, features) present" in h_failed

    # Invalid profile raises ValueError
    with pytest.raises(ValueError, match="Unknown validation profile"):
        validate_release(rel, profile="bogus")


def test_shared_parsing_and_hash_helpers(tmp_path: Path) -> None:
    """N-2: shared optional-token parsers, TSV reader, and streaming SHA-256 helper."""
    p = tmp_path / "sample.bin"
    p.write_bytes(b"ihds_balance")
    assert sha256_file(p) == hashlib.sha256(b"ihds_balance").hexdigest()

    assert opt_str(None) is None
    assert opt_str("   ") is None
    assert opt_str("  abc ") == "abc"

    assert opt_float(None) is None
    assert opt_float(" NA ") is None
    assert opt_float(" 3.25 ") == pytest.approx(3.25)

    assert opt_int("") is None
    assert opt_int("42.0") == 42
    with pytest.raises(ValueError, match="Expected integral value"):
        opt_int("42.5")

    assert opt_bool(None) is None
    assert opt_bool("") is None
    assert opt_bool("Yes") is True
    assert opt_bool("0") is False
    with pytest.raises(ValueError, match="Unexpected boolean token"):
        opt_bool("maybe")

    raw = b"\xef\xbb\xbf# comment line\na\tb\n1\t2\n\n3\t4\n"
    assert read_tsv_records(raw) == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}]


