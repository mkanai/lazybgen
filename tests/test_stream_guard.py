"""A streamed decode behaves like the chunked one on its error paths and when closed mid-load.

Streamed decodes (whole file, region, variant filter on a memory-mapped local
file) build the variant-info frame in Python while their workers still read the
file mapping, and they meet index and record errors in a different order from
the chunked path. These tests pin that:

* a failed streamed load raises the same error as the chunked path and leaves
  the same dosage stats behind;
* a failed region load does not keep a read lock on the .bgi;
* close() during the frame build, from the loading thread or another one, waits
  for the decode instead of unmapping the file under the workers.
"""

import shutil
import sqlite3
import sys
import threading

import numpy as np
import pytest

from lazybgen import BgenReader

FIXTURE = "example.16bits.bgen"
CHROM = "01"


def _copy(tmp_path, data_dir):
    bgen = tmp_path / FIXTURE
    shutil.copy(data_dir / FIXTURE, bgen)
    shutil.copy(data_dir / (FIXTURE + ".bgi"), str(bgen) + ".bgi")
    return bgen


def _offsets(bgi):
    with sqlite3.connect(str(bgi)) as con:
        return [r[0] for r in con.execute("SELECT file_start_position FROM Variant ORDER BY file_start_position")]


def _corrupt(bgi, sql, offsets):
    with sqlite3.connect(str(bgi)) as con:
        for off in offsets:
            con.execute(sql, (off,))


def _load_error(bgen, chunked, **kwargs):
    """The exception a 4-thread load raises; chunked forces the non-streamed path."""
    reader = BgenReader(str(bgen), num_threads=4)
    try:
        if chunked:
            kwargs["progress_callback"] = lambda _n: None
        with pytest.raises(Exception) as excinfo:
            reader.load_variants(**kwargs)
        return type(excinfo.value), str(excinfo.value), reader.last_dosage_stats
    finally:
        reader.close()


@pytest.mark.parametrize("kwargs", [{}, {"region_chrom": CHROM}], ids=["whole_file", "region"])
def test_two_bad_index_rows_raise_the_chunked_error(tmp_path, data_dir, kwargs):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    offsets = _offsets(bgi)
    with sqlite3.connect(bgi) as con:
        first_scanned = con.execute("SELECT file_start_position FROM Variant").fetchone()[0]
    # The fixture's index stores rows out of file order: a storage-order scan
    # meets first_scanned before the file's first record.
    assert first_scanned != offsets[0]
    _corrupt(bgi, "UPDATE Variant SET size_in_bytes = 0 WHERE file_start_position = ?", [offsets[0], first_scanned])
    # A streamed decode meets index and record errors in its own order, so
    # only the kind of error is the chunked path's.
    assert _load_error(bgen, False, **kwargs)[0] == _load_error(bgen, True, **kwargs)[0]


@pytest.mark.parametrize("kwargs", [{}, {"region_chrom": CHROM}], ids=["whole_file", "region"])
def test_short_record_then_zero_size_raises_the_chunked_error(tmp_path, data_dir, kwargs):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    offsets = _offsets(bgi)
    _corrupt(bgi, "UPDATE Variant SET size_in_bytes = 1 WHERE file_start_position = ?", [offsets[1]])
    _corrupt(bgi, "UPDATE Variant SET size_in_bytes = 0 WHERE file_start_position = ?", [offsets[-2]])
    # A streamed decode meets index and record errors in its own order, so
    # only the kind of error is the chunked path's.
    assert _load_error(bgen, False, **kwargs)[0] == _load_error(bgen, True, **kwargs)[0]


def test_frame_error_keeps_the_dosage_stats(tmp_path, data_dir):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    with sqlite3.connect(bgi) as con:
        con.execute("UPDATE Variant SET rsid = CAST(X'FF' AS TEXT) WHERE file_start_position = ?", (_offsets(bgi)[5],))
    streamed = _load_error(bgen, False)
    chunked = _load_error(bgen, True)
    assert streamed == chunked
    assert streamed[2] is not None


def test_failed_region_load_releases_the_index(tmp_path, data_dir):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    offsets = _offsets(bgi)
    _corrupt(bgi, "UPDATE Variant SET size_in_bytes = 0 WHERE file_start_position = ?", [offsets[len(offsets) // 2]])
    reader = BgenReader(str(bgen), num_threads=4)
    try:
        with pytest.raises(RuntimeError):
            reader.load_variants(region_chrom=CHROM)
        con = sqlite3.connect(bgi, timeout=0)
        try:
            con.execute("UPDATE Variant SET size_in_bytes = size_in_bytes WHERE file_start_position = ?", (offsets[0],))
            con.commit()  # "database is locked" if the reader still holds a read transaction
        finally:
            con.close()
    finally:
        reader.close()


def _close_during_frame_build(action):
    """Run action() once, from inside the streamed decode's frame build."""
    fired = []

    def hook(frame, event, arg):
        if (
            not fired
            and event == "call"
            and frame.f_code.co_name == "__init__"
            and frame.f_code.co_filename.replace("\\", "/").endswith("pandas/core/frame.py")
        ):
            fired.append(True)
            action()

    return fired, hook


@pytest.mark.parametrize("kwargs", [{}, {"region_chrom": CHROM}], ids=["whole_file", "region"])
@pytest.mark.parametrize("where", ["same_thread", "other_thread"])
def test_close_during_a_streamed_load_waits_for_it(data_dir, kwargs, where):
    path = str(data_dir / FIXTURE)
    expected = BgenReader(path, num_threads=1).load_variants(**kwargs)
    reader = BgenReader(path, num_threads=4)
    closer = threading.Thread(target=reader.close)
    observed = {}

    def action():
        if where == "same_thread":
            # A close() from inside the reader's own load raises instead of
            # being deferred; the load fails with it and the reader stays open.
            with pytest.raises(RuntimeError, match="re-entrantly"):
                reader.close()
            observed["refused"] = True
        else:
            closer.start()
            closer.join(0.3)
            observed["closer_blocked"] = closer.is_alive()

    fired, hook = _close_during_frame_build(action)
    sys.setprofile(hook)
    try:
        dosages, info = reader.load_variants(**kwargs)
    finally:
        sys.setprofile(None)
    assert fired, "the frame build did not run during the decode"
    if where == "other_thread":
        assert observed["closer_blocked"], "close() from another thread did not wait for the decode"
        closer.join(5)
        assert not closer.is_alive()
    else:
        assert observed["refused"]
    np.testing.assert_array_equal(dosages, expected[0])
    assert info.equals(expected[1])
    if where == "other_thread":
        with pytest.raises(ValueError, match="closed"):
            reader.load_variants(**kwargs)
    else:
        reader.close()


def test_reentrant_load_during_a_streamed_load_is_refused(data_dir):
    reader = BgenReader(str(data_dir / FIXTURE), num_threads=4)
    errors = []

    def action():
        try:
            reader.load_variants(region_chrom=CHROM)
        except RuntimeError as e:
            errors.append(str(e))

    fired, hook = _close_during_frame_build(action)
    sys.setprofile(hook)
    try:
        reader.load_variants()
    finally:
        sys.setprofile(None)
        reader.close()
    assert fired and errors and "re-entrantly" in errors[0]


class _OneShot(Exception):
    pass


@pytest.mark.parametrize("kwargs", [{}, {"region_chrom": CHROM}], ids=["whole_file", "region"])
def test_one_shot_frame_error_propagates_with_stats(data_dir, kwargs):
    """An error raised once during the frame build (a timeout signal, say) is
    raised, not retried away, and the successful decode's stats are kept."""
    reader = BgenReader(str(data_dir / FIXTURE), num_threads=4)

    def action():
        raise _OneShot("timeout")

    fired, hook = _close_during_frame_build(action)
    sys.setprofile(hook)
    try:
        with pytest.raises(_OneShot):
            reader.load_variants(**kwargs)
    finally:
        sys.setprofile(None)
    assert fired == [True]
    assert reader.last_dosage_stats is not None
    reader.close()


def test_reinit_during_a_streamed_load_is_refused(data_dir):
    path = str(data_dir / FIXTURE)
    reader = BgenReader(path, num_threads=4)

    def action():
        reader.__init__(path, num_threads=4)

    fired, hook = _close_during_frame_build(action)
    sys.setprofile(hook)
    try:
        with pytest.raises(RuntimeError, match="already initialized"):
            reader.load_variants()
    finally:
        sys.setprofile(None)
        reader.close()
    assert fired


def test_region_index_detection(tmp_path, data_dir):
    import _bgen_writer

    count_plan = (
        "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM Variant "
        "WHERE chromosome = '01' AND position >= 1005 AND position <= 1030"
    )
    # bgenix indexes key the Variant table on (chromosome, position, ...), so
    # the region count is an index search.
    with sqlite3.connect(str(data_dir / (FIXTURE + ".bgi"))) as con:
        assert " ".join(r[3] for r in con.execute(count_plan)).startswith("SEARCH")
    columns = [(np.full(6, 128 + v), np.zeros(6, int), np.zeros(6, bool)) for v in range(40)]
    plain = tmp_path / "plain.bgen"
    _bgen_writer.write_v12(str(plain), columns, bits=8)
    # The writer's table has no index: a region load must still match the
    # serial result (it reads its rows once and streams their decode).
    with sqlite3.connect(str(plain) + ".bgi") as con:
        plan = " ".join(r[3] for r in con.execute(count_plan))
    assert plan.startswith("SCAN")
    kw = {"region_chrom": "01", "region_start": 1005, "region_end": 1030}
    streamed = BgenReader(str(plain), num_threads=4).load_variants(**kw)
    serial = BgenReader(str(plain), num_threads=1).load_variants(**kw)
    np.testing.assert_array_equal(streamed[0], serial[0])
    assert streamed[1].equals(serial[1]) and streamed[0].shape == (6, 26)


def test_interrupt_in_frame_build_survives_a_failed_decode(tmp_path, data_dir):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    with sqlite3.connect(bgi) as con:
        off, size = con.execute(
            "SELECT file_start_position, size_in_bytes FROM Variant ORDER BY file_start_position DESC LIMIT 1"
        ).fetchone()
    with open(bgen, "r+b") as f:  # corrupt the last record's compressed payload
        f.seek(off + size - 64)
        f.write(b"\xff" * 48)
    reader = BgenReader(str(bgen), num_threads=4)

    def action():
        raise KeyboardInterrupt

    fired, hook = _close_during_frame_build(action)
    sys.setprofile(hook)
    try:
        with pytest.raises(KeyboardInterrupt):
            reader.load_variants()
    finally:
        sys.setprofile(None)
        reader.close()
    assert fired


def test_a_reader_is_initialized_once(data_dir):
    path = str(data_dir / FIXTURE)
    reader = BgenReader(path, num_threads=4)
    with pytest.raises(RuntimeError, match="already initialized"):
        reader.__init__(path, num_threads=4)
    assert reader.load_variants(region_chrom=CHROM)[0].shape[1] == 199
    reader.close()


def test_empty_region_matches_the_chunked_result(data_dir):
    path = str(data_dir / FIXTURE)
    kw = {"region_chrom": CHROM, "region_start": 5, "region_end": 6}
    fast = BgenReader(path, num_threads=4)
    slow = BgenReader(path, num_threads=1)
    a, b = fast.load_variants(**kw), slow.load_variants(**kw)
    assert a[0].shape == b[0].shape == (500, 0) and a[0].dtype == b[0].dtype
    assert a[1].equals(b[1]) and list(a[1].dtypes) == list(b[1].dtypes)
    assert fast.last_dosage_stats == slow.last_dosage_stats


def test_chromosome_only_index_loads_regions_correctly(tmp_path, data_dir):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    with sqlite3.connect(bgi) as con:
        con.executescript(
            "CREATE TABLE V2 AS SELECT * FROM Variant; DROP TABLE Variant; "
            "ALTER TABLE V2 RENAME TO Variant; CREATE INDEX by_chrom ON Variant(chromosome);"
        )
        plan = " ".join(
            r[3]
            for r in con.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM Variant "
                "WHERE chromosome = '01' AND position >= 1 AND position <= 5000"
            )
        )
    assert "chromosome=?" in plan and "position" not in plan
    kw = {"region_chrom": CHROM, "region_start": 1, "region_end": 50000}
    streamed = BgenReader(str(bgen), num_threads=4).load_variants(**kw)
    serial = BgenReader(str(bgen), num_threads=1).load_variants(**kw)
    np.testing.assert_array_equal(streamed[0], serial[0])
    assert streamed[1].equals(serial[1]) and streamed[0].shape[1] > 2


def test_filter_positions_may_come_from_a_generator_over_the_same_reader(data_dir):
    path = str(data_dir / FIXTURE)
    reader = BgenReader(path, num_threads=4)
    _, info = reader.load_variants(region_chrom=CHROM, region_start=1, region_end=3001)
    rows = info[["pos", "ref", "alt"]].values.tolist()
    assert len(rows) >= 2

    def positions():
        # Reads the same reader while the filter is being consumed.
        reader.load_variants(region_chrom=CHROM, region_start=1, region_end=2)
        for p, _, _ in rows:
            yield int(p)

    flt = {
        "chromosome": CHROM,
        "positions": positions(),
        "allele1": [r[1] for r in rows],
        "allele2": [r[2] for r in rows],
    }
    dosages, got = reader.load_variants(variant_filter=flt)
    assert dosages.shape[1] == len(rows)
    reader.close()


def test_position_only_index_takes_the_single_query_path(tmp_path, data_dir):
    bgen = _copy(tmp_path, data_dir)
    bgi = str(bgen) + ".bgi"
    with sqlite3.connect(bgi) as con:
        con.executescript(
            "CREATE TABLE V2 AS SELECT * FROM Variant; DROP TABLE Variant; "
            "ALTER TABLE V2 RENAME TO Variant; CREATE INDEX by_pos ON Variant(position);"
        )
    kw = {"region_chrom": CHROM, "region_start": 1, "region_end": 50000}
    streamed = BgenReader(str(bgen), num_threads=4).load_variants(**kw)
    serial = BgenReader(str(bgen), num_threads=1).load_variants(**kw)
    np.testing.assert_array_equal(streamed[0], serial[0])
    assert streamed[1].equals(serial[1])


def test_filter_generator_reusing_one_numpy_scalar(data_dir):
    path = str(data_dir / FIXTURE)
    _, info = BgenReader(path, num_threads=1).load_variants(region_chrom=CHROM, region_start=1, region_end=3001)
    rows = info[["pos", "ref", "alt"]].values.tolist()
    box = np.zeros((), dtype=np.uint32)

    def positions():
        for p, _, _ in rows:
            box[()] = int(p)  # the same object every time, as a reused buffer would be
            yield box

    def flt():
        return {
            "chromosome": CHROM,
            "positions": positions(),
            "allele1": [r[1] for r in rows],
            "allele2": [r[2] for r in rows],
        }

    parallel = BgenReader(path, num_threads=4).load_variants(variant_filter=flt())
    serial = BgenReader(path, num_threads=1).load_variants(variant_filter=flt())
    np.testing.assert_array_equal(parallel[0], serial[0])
    assert list(parallel[1]["rsid"]) == list(serial[1]["rsid"]) == list(info["rsid"])


def test_malformed_filter_raises_as_the_serial_path(data_dir):
    path = str(data_dir / FIXTURE)
    bad = {"positions": [1001], "allele1": None, "allele2": ["G"]}  # no chromosome
    errors = []
    for n in (4, 1):
        with pytest.raises(Exception) as e:
            BgenReader(path, num_threads=n).load_variants(variant_filter=dict(bad))
        errors.append(type(e.value))
    assert errors[0] is errors[1] is KeyError


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_dtype_is_resolved_once_per_load(data_dir):
    # NumPy resolves an object with a dtype attribute through that attribute,
    # which may answer differently on each look. The load must allocate and
    # write with the dtype it checked, whatever later looks would say.
    class Shifty:
        looks = 0

        @property
        def dtype(self):
            Shifty.looks += 1
            return np.dtype(np.float64) if Shifty.looks == 1 else np.dtype(np.float16)

    with BgenReader(str(data_dir / FIXTURE), num_threads=4) as reader:
        expected, _ = reader.load_variants(dtype=np.float64)
        got, _ = reader.load_variants(dtype=Shifty())
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, expected)


def test_initialization_is_reserved_before_io_and_released_on_failure(data_dir, tmp_path):
    path = str(data_dir / FIXTURE)
    reader = BgenReader.__new__(BgenReader)
    # A failed attempt releases the reservation, so the reader can be opened.
    with pytest.raises(FileNotFoundError):
        reader.__init__(str(tmp_path / "missing.bgen"))
    reader.__init__(path, num_threads=4)
    reader.close()

    # A second call that starts while the first is still running is refused.
    class Probe(BgenReader):
        def _check_sample_file(self, sample_path):
            with pytest.raises(RuntimeError, match="already initialized"):
                self.__init__(path)
            return super()._check_sample_file(sample_path)

    Probe(str(data_dir / "data.bgen"), sample_path=str(data_dir / "data.sample")).close()
