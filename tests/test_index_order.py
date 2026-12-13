"""A whole-file load returns the variants in file order, whatever the index's key order.

A bgenix ``.bgi`` keeps its Variant table WITHOUT ROWID under the primary key
(chromosome, position, rsid, allele1, allele2, file_start_position), so a plain
scan of the table yields key order, not file order. The two differ for an
unsorted BGEN, for chromosome names that do not sort as text the way they are
laid out ('10' < '2'), and for multiallelic sites at one position. The
parallel whole-file load must still return every variant once, in file order,
exactly as the serial load does.
"""

import shutil
import sqlite3

import numpy as np
import pytest

from lazybgen import load_bgen

FIXTURE = "example.16bits.bgen"
ROW_QUERY = (
    "SELECT file_start_position, size_in_bytes, chromosome, position, "
    "rsid, number_of_alleles, allele1, allele2 FROM Variant"
)


def _key_order_offsets(bgi):
    with sqlite3.connect(str(bgi)) as con:
        return [row[0] for row in con.execute(ROW_QUERY)]


def _file_order_rows(bgi):
    with sqlite3.connect(str(bgi)) as con:
        return con.execute(
            "SELECT position, rsid FROM Variant ORDER BY file_start_position"
        ).fetchall()


def _assert_same(a, b):
    assert a[0].dtype == b[0].dtype and a[0].shape == b[0].shape
    assert a[0].tobytes() == b[0].tobytes()
    assert a[1].equals(b[1])
    assert list(a[2]) == list(b[2])


def test_fixture_key_order_is_not_file_order(data_dir):
    offsets = _key_order_offsets(data_dir / (FIXTURE + ".bgi"))
    assert any(b < a for a, b in zip(offsets, offsets[1:]))


@pytest.mark.parametrize("num_threads", [2, 4, 8])
def test_full_load_is_in_file_order(data_dir, num_threads):
    path = data_dir / FIXTURE
    dosages, info, _ = load_bgen(str(path), nan_action="warn", num_threads=num_threads)
    rows = _file_order_rows(data_dir / (FIXTURE + ".bgi"))
    assert list(zip(info["pos"].astype(int), info["rsid"])) == [(int(p), r) for p, r in rows]
    serial = load_bgen(str(path), nan_action="warn", num_threads=1)
    _assert_same((dosages, info, _), serial)


def _rekeyed_copy(tmp_path, data_dir, ranks):
    """Copy the fixture with each row's chromosome renamed so key order follows ranks."""
    bgen = tmp_path / FIXTURE
    bgi = tmp_path / (FIXTURE + ".bgi")
    shutil.copy(data_dir / FIXTURE, bgen)
    shutil.copy(data_dir / (FIXTURE + ".bgi"), bgi)
    with sqlite3.connect(str(bgi)) as con:
        offsets = [r[0] for r in con.execute("SELECT file_start_position FROM Variant ORDER BY file_start_position")]
        assert len(offsets) == len(ranks)
        for rank, offset in zip(ranks, offsets):
            con.execute(
                "UPDATE Variant SET chromosome = ? WHERE file_start_position = ?",
                (f"c{int(rank):05d}", offset),
            )
    return bgen


@pytest.mark.parametrize("order", ["reversed", "halves", "shuffled", "last_two_swapped"])
@pytest.mark.parametrize("num_threads", [2, 3, 8])
def test_rekeyed_index_loads_in_file_order(tmp_path, data_dir, order, num_threads):
    n = len(_key_order_offsets(data_dir / (FIXTURE + ".bgi")))
    ranks = {
        "reversed": np.arange(n)[::-1],
        "halves": np.r_[n // 2 : n, 0 : n // 2],
        "shuffled": np.random.default_rng(0).permutation(n),
        "last_two_swapped": np.r_[0 : n - 2, n - 1, n - 2],
    }[order]
    bgen = _rekeyed_copy(tmp_path, data_dir, ranks)
    offsets = _key_order_offsets(str(bgen) + ".bgi")
    assert offsets != sorted(offsets)
    parallel = load_bgen(str(bgen), nan_action="warn", num_threads=num_threads)
    serial = load_bgen(str(bgen), nan_action="warn", num_threads=1)
    _assert_same(parallel, serial)
    expected = [f"c{int(r):05d}" for r in ranks]
    assert list(parallel[1]["chrom"]) == expected
