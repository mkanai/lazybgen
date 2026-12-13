"""The embedded sample-ID block of a remote BGEN, at open.

A remote open kept the block's bytes (so ``samples`` needs no second fetch), but
read them through the 1 MiB sequential buffer, one refill (and one round trip,
plus the handle's readahead past it) per MiB: about four sequential requests for
the 7.5 MB block of a 500k-sample file. And it read them even when a .sample
file was given, which makes the embedded IDs unused, only to drop them.

Now a reader given a .sample file fetches nothing of the block beyond what the
header read already brought in, and one without fetches the part its handle does
not already hold as exact byte ranges. The fixture's block (about 3.4 MB) is
larger than the first fetch (1 MiB buffer plus 1 MiB readahead), so both cases
are visible in the recorded requests. These tests drive the fsspec transport,
whose handle reads the tail; obstore fetches it as exact ranges.
"""

import io
import struct

import numpy as np
import pytest
from _bgen_writer import write_v12
from lazybgen.reader import BgenReader

N_SAMPLES = 400_000
MIB = 1024 * 1024


@pytest.fixture(scope="module")
def big_block_bgen(tmp_path_factory):
    path = tmp_path_factory.mktemp("bigblock") / "big.bgen"
    zeros = np.zeros(N_SAMPLES, dtype=np.int64)
    miss = np.zeros(N_SAMPLES, dtype=bool)
    write_v12(path, [(zeros + 255, zeros, miss), (zeros, zeros + 255, miss)], bits=8)
    data = path.read_bytes()
    # The variant data starts at offset + 4; the sample block ends there.
    block_end = struct.unpack("<I", data[:4])[0] + 4
    assert block_end > 3 * MIB
    return path, data, block_end


class _RecordingHandle(io.BytesIO):
    reads = None

    def read(self, size=-1):
        start = self.tell()
        out = super().read(size)
        type(self).reads.append((start, start + len(out)))
        return out


class _RecordingFileSystem:
    """fsspec-shaped stand-in whose handle reads ahead as ObstoreFile and
    fsspec's readahead cache do, recording what actually crosses the wire."""

    payload = b""
    wire = []
    calls = []
    read_cap = None  # a handle that returns at most this many bytes per read

    def __init__(self, **kwargs):
        pass

    def info(self, path):
        return {"size": len(type(self).payload), "name": path}

    def open(self, path, mode="rb", block_size=None, **kwargs):
        cls = type(self)
        block = block_size or MIB

        class Handle:
            """Serves from its window; a miss fetches [pos, pos + n + block)."""

            def __init__(self):
                self.pos, self.start, self.buf, self.closed = 0, 0, b"", False

            def seek(self, offset, whence=0):
                self.pos = offset
                return offset

            def tell(self):
                return self.pos

            def read(self, n=-1):
                end = len(cls.payload) if n is None or n < 0 else min(self.pos + n, len(cls.payload))
                if not (self.start <= self.pos and end <= self.start + len(self.buf)):
                    fetch_end = min(len(cls.payload), end + block)
                    cls.wire.append(("get", self.pos, fetch_end))
                    self.start, self.buf = self.pos, cls.payload[self.pos : fetch_end]
                if cls.read_cap is not None:
                    end = min(end, self.pos + cls.read_cap)
                out = self.buf[self.pos - self.start : end - self.start]
                self.pos += len(out)
                return out

            def close(self):
                self.closed = True

        return Handle()

    def cat_ranges(self, paths, starts, ends, **kwargs):
        cls = type(self)
        cls.calls.append(len(starts))
        for s, e in zip(starts, ends):
            cls.wire.append(("range", s, e))
        return [cls.payload[s:e] for s, e in zip(starts, ends)]


@pytest.fixture
def stand_in(monkeypatch, big_block_bgen):
    gcsfs = pytest.importorskip("gcsfs")
    path, data, block_end = big_block_bgen
    _RecordingFileSystem.payload = data
    _RecordingFileSystem.wire = []
    _RecordingFileSystem.calls = []
    _RecordingFileSystem.read_cap = None
    monkeypatch.setattr(gcsfs, "GCSFileSystem", _RecordingFileSystem)
    yield path, block_end, _RecordingFileSystem.wire


def _open(path, **kwargs):
    return BgenReader("gs://stand-in-bucket/big.bgen", bgi_path=str(path) + ".bgi", remote_backend="fsspec", **kwargs)


def test_with_a_sample_file_the_embedded_block_is_not_fetched(stand_in, tmp_path):
    path, block_end, wire = stand_in
    sample = tmp_path / "big.sample"
    sample.write_text("ID_1 ID_2 missing\n0 0 0\n" + "".join(f"x{i} x{i} 0\n" for i in range(N_SAMPLES)))

    reader = _open(path, sample_path=str(sample))
    # Only the header's first fetch; nothing of the block past it.
    assert wire == [("get", 0, 2 * MIB)], wire
    assert reader.samples[:2] == ["x0", "x1"]
    reader.close()


def test_without_a_sample_file_the_rest_of_the_block_is_read_in_large_pieces(stand_in):
    """On fsspec the rest of the block goes through the open handle (whose
    reads are tied to the object it opened), in pieces of up to 8 MiB: one
    request each instead of one per 1 MiB buffer refill."""
    path, block_end, wire = stand_in
    reader = _open(path)
    open_wire = list(wire)
    assert open_wire[0] == ("get", 0, 2 * MIB), open_wire
    rest = open_wire[1:]
    assert all(kind == "get" for kind, _, _ in rest), open_wire
    assert _RecordingFileSystem.calls == [], "no ranged GET outside the handle"
    # The handle already held [0, 2 MiB) from the header's read.
    assert rest[0][1] == 2 * MIB
    assert all(a[2] >= b[1] for a, b in zip(rest, rest[1:]))
    assert rest[-1][2] >= block_end
    # Each piece is at most 8 MiB plus the handle's 1 MiB readahead.
    assert all(e - s <= 9 * MIB for _, s, e in rest)
    assert len(rest) <= -(-(block_end - 2 * MIB) // (8 * MIB))

    ids = reader.samples
    assert len(ids) == N_SAMPLES and ids[0] == "s0" and ids[-1] == f"s{N_SAMPLES - 1}"
    # The IDs were kept at open: reading them fetched nothing more.
    assert wire == open_wire
    reader.close()


def test_a_handle_that_returns_short_reads_still_opens(stand_in):
    """A short read from the handle is not the end of the block: the rest is
    fetched like any other part of it."""
    path, block_end, wire = stand_in
    _RecordingFileSystem.read_cap = 64 * 1024
    reader = _open(path)
    ids = reader.samples
    assert len(ids) == N_SAMPLES and ids[-1] == f"s{N_SAMPLES - 1}"
    reader.close()
