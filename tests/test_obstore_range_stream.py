"""The streamed remote read (range_stream + stream_inflate_decode), without a network.

A remote reader over the obstore transport keeps a window of range requests in
flight across the whole selection and decodes each request where it landed, in
whatever order requests finish. These tests shrink the limits so a small fixture
spans many requests, make requests finish out of order, and check that the
result is exactly a local read's, that errors and interrupts surface as
themselves, and that the bounds on requests in flight hold.
"""

import random
import sys
import threading
import time

import numpy as np
import pytest
from lazybgen.reader import BgenReader

from lazybgen import obstore_backend

from test_obstore_remote_reads import (  # noqa: F401  (fixture)
    LOCAL_BGEN,
    _open_remote,
    stand_in_obstore,
)

MAX_REQUESTS = 4


@pytest.fixture
def small_limits(monkeypatch):
    """Requests of 4 KiB, 4 in flight, a 8-16 KiB window and 32 KiB held, so the
    fixture's records span many requests and every bound is reached."""
    limits = (4096, MAX_REQUESTS, 8192, 16384, 32768)
    monkeypatch.setattr(obstore_backend, "_stream_limits", lambda: limits)
    return limits


@pytest.fixture
def out_of_order(stand_in_obstore, monkeypatch):  # noqa: F811
    """Each streamed request sleeps a random few milliseconds, so they finish
    out of order; records the most requests ever in flight at once."""
    import obstore

    original = obstore.get_range
    rng = random.Random(7)
    lock = threading.Lock()
    state = {"now": 0, "max": 0}

    def slow(*args, **kwargs):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            delay = rng.random() * 0.004
        try:
            time.sleep(delay)
            return original(*args, **kwargs)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(obstore, "get_range", slow)
    return state


def _local(**kwargs):
    with BgenReader(str(LOCAL_BGEN)) as local:
        return local.load_variants(**kwargs)


def _assert_same(got, expected):
    np.testing.assert_array_equal(got[0], expected[0])  # NaNs compare equal
    assert got[1].equals(expected[1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_streamed_read_matches_a_local_read(small_limits, out_of_order, dtype):
    reader = _open_remote()
    try:
        got = reader.load_variants(dtype=dtype)
    finally:
        reader.close()
    _assert_same(got, _local(dtype=dtype))
    assert out_of_order["max"] > 1, "requests never overlapped"


def test_in_flight_requests_stay_within_the_limit(small_limits, out_of_order):
    with _open_remote() as reader:
        reader.load_variants(dtype=np.float32)
    assert out_of_order["max"] <= MAX_REQUESTS


def test_a_sample_filter_streams_the_same_values(small_limits, out_of_order):
    indices = np.array([7, 0, 3, 3, 100], dtype=np.int32)
    with _open_remote() as reader:
        got = reader.load_variants(sample_indices=indices, dtype=np.float64)
    _assert_same(got, _local(sample_indices=indices, dtype=np.float64))


def test_a_region_streams_the_same_values(small_limits, out_of_order):
    with BgenReader(str(LOCAL_BGEN)) as local:
        chrom = local.load_variants(dtype=np.float32)[1]["chrom"].iloc[0]
        expected = local.load_variants(region_chrom=chrom, region_start=1, region_end=40000)
    with _open_remote() as reader:
        got = reader.load_variants(region_chrom=chrom, region_start=1, region_end=40000)
    assert got[0].shape[1] > 2
    _assert_same(got, expected)


def test_reversed_and_repeated_rows_stream_the_same_values(small_limits, out_of_order):
    """A filter that lists rows out of file order and more than once."""
    with BgenReader(str(LOCAL_BGEN)) as local:
        info = local.load_variants(dtype=np.float32)[1]
    rows = info.iloc[[30, 5, 30, 12, 5, 90, 2]]
    variant_filter = {
        "chromosome": rows["chrom"].iloc[0],
        "positions": list(rows["pos"]),
        "allele1": list(rows["ref"]),
        "allele2": list(rows["alt"]),
    }
    expected = _local(variant_filter=variant_filter, dtype=np.float64)
    with _open_remote() as reader:
        got = reader.load_variants(variant_filter=variant_filter, dtype=np.float64)
    _assert_same(got, expected)


def test_one_decode_thread_still_streams(small_limits, out_of_order):
    """The block decoder with a single worker streams too (num_threads=1 in the
    constructor selects the per-variant decoder instead, so set it here)."""
    with _open_remote() as reader:
        reader.set_decompressor_type("parallel", 1)
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))
    assert out_of_order["max"] > 1, "requests never overlapped"


def test_iter_variants_streams_each_block(small_limits, out_of_order):
    expected = _local(dtype=np.float64)[0]
    with _open_remote() as reader:
        columns = [d for _, d in reader.iter_variants(dtype=np.float64, block_size=17)]
    np.testing.assert_array_equal(np.column_stack(columns), expected)


def test_a_failed_request_mid_stream_raises_and_the_reader_recovers(
    small_limits, stand_in_obstore, monkeypatch  # noqa: F811
):
    import obstore

    original = obstore.get_range
    count = {"n": 0}

    def fails_once(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 5:
            raise RuntimeError("range went away")
        return original(*args, **kwargs)

    with _open_remote() as reader:
        monkeypatch.setattr(obstore, "get_range", fails_once)
        with pytest.raises(RuntimeError, match="range went away"):
            reader.load_variants(dtype=np.float64)
        # The failed load leaves nothing behind: the next one completes.
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))


def test_an_interrupt_during_a_fetch_is_raised_as_itself(
    small_limits, stand_in_obstore, monkeypatch  # noqa: F811
):
    import obstore

    original = obstore.get_range
    count = {"n": 0}

    def interrupted(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    with _open_remote() as reader:
        monkeypatch.setattr(obstore, "get_range", interrupted)
        with pytest.raises(KeyboardInterrupt):
            reader.load_variants(dtype=np.float64)
        monkeypatch.setattr(obstore, "get_range", original)
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))


def test_a_finished_load_runs_no_python_in_cleanup(small_limits, stand_in_obstore, monkeypatch):  # noqa: F811
    """With nothing left in flight the stream is not closed through Python, so
    a signal that arrives during the decode is raised by the caller, not
    swallowed inside close()."""

    def interrupted_close(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(obstore_backend._RangeStream, "close", interrupted_close)
    with _open_remote() as reader:
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))


def test_an_interrupt_while_abandoning_a_stream_is_raised(
    small_limits, stand_in_obstore, monkeypatch  # noqa: F811
):
    import obstore

    original = obstore.get_range
    count = {"n": 0}

    def fails_once(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 2:
            raise RuntimeError("range went away")
        return original(*args, **kwargs)

    def interrupted_close(self):
        raise KeyboardInterrupt

    with _open_remote() as reader:
        monkeypatch.setattr(obstore, "get_range", fails_once)
        monkeypatch.setattr(obstore_backend._RangeStream, "close", interrupted_close)
        with pytest.raises(KeyboardInterrupt):
            reader.load_variants(dtype=np.float64)


def test_an_abandoned_stream_keeps_no_buffer_alive(small_limits, stand_in_obstore, monkeypatch):  # noqa: F811
    """After a failed load, every fetched buffer is freed by reference counting
    alone, once the requests still running have finished."""
    import gc
    import weakref

    import obstore

    original = obstore.get_range
    refs = []
    count = {"n": 0}

    class Buffer(bytearray):
        pass

    def tracked(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 6:
            raise RuntimeError("range went away")
        time.sleep(0.002)
        buf = Buffer(original(*args, **kwargs))
        refs.append(weakref.ref(buf))
        return buf

    gc.disable()
    try:
        with _open_remote() as reader:
            monkeypatch.setattr(obstore, "get_range", tracked)
            with pytest.raises(RuntimeError, match="range went away"):
                reader.load_variants(dtype=np.float64)
        deadline = time.monotonic() + 5
        while any(r() is not None for r in refs) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert refs and all(r() is None for r in refs)
    finally:
        gc.enable()


def test_a_progress_callback_streams_the_whole_selection(small_limits, stand_in_obstore, monkeypatch):  # noqa: F811
    """With a progress callback the load is still one stream (one range_stream
    for the selection, not one per chunk), and progress rises to the total."""
    opened = []
    original = obstore_backend.ObstoreFileSystem.range_stream

    def counting(self, url):
        opened.append(url)
        return original(self, url)

    monkeypatch.setattr(obstore_backend.ObstoreFileSystem, "range_stream", counting)
    seen = []
    with _open_remote() as reader:
        got = reader.load_variants(dtype=np.float64, progress_callback=seen.append)
    _assert_same(got, _local(dtype=np.float64))
    assert len(opened) == 1
    assert seen and seen[-1] == got[0].shape[1]
    assert seen == sorted(seen) and len(set(seen)) == len(seen)


def test_a_progress_callback_error_is_raised_as_itself(small_limits, stand_in_obstore):  # noqa: F811
    class Stop(Exception):
        pass

    def stop(done):
        raise Stop(done)

    with _open_remote() as reader:
        with pytest.raises(Stop):
            reader.load_variants(dtype=np.float64, progress_callback=stop)
        got = reader.load_variants(dtype=np.float64)  # the reader is still usable
    _assert_same(got, _local(dtype=np.float64))


def test_one_thread_from_the_constructor_streams(small_limits, out_of_order):
    """num_threads=1 selects the sequential decoder, but a remote reader still
    streams (one decode worker) instead of fetching one record per round trip."""
    from test_obstore_remote_reads import LOCAL_BGI, REMOTE_URL

    with BgenReader(REMOTE_URL, bgi_path=str(LOCAL_BGI), remote_backend="obstore", num_threads=1) as reader:
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))
    assert out_of_order["max"] > 1, "requests never overlapped"


def test_the_pool_is_wide_enough_for_the_window(monkeypatch):
    monkeypatch.setattr(obstore_backend, "_pool", None)
    monkeypatch.setattr(obstore_backend, "_stream_limits", lambda: (1, 40, 1, 1, 1))
    pool = obstore_backend._shared_pool()
    try:
        assert pool._max_workers >= 40
    finally:
        pool.shutdown(wait=False)


def test_stream_limits_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LAZYBGEN_REMOTE_REQUESTS", "12")
    monkeypatch.setenv("LAZYBGEN_REMOTE_REQUEST_MB", "2")
    monkeypatch.setenv("LAZYBGEN_REMOTE_WINDOW_MB", "32")
    monkeypatch.setenv("LAZYBGEN_REMOTE_INITIAL_WINDOW_MB", "64")
    monkeypatch.setenv("LAZYBGEN_REMOTE_HELD_MB", "8")
    mib = 1024 * 1024
    # The initial window never exceeds the window, nor the window what is held.
    assert obstore_backend._stream_limits() == (2 * mib, 12, 32 * mib, 32 * mib, 32 * mib)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_a_failure_after_successes_in_one_wait_keeps_no_buffer(stand_in_obstore, monkeypatch):  # noqa: F811
    """Successes collected in the same wait() as a failure are not kept alive by
    the raised exception's traceback, even while the exception is held."""
    import gc
    import weakref

    import obstore

    refs = []

    class Buffer(bytearray):
        pass

    def fetch(_store, _key, *, start, end=None, length=None):
        if start == 3:
            raise KeyboardInterrupt
        buf = Buffer(b"x" * 8)
        refs.append(weakref.ref(buf))
        return buf

    monkeypatch.setattr(obstore, "get_range", fetch)
    fs = obstore_backend.ObstoreFileSystem()
    gc.disable()
    try:
        stream = fs.range_stream(_open_remote.__globals__["REMOTE_URL"])
        for i in range(4):
            stream.submit(i, i, i + 8)
        deadline = time.monotonic() + 5
        while stream._finished.qsize() < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            while True:
                stream.wait(1.0)
        except KeyboardInterrupt as exc:
            held = exc  # noqa: F841  (kept on purpose)
        stream.close()
        del stream
        assert len(refs) == 3 and all(r() is None for r in refs)
    finally:
        gc.enable()


def test_a_request_in_flight_too_long_pauses_new_requests(small_limits, stand_in_obstore, monkeypatch):  # noqa: F811
    """On a slow link (requests taking seconds), once the oldest request has
    been in flight for over 10 s nothing new is issued until it lands, though
    slots are free and work is left; then the read completes correctly."""
    import obstore

    original = obstore.get_range
    lock = threading.Lock()
    starts = []
    marks = {}

    def fetch(*args, **kwargs):
        now = time.monotonic()
        with lock:
            starts.append(now)
            n = len(starts)
        if n == 1:  # the oldest: held past the threshold
            marks["t0"] = now
            time.sleep(11.0)
            marks["first_end"] = time.monotonic()
        elif "first_end" not in marks:
            time.sleep(3.5)  # slow, but each under the 10 s cut
        return original(*args, **kwargs)

    with _open_remote() as reader:
        monkeypatch.setattr(obstore, "get_range", fetch)
        got = reader.load_variants(dtype=np.float64)
    _assert_same(got, _local(dtype=np.float64))
    paused = [t for t in starts if marks["t0"] + 10.2 < t < marks["first_end"] - 0.02]
    assert not paused, f"{len(paused)} requests issued while the oldest was over 10 s old"
    assert any(t < marks["t0"] + 10.0 for t in starts[1:])  # it was busy before
    assert any(t >= marks["first_end"] - 0.02 for t in starts)  # and resumed after


def test_a_large_object_downloads_in_parallel_pieces(stand_in_obstore, monkeypatch, tmp_path):  # noqa: F811
    """An object over two pieces is fetched as ranged pieces, concurrently, each
    conditional on the ETag, and the file holds exactly the object's bytes."""
    import obstore

    payload = LOCAL_BGEN.read_bytes()
    piece = 4096
    monkeypatch.setattr(obstore_backend, "_DOWNLOAD_PIECE", piece)
    monkeypatch.setattr(obstore_backend, "_DOWNLOAD_IN_FLIGHT", 4)
    original = obstore.get
    lock = threading.Lock()
    state = {"now": 0, "max": 0, "n": 0, "pinned": 0}

    def slow(*args, options=None, **kwargs):
        with lock:
            state["now"] += 1
            state["n"] += 1
            state["pinned"] += bool((options or {}).get("if_match"))
            state["max"] = max(state["max"], state["now"])
        try:
            time.sleep(0.002)
            return original(*args, options=options, **kwargs)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(obstore, "get", slow)
    dest = tmp_path / "copy.bin"
    obstore_backend.ObstoreFileSystem().download(_open_remote.__globals__["REMOTE_URL"], str(dest))
    assert dest.read_bytes() == payload
    assert state["n"] == state["pinned"] == -(-len(payload) // piece)
    assert 1 < state["max"] <= 4


def test_a_failed_piece_fails_the_download(stand_in_obstore, monkeypatch, tmp_path):  # noqa: F811
    import obstore

    monkeypatch.setattr(obstore_backend, "_DOWNLOAD_PIECE", 4096)
    original = obstore.get
    count = {"n": 0}

    def fails(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:
            raise RuntimeError("piece went away")
        return original(*args, **kwargs)

    monkeypatch.setattr(obstore, "get", fails)
    with pytest.raises(RuntimeError, match="piece went away"):
        obstore_backend.ObstoreFileSystem().download(
            _open_remote.__globals__["REMOTE_URL"], str(tmp_path / "copy.bin"))


def test_a_file_replaced_during_a_download_fails_it(stand_in_obstore, monkeypatch, tmp_path):  # noqa: F811
    """Pieces are conditional on the ETag the size lookup saw."""
    fs = obstore_backend.ObstoreFileSystem()
    url = _open_remote.__globals__["REMOTE_URL"]
    monkeypatch.setattr(obstore_backend, "_DOWNLOAD_PIECE", 4096)
    fs._head(url)["e_tag"] = '"an-older-version"'
    with pytest.raises(RuntimeError, match="PreconditionError"):
        fs.download(url, str(tmp_path / "copy.bin"))


def test_progress_with_one_worker_and_everything_fetched_at_once(small_limits, stand_in_obstore, monkeypatch):  # noqa: F811
    """With one decode worker and the whole selection fetched at once (the
    drain after the fetch loop), progress still rises and ends at the total.
    (The fixture decodes too fast to show the 100 ms reports mid-drain.)"""
    from test_obstore_remote_reads import LOCAL_BGI, REMOTE_URL

    monkeypatch.setattr(obstore_backend, "_stream_limits", lambda: (4096, 64, 1 << 20, 1 << 20, 1 << 22))
    seen = []

    def slow_progress(done):
        seen.append(done)
        time.sleep(0.001)

    with BgenReader(REMOTE_URL, bgi_path=str(LOCAL_BGI), remote_backend="obstore", num_threads=1) as reader:
        got = reader.load_variants(dtype=np.float64, progress_callback=slow_progress)
    _assert_same(got, _local(dtype=np.float64))
    assert seen[-1] == got[0].shape[1]
    assert seen == sorted(seen)
