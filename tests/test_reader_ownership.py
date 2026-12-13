"""A load holds its reader from selecting its rows until its decode ends.

A remote fetch waits with the GIL released, and a progress callback or a
filter's generator runs the caller's code mid-load, so another thread (or the
caller) can call ``close()`` while a load still uses the native reader. Before,
nothing stopped that: the file reader could be freed under a fetch still
running on it.

These tests drive the real read path through a stand-in fsspec backend whose
reads can be held open, and check that close() from another thread waits for
the load, that an iterator holds the reader only while a block is being read,
that a close() or a load from inside the reader's own load (a progress
callback) is refused, and that a forked child is never stuck on a lock a
parent thread held.
"""

import io
import threading
from pathlib import Path

import numpy as np
import pytest
from lazybgen.reader import BgenReader

DATA_DIR = Path(__file__).parent / "data"
LOCAL_BGEN = DATA_DIR / "example.16bits.bgen"
LOCAL_BGI = DATA_DIR / "example.16bits.bgen.bgi"
OTHER_BGEN = DATA_DIR / "data.bgen"  # 5363 samples, against 500 above
REMOTE_URL = "gs://stand-in-bucket/example.16bits.bgen"
WAIT = 10.0


class _Gate:
    """Holds reads open once armed, and says when one is being held."""

    def __init__(self):
        self.armed = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def hold(self):
        if self.armed:
            self.entered.set()
            assert self.release.wait(WAIT), "the test never released the read"


class _GatedFile(io.BytesIO):
    gate = None

    def read(self, *args):
        type(self).gate.hold()
        return super().read(*args)


class _GatedFileSystem:
    """fsspec-shaped filesystem serving one local file, with gated reads."""

    payload = b""
    gate = None

    def __init__(self, **kwargs):
        pass

    def info(self, path):
        return {"size": len(type(self).payload), "name": path}

    def open(self, path, mode="rb", block_size=None, **kwargs):
        _GatedFile.gate = type(self).gate
        return _GatedFile(type(self).payload)

    def cat_ranges(self, paths, starts, ends, **kwargs):
        type(self).gate.hold()
        return [type(self).payload[s:e] for s, e in zip(starts, ends)]


@pytest.fixture
def gated_gcs(monkeypatch):
    gcsfs = pytest.importorskip("gcsfs")
    _GatedFileSystem.payload = LOCAL_BGEN.read_bytes()
    _GatedFileSystem.gate = _Gate()
    monkeypatch.setattr(gcsfs, "GCSFileSystem", _GatedFileSystem)
    yield _GatedFileSystem.gate
    _GatedFileSystem.gate.release.set()


def _open_remote():
    return BgenReader(REMOTE_URL, bgi_path=str(LOCAL_BGI), remote_backend="fsspec")


def _expected(**kwargs):
    with BgenReader(str(LOCAL_BGEN)) as local:
        return local.load_variants(**kwargs)[0]


def _assert_same(got, expected):
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_array_equal(got[~np.isnan(got)], expected[~np.isnan(expected)])


class _Runner(threading.Thread):
    """Runs fn in a thread, keeping its result or exception."""

    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn = fn
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the test
            self.error = e


def _start(fn):
    t = _Runner(fn)
    t.start()
    return t


POINT = {"region_chrom": "01", "region_start": 2000, "region_end": 2000}


@pytest.mark.parametrize("selection", [{}, POINT], ids=["batched", "one-range"])
def test_close_from_another_thread_waits_for_a_held_fetch(gated_gcs, selection):
    reader = _open_remote()
    gated_gcs.armed = True
    load = _start(lambda: reader.load_variants(**selection)[0])
    assert gated_gcs.entered.wait(WAIT), "the load never reached a fetch"

    closer = _start(reader.close)
    closer.join(0.3)
    assert closer.is_alive(), "close() returned while the load was still fetching"

    gated_gcs.release.set()
    load.join(WAIT)
    closer.join(WAIT)
    assert load.error is None, load.error
    _assert_same(load.result, _expected(**selection))
    with pytest.raises(ValueError, match="closed"):
        reader.load_variants()


def test_close_during_an_iterator_block_waits_and_ends_the_iteration(gated_gcs):
    reader = _open_remote()
    it = reader.iter_variants(block_size=50)
    first_info, _ = next(it)
    gated_gcs.armed = True

    # Drain the first block, then ask for the second, whose fetch is held.
    def rest():
        return [info for info, _ in it]

    consumer = _start(rest)
    assert gated_gcs.entered.wait(WAIT)
    closer = _start(reader.close)
    closer.join(0.3)
    assert closer.is_alive(), "close() returned while an iterator block was fetching"

    gated_gcs.release.set()
    consumer.join(WAIT)
    closer.join(WAIT)
    # The block being fetched completes; the next one finds the reader closed.
    assert isinstance(consumer.error, ValueError) and "closed" in str(consumer.error)


def test_a_paused_or_abandoned_iterator_holds_nothing():
    reader = BgenReader(str(LOCAL_BGEN))
    paused = reader.iter_variants(block_size=10)
    next(paused)
    abandoned = reader.iter_variants(block_size=10)
    next(abandoned)
    del abandoned

    closer = _start(reader.close)
    closer.join(WAIT)
    assert not closer.is_alive(), "close() waited on a paused iterator"
    with pytest.raises(ValueError, match="closed"):
        for _ in paused:
            pass


def test_a_filter_generator_may_read_the_same_reader():
    reader = BgenReader(str(LOCAL_BGEN))
    info = reader.load_variants()[1]

    def positions():
        # Converted before the load holds the reader, so this read is allowed.
        reader.load_variants(region_chrom="01", region_start=2000, region_end=2000)
        yield from (int(p) for p in info["pos"][:3])

    variant_filter = {
        "chromosome": str(info["chrom"].iloc[0]),
        "positions": positions(),
        "allele1": list(info["ref"][:3]),
        "allele2": list(info["alt"][:3]),
    }
    dosages, _ = reader.load_variants(variant_filter=variant_filter)
    assert dosages.shape[1] == 3
    reader.close()


def test_close_from_a_progress_callback_is_refused():
    """The callback runs inside the load, which still uses the file: close()
    there raises, and the reader stays open."""
    reader = BgenReader(str(LOCAL_BGEN), num_threads=1)

    def callback(done):
        if done == 2:
            reader.close()

    with pytest.raises(RuntimeError, match="re-entrantly"):
        reader.load_variants(progress_callback=callback)
    reader.load_variants(**POINT)
    reader.close()


def test_a_progress_callback_may_not_reenter_the_reader():
    reader = BgenReader(str(LOCAL_BGEN), num_threads=1)

    def callback(done):
        reader.load_variants(region_chrom="01", region_start=2000, region_end=2000)

    with pytest.raises(RuntimeError, match="re-entrantly"):
        reader.load_variants(progress_callback=callback)
    reader.close()


def _sample_file(path, ids):
    path.write_text("ID_1 ID_2 missing\n0 0 0\n" + "".join(f"{i} {i} 0\n" for i in ids))
    return str(path)


def test_resuming_an_iterator_from_another_loads_callback_is_refused():
    reader = BgenReader(str(LOCAL_BGEN), num_threads=1)
    it = reader.iter_variants(block_size=1)
    next(it)

    def callback(done):
        next(it)

    with pytest.raises(RuntimeError, match="re-entrantly"):
        reader.load_variants(region_chrom="01", region_start=2000, region_end=2000, progress_callback=callback)
    reader.close()


def _wait_child(pid, timeout):
    """'hung', or the child's exit code."""
    import os
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done_pid, status = os.waitpid(pid, os.WNOHANG)
        if done_pid:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.01)
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    return "hung"


def _child_reads(reader):
    """In a forked child: read, then exit 0 whatever the read raised (an
    inherited index connection may fail), so only a hang or a crash shows."""
    import os

    try:
        reader.load_variants(**POINT)
    except BaseException:  # noqa: BLE001 - the child reports only hangs and crashes
        pass
    os._exit(0)


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
def test_a_child_forked_during_a_load_is_not_stuck_on_the_parents_lock():
    import os

    reader = BgenReader(str(LOCAL_BGEN), num_threads=1)
    gate = _Gate()
    gate.armed = True

    def callback(done):
        if done == 1:
            gate.hold()

    load = _start(lambda: reader.load_variants(progress_callback=callback))
    assert gate.entered.wait(WAIT)
    pid = os.fork()
    if pid == 0:
        _child_reads(reader)
    try:
        assert _wait_child(pid, WAIT) == 0
    finally:
        gate.release.set()
        load.join(WAIT)
        reader.close()


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_child_forked_while_threads_contend_for_the_reader_never_hangs():
    """A child forked while parent threads hold or wait for the lock starts
    with a fresh one."""
    import os

    reader = BgenReader(str(LOCAL_BGEN))
    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            reader.load_variants(region_chrom="01", region_start=2000, region_end=2000)

    threads = [threading.Thread(target=hammer, daemon=True) for _ in range(4)]
    for th in threads:
        th.start()
    results = []
    try:
        for _ in range(60):
            pid = os.fork()
            if pid == 0:
                _child_reads(reader)
            results.append(_wait_child(pid, 5))
    finally:
        stop.set()
        for th in threads:
            th.join(WAIT)
        reader.close()
    assert results.count("hung") == 0, f"{results.count('hung')} of 60 forked children hung"
    assert all(r in (0, "hung") for r in results), f"forked children exited with {set(results)}"


class _EagerSampleCheck(BgenReader):
    def _check_sample_file(self, sample_path):
        self.samples  # noqa: B018 - the read is the point
        return super()._check_sample_file(sample_path)


def test_a_sample_file_hook_reading_samples_before_the_reader_exists_raises(tmp_path):
    sample = _sample_file(tmp_path / "s.sample", [f"A{i}" for i in range(500)])
    with pytest.raises(RuntimeError, match="not initialized"):
        _EagerSampleCheck(str(LOCAL_BGEN), sample_path=sample)


class _CrossThreadFileSystem(_GatedFileSystem):
    """cat_ranges hands work to another thread that reads the reader's sample
    IDs and waits for it, as an async backend's event loop might."""

    reader = None
    seen = []

    def cat_ranges(self, paths, starts, ends, **kwargs):
        cls = type(self)
        if cls.reader is not None and not cls.seen:
            worker = _start(lambda: cls.reader.samples)
            worker.join(WAIT)
            cls.seen.append(worker)
        return super().cat_ranges(paths, starts, ends, **kwargs)


def test_a_backend_thread_may_read_samples_during_a_fetch(monkeypatch):
    gcsfs = pytest.importorskip("gcsfs")
    _CrossThreadFileSystem.payload = LOCAL_BGEN.read_bytes()
    _CrossThreadFileSystem.gate = _Gate()
    _CrossThreadFileSystem.seen = []
    monkeypatch.setattr(gcsfs, "GCSFileSystem", _CrossThreadFileSystem)
    reader = _open_remote()
    _CrossThreadFileSystem.reader = reader
    try:
        load = _start(lambda: reader.load_variants()[0])
        load.join(WAIT)
        assert not load.is_alive(), "the load deadlocked on a backend thread reading samples"
        assert load.error is None, load.error
        worker = _CrossThreadFileSystem.seen[0]
        assert not worker.is_alive() and worker.error is None and len(worker.result) == 500
    finally:
        _CrossThreadFileSystem.reader = None
        reader.close()


def test_loads_after_a_pending_close_fail_without_waiting_for_the_running_load():
    """With close() waiting on a load, a new load or iterator block on another
    thread reports the close at once instead of waiting on the same lock (a
    callback of the running load may be waiting for it)."""
    import time

    reader = BgenReader(str(LOCAL_BGEN), num_threads=1)
    it = reader.iter_variants(block_size=1)
    next(it)
    results = {}

    def callback(done):
        if done != 1:
            return
        closer = _start(reader.close)
        deadline = time.monotonic() + WAIT
        while reader._closers_waiting() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        point = _start(lambda: reader.load_variants(region_chrom="01", region_start=2000, region_end=2000))
        block = _start(lambda: next(it))
        # Checked while the running load still holds the reader: a worker
        # that waited on it would still be alive here.
        point.join(WAIT)
        block.join(WAIT)
        results["alive"] = (point.is_alive(), block.is_alive())
        results["point"], results["block"] = point, block
        # The running load still sees its own configuration.
        results["decoder"] = reader.decompressor_type
        results["closer"] = closer

    # The running load itself completes: a close() from another thread waits
    # for it.
    reader.load_variants(progress_callback=callback)
    assert results["alive"] == (False, False), "a worker waited on the running load"
    for name in ("point", "block"):
        t = results[name]
        assert isinstance(t.error, ValueError) and "closed" in str(t.error)
    assert results["decoder"] == "sequential"
    results["closer"].join(WAIT)
    assert not results["closer"].is_alive()
    with pytest.raises(ValueError, match="closed"):
        reader.load_variants()


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
def test_an_inherited_remote_reader_is_refused_in_a_forked_child(gated_gcs):
    """A remote transport does not survive fork (obstore's runtime hangs, a
    handle may be mid-reopen): the child gets an error, never a fetch."""
    import os

    reader = _open_remote()
    reader.load_variants(**POINT)
    pid = os.fork()
    if pid == 0:
        try:
            reader.load_variants(**POINT)
            os._exit(2)
        except RuntimeError as e:
            reader.close()  # closes nothing of the parent's; must not raise
            os._exit(0 if "forked" in str(e) else 3)
        except BaseException:  # noqa: BLE001 - reported by exit code
            os._exit(4)
    try:
        assert _wait_child(pid, WAIT) == 0
    finally:
        reader.close()
