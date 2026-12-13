# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
# distutils: language=c++
# Compile flags and NumPy macros are set on the Extension in setup.py
# (single source: -std=c++14, NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION).

import os
import struct
import threading
from threading import get_ident
from posix.unistd cimport getpid
from posix.types cimport pid_t
import numpy as np
cimport numpy as np
from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp.memory cimport unique_ptr, make_unique
from cython.operator cimport dereference as deref
from libc.stdint cimport uint32_t, uint64_t, uint8_t, uint16_t
from libc.string cimport memcpy
from cpython.ref cimport Py_DECREF
import pandas as pd
from typing import Optional, List, Tuple, Dict, Any, Callable, Union
import logging

from .remote import is_remote_path, choose_remote_block_size, resolve_remote_backend
from .region import validate_region_bounds


def _default_num_threads():
    """Workers a parallel decode starts for num_threads=0 (affinity- and cgroup-aware)."""
    return default_num_threads()


def _cgroup_cpu_limit_from(mountinfo_path, cgroup_path, prefix=""):
    """Test hook: the cgroup CPU quota for a fake mountinfo/cgroup pair (0 = none)."""
    return cgroup_cpu_limit_from(os.fsencode(mountinfo_path), os.fsencode(cgroup_path), os.fsencode(prefix))


def _validate_dtype(dtype):
    """Reject a non-floating output dtype before any decode, and return it as
    a ``np.dtype``.

    Dosages are real-valued in [0, 2]; an integer buffer would silently round
    them (0.7 -> 0), corrupting a scientific result, so refuse rather than
    truncate. Callers use the returned dtype from then on: NumPy also accepts
    an object with a ``dtype`` attribute, which could resolve differently at
    the eligibility check and at the allocation, and the native decode writes
    through a pointer typed by the former.
    """
    resolved = np.dtype(dtype)
    if not np.issubdtype(resolved, np.floating):
        raise ValueError(
            f"dtype must be a floating-point type (dosages are real-valued in "
            f"[0, 2]); got {resolved!r}"
        )
    return resolved

# Note: Since this file is reader.pyx and has a corresponding reader.pxd,
# we don't need to explicitly import - the declarations are automatically available

logger = logging.getLogger(__name__)

# Returned by _load_region_streaming when the region's count is zero, so the
# caller builds the empty result without querying the index a second time.
_EMPTY_SELECTION = object()


np.import_array()


# Most recently parsed .sample file: {(path, mtime_ns, size): tuple(ids)}.
# Keyed on the file's identity and a content stamp, so an edited file is re-read
# rather than served stale. Holds one entry; see _load_samples_from_file.
_SAMPLE_ID_CACHE = {}


def _check_sample_row_count(n_rows, n_samples, sample_path):
    if n_rows != n_samples:
        raise ValueError(
            f".sample file has {n_rows} sample rows but the BGEN has "
            f"{n_samples} samples: {sample_path}"
        )


def _sample_file_key(sample_path):
    """Identity + content stamp for a .sample file, or None if it cannot be stat'd."""
    try:
        st = os.stat(sample_path)
    except OSError:
        return None
    return (sample_path, st.st_mtime_ns, st.st_size)


cdef void _when_metadata_ready(void* context, const vector[VariantMetadata]& metadata) noexcept:
    """Finish the Python-side work of a streamed load while its decode runs.

    ``context`` is a ``[reader, frame, error]`` list. Called from inside the
    C++ streaming decode, on the thread that holds the GIL, once every row's
    metadata is known: it hands out a deferred sample list and builds the
    variant-info frame into slot 1. An exception cannot propagate through C++,
    so it is stored in slot 2 and raised by the caller once the decode has
    returned.
    """
    cdef list box = <list>context
    cdef BgenReader reader = <BgenReader>box[0]
    try:
        reader._take_deferred_samples()
        box[1] = reader._build_variant_info_frame(metadata)
    except BaseException as e:
        box[2] = e


_REENTRY_MESSAGE = (
    "BgenReader cannot be used re-entrantly while one of its loads or its close "
    "is running (a progress callback, a filter generator's own read is fine "
    "before the load starts)")


cdef bint _is_block_dtype(dtype):
    """Whether a load of this dtype can take the block decode path."""
    cdef object out_dtype = np.dtype(dtype)
    return out_dtype == np.float32 or out_dtype == np.float64


cdef int _progress_hook(void* context, size_t decoded) noexcept with gil:
    """Call a load's progress callback from inside a streamed decode; a nonzero
    return (the callback raised, error kept in the box) stops the decode."""
    cdef list box = <list>context
    try:
        box[0](decoded)
    except BaseException as err:
        box[1] = err
        return 1
    return 0


cdef void _raise_frame_interrupt(list frame_box) except *:
    """Raise an interrupt (Ctrl-C, SystemExit) that _when_metadata_ready caught
    during a streamed decode, if any."""
    cdef object err = frame_box[2]
    if err is not None and not isinstance(err, Exception):
        raise err


cdef class BgenReader:
    """
    High-performance BGEN file reader with C++ integration.
    
    This reader uses an optimized decompressor architecture for better performance
    and automatic optimization based on access patterns.
    """
    
    def __cinit__(self, *args, **kwargs):
        self._lock = threading.Lock()
        self._owner = 0
        self._closers = 0
        self._pid = getpid()
        self._forked_remote = False
        self._initialized = False

    def __init__(self, file_path: str, bgi_path: Optional[str] = None,
                 sample_path: Optional[str] = None,
                 num_threads: int = 0,
                 storage_options: Optional[dict] = None,
                 remote_backend: Optional[str] = None):
        """
        Initialize BGEN reader.

        Parameters
        ----------
        file_path : str
            Path to BGEN file
        bgi_path : str, optional
            Path to BGI index file. If None, will look for file_path + '.bgi'
        sample_path : str, optional
            Local Oxford ``.sample`` file, one row per BGEN sample in file
            order; a row-count mismatch raises ``ValueError`` when ``samples``
            is first read. Its ID_2 column overrides embedded IDs.
        num_threads : int, optional
            Worker threads for decoding. Must be >= 0. 0 (default) decodes blocks in
            parallel with one worker per CPU the job may use (on Linux, its CPU
            affinity capped by any cgroup CPU quota; elsewhere, the core count),
            byte-identical to single-threaded decoding; 1
            decodes on a single thread; N > 1 uses N threads. This is the only knob
            for selecting parallel vs sequential decoding.
        storage_options : dict, optional
            Backend kwargs forwarded to the fsspec filesystem (e.g. {"anon": True}
            for public S3, or for GCS requester-pays buckets {"requester_pays": True}
            to bill the environment's default project or {"requester_pays":
            "billing-project-id"} to bill a specific one). Ignored for local files.
        remote_backend : str, optional
            Transport for gs:// and s3:// reads: "obstore", "fsspec" (gcsfs /
            s3fs), or "auto". "auto" (the default, overridable with the
            LAZYBGEN_REMOTE_BACKEND environment variable) uses obstore for gs://
            when it is installed, usable in this process, and can express every
            storage_options entry, and fsspec otherwise; s3:// stays on s3fs
            unless "obstore" is asked for explicitly. obstore moves several times
            more bytes per second per
            process, because it runs HTTP and TLS outside the GIL rather than
            through fsspec's single event loop. Ignored for local files.
        """
        # A reader is initialized once: re-running __init__ on a live reader
        # would have to replace its native readers under every load, iterator
        # and sample read that may be using them. Open a new reader instead.
        if self._initialized:
            raise RuntimeError(
                "BgenReader is already initialized; create a new reader for another file")
        # Reserved before any I/O or Python hook, so overlapping calls cannot
        # both initialize; released if this attempt fails.
        self._initialized = True
        cdef size_t native_threads
        try:
            if num_threads < 0:
                raise ValueError(
                    f"num_threads must be >= 0 (0 uses one worker per available CPU); got {num_threads}"
                )
            native_threads = num_threads
            bgi_path = bgi_path or (file_path + '.bgi')
            # Resolved once here rather than per read, so every path of one reader
            # (index download, header parse, genotype fetch) uses the same transport.
            # Resolve against whichever path is actually remote: a local BGEN with a
            # remote .bgi would otherwise hand a filesystem path to the scheme parser.
            _remote_path = (
                file_path if is_remote_path(file_path)
                else (bgi_path if is_remote_path(bgi_path) else None)
            )
            backend = (
                resolve_remote_backend(_remote_path, storage_options, remote_backend)
                if _remote_path is not None
                else 'fsspec'
            )
            # Anchored at construction: the rows are parsed on first access to the
            # `samples` property, so a relative path left unresolved would follow the
            # process's current directory to whatever file sits there by then.
            abs_sample_path = os.path.abspath(sample_path) if sample_path else None
            # Check the .sample file up front so a missing or truncated one is
            # reported when the reader is opened, not on some later attribute access.
            # Only the two mandated header lines are read here; the per-sample rows
            # are parsed on demand.
            if abs_sample_path:
                self._check_sample_file(abs_sample_path)
            if not is_remote_path(file_path) and not os.path.exists(file_path):
                raise FileNotFoundError(f"BGEN file not found: {file_path}")
            if not is_remote_path(bgi_path) and not os.path.exists(bgi_path):
                raise FileNotFoundError(f"BGI index not found: {bgi_path}")

            self.file_path = file_path
            self.storage_options = storage_options
            self.remote_backend = backend
            self.sample_path = abs_sample_path
            # Sample IDs are materialized on first access (see the `samples`
            # property). At biobank scale building them is hundreds of thousands of
            # Python strings, which a read that never asks for sample IDs should not
            # pay for. None means "not built yet"; an empty list is a real answer.
            self.sample_ids = None
            self._deferred_sample_ids = None
            self.dosage_stats = None
            # With a .sample file the embedded IDs are never used: their block is
            # not fetched, and close() releases the BGEN instead of keeping it.
            self.bgi_path = self._build_reader(
                file_path, bgi_path, storage_options, backend, abs_sample_path is not None,
                self.impl, self.bgi_reader)
            self.header_info = self.impl.get().header()
            # The decoder from num_threads: 1 uses the true sequential path (no
            # worker-thread overhead); anything else the parallel block decode (0
            # sizes the pool to the CPUs the job may use, at decode time).
            if num_threads != 1:
                self.impl.get().set_num_threads(native_threads)
                self.impl.get().set_decompressor_type(b'parallel')
            else:
                self.impl.get().set_decompressor_type(b'sequential')
            self._is_remote = is_remote_path(file_path)
        except BaseException:
            self._initialized = False
            raise
        self.is_open = True

    cdef str _build_reader(self, str file_path, str bgi_path, object storage_options,
                           str backend, bint skip_embedded_sample_ids,
                           unique_ptr[BgenReaderImpl]& impl_out,
                           unique_ptr[BgiReader]& bgi_out):
        """Build the native readers. Returns the index path they use (the local
        cache copy for a remote index)."""
        cdef string cpp_file_path = file_path.encode('utf-8')
        cdef string cpp_bgi_path
        if is_remote_path(bgi_path):
            # Download the remote BGI index into the local cache directory, then
            # pass the local path to C++.
            from .remote import ensure_local_bgi
            bgi_path = ensure_local_bgi(bgi_path, storage_options, backend)
        cpp_bgi_path = bgi_path.encode('utf-8')
        try:
            impl_out.reset(new BgenReaderImpl(cpp_file_path, cpp_bgi_path, storage_options,
                                              backend.encode('utf-8'), skip_embedded_sample_ids))
            bgi_out.reset(new BgiReader(cpp_bgi_path))
        except Exception as e:
            raise RuntimeError(f"Failed to initialize BGEN reader: {e}")
        return bgi_path

    def _check_sample_file(self, sample_path: str):
        """Validate a .sample file's header without parsing its rows.

        The .sample format mandates two header lines (column names, then column
        types) before the per-sample rows. Reading just those two catches a
        missing or truncated file at open, while leaving the per-sample rows
        (which dominate the cost at biobank scale) to _load_samples_from_file.
        Only the file's state at open is checked; a file removed or truncated
        afterwards surfaces when the rows are read.
        """
        with open(sample_path, 'r') as f:
            if not f.readline() or not f.readline():
                raise ValueError(
                    f"Malformed .sample file (expected at least 2 header lines): {sample_path}"
                )

    def _load_samples_from_file(self, sample_path: str):
        """Return the .sample IDs as a new list, validated before it is
        stored or cached."""
        cdef uint32_t n_samples = self.header_info.n_samples
        # Reuse the last file parsed, if this is that same file unchanged.
        # Parsing is ~500K Python strings at biobank scale and dominates a
        # load_bgen call that reads only a handful of variants, so a loop of
        # loads over one cohort would otherwise repeat it every time.
        cache_key = _sample_file_key(sample_path)
        if cache_key is not None:
            cached = _SAMPLE_ID_CACHE.get(cache_key)
            if cached is not None:
                # The cache is keyed by the file alone, so check its count
                # against this BGEN too.
                _check_sample_row_count(len(cached), n_samples, sample_path)
                # A fresh list each time: the caller owns what it is handed and
                # may mutate it, which must not reach the next reader.
                return list(cached)

        with open(sample_path, 'r') as f:
            # Skip the two header lines validated at open.
            if not f.readline() or not f.readline():
                raise ValueError(
                    f"Malformed .sample file (expected at least 2 header lines): {sample_path}"
                )
            # Column 2 (ID_2) is the primary ID. split(None, 2) stops after the
            # field we want instead of splitting every remaining column, and it
            # already ignores surrounding whitespace, so no separate strip() is
            # needed. Blank lines are skipped; a row with one field is an error,
            # since dropping it would shift every later ID onto the wrong sample.
            ids = [
                parts[1] if len(parts) >= 2 else None
                for parts in (line.split(None, 2) for line in f)
                if parts
            ]
        if None in ids:
            raise ValueError(
                f".sample data row {ids.index(None) + 1} has no ID_2 column: {sample_path}"
            )
        _check_sample_row_count(len(ids), n_samples, sample_path)

        if cache_key is not None:
            # One file only: the pattern this serves is repeated loads over a
            # single cohort, and the IDs are tens of megabytes to hold.
            _SAMPLE_ID_CACHE.clear()
            _SAMPLE_ID_CACHE[cache_key] = tuple(ids)
        return ids

    def _defer_sample_list(self):
        """Check the sample IDs now, leaving the copy of a cached list for later.

        Raises what the first access to ``samples`` would raise, in the same
        order. When the IDs come from a .sample file parsed before, the fresh
        list ``samples`` returns is copied from that parse during the next
        streamed decode (or on first access, whichever comes first), so the
        copy overlaps the decode instead of preceding it. Otherwise the IDs are
        materialized here as ``samples`` would.
        """
        if self.sample_ids is not None or self._deferred_sample_ids is not None:
            return
        cached = None
        if self.sample_path:
            cache_key = _sample_file_key(self.sample_path)
            if cache_key is not None:
                cached = _SAMPLE_ID_CACHE.get(cache_key)
        if cached is None:
            self._load_samples()
            return
        _check_sample_row_count(len(cached), self.header_info.n_samples, self.sample_path)
        self._deferred_sample_ids = cached

    cdef void _take_deferred_samples(self) except *:
        """Copy a list deferred by ``_defer_sample_list`` into ``sample_ids``."""
        if self._deferred_sample_ids is not None:
            if self.sample_ids is None:
                # A fresh list: the caller owns it and may mutate it.
                self.sample_ids = list(self._deferred_sample_ids)
            self._deferred_sample_ids = None

    cdef void _load_samples(self) except *:
        """Materialize the sample IDs from whichever source was configured.

        Not under the reader's lock: a reader is never re-initialized, and the
        native IDs live as long as the reader (close() keeps what they need).
        """
        if not self.impl:
            raise RuntimeError("BgenReader is not initialized")
        if self.sample_path:
            self.sample_ids = self._load_samples_from_file(self.sample_path)
        else:
            self.sample_ids = self._sample_ids_from_bgen()

    cdef list _sample_ids_from_bgen(self):
        """Sample IDs from the BGEN file (embedded, else placeholders)."""
        # Bound by reference: copying the C++ vector would duplicate every string
        # before any of them reach Python.
        cdef const vector[string]* cpp_samples = &self.impl.get().sample_ids()
        cdef size_t i
        cdef list out = []
        for i in range(cpp_samples.size()):
            out.append(cpp_samples.at(i).decode('utf-8'))
        return out

    def set_decompressor_type(self, decompressor_type: str, num_threads: int = 0):
        """
        Set the decompressor type.
        
        Parameters
        ----------
        decompressor_type : str
            Decode routing: 'sequential' (per-variant loop) or 'parallel' (block
            decode across worker threads). A default-constructed reader uses
            'parallel' unless num_threads == 1.
        num_threads : int
            Number of worker threads for the parallel path (0 = one per CPU the job may use)
        """
        cdef string cpp_type = decompressor_type.encode('utf-8')
        # Not while a load uses the configuration.
        self._hold()
        try:
            # Record the worker-thread count so the block-parallel decode path
            # (which reads num_threads() directly) uses it. This only sets the
            # routing flag; the stored decompressor is always sequential.
            if decompressor_type == 'parallel':
                self.impl.get().set_num_threads(num_threads)
            self.impl.get().set_decompressor_type(cpp_type)
        finally:
            self._release()

    @property
    def decompressor_type(self) -> str:
        """The active decompressor type ('sequential' or 'parallel')."""
        if not self.is_open:
            raise ValueError("BGEN reader is closed")
        return self.impl.get().decompressor_type().decode('utf-8')

    cdef np.ndarray _validate_sample_indices(self, object sample_indices):
        """Coerce and validate a user-supplied sample_indices array.

        The array is forwarded down to a raw ``const int*`` / ``const uint32_t*``
        cast in C++, so it MUST be contiguous, int32, and in range. Returns a
        contiguous int32 ndarray (a copy when coercion is needed), or None if the
        input was None.
        """
        if sample_indices is None:
            return None
        # Validate in a WIDE signed dtype first. Casting to int32 up front would let
        # out-of-range values wrap into the valid range (e.g. 2**32 -> 0) and slip
        # past the bounds check, so we range-check in int64 before narrowing.
        cdef np.ndarray wide = np.asarray(sample_indices)
        if wide.ndim != 1:
            raise ValueError("sample_indices must be a 1-D array")
        if wide.dtype == np.int32:
            # The common case (load_bgen passes int32): one owned copy, checked
            # in place. Owned so that nothing the caller does to its array
            # during the load can move an index out of range under the decode.
            wide = np.array(wide, dtype=np.int32, copy=True, order='C')
            if wide.shape[0] == 0:
                return wide
            if wide.min() < 0 or wide.max() >= <long long>self.header_info.n_samples:
                wide = wide.astype(np.int64)  # the general path reports it
            else:
                return wide
        # An owned copy: the caller's array could change between the bounds
        # check and the narrowing (NumPy reductions release the GIL), and the
        # kernels index with these values unchecked.
        wide = np.array(wide, dtype=np.int64, copy=True, order='C')
        cdef Py_ssize_t n = wide.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int32)
        cdef long long n_samples = <long long>self.header_info.n_samples
        cdef long long lo = <long long>wide.min()
        cdef long long hi = <long long>wide.max()
        if lo < 0:
            raise IndexError(
                f"sample_indices contains a negative index ({lo}); "
                "indices must be in [0, n_samples)"
            )
        if hi >= n_samples:
            raise IndexError(
                f"sample_indices contains an out-of-range index ({hi}); "
                f"valid range is [0, {n_samples})"
            )
        if hi > 2147483647:
            raise IndexError(
                f"sample_indices contains an index ({hi}) beyond the 2^31 - 1 "
                "samples a filtered read supports")
        # Now safe to narrow to the contiguous int32 the C++ parser expects: every
        # value is in [0, n_samples) and below 2^31 (BGEN nsamples is a uint32
        # file field but the parser indexes with int).
        return np.ascontiguousarray(wide, dtype=np.int32)

    def load_variants(
        self,
        region_chrom: Optional[str] = None,
        region_start: Optional[int] = None,
        region_end: Optional[int] = None,
        variant_filter: Optional[Dict] = None,
        sample_indices: Optional[np.ndarray] = None,
        dtype = np.float64,
        progress_callback: Optional[Callable[[int], None]] = None
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Load variants with various filtering options.
        
        Parameters
        ----------
        region_chrom : str, optional
            Chromosome for region query
        region_start : int, optional
            Start position for region query (inclusive)
        region_end : int, optional
            End position for region query (inclusive)
        variant_filter : dict, optional
            Variant filter from .z file
        sample_indices : np.ndarray, optional
            Sample indices to keep
        dtype : np.dtype
            Data type for dosages
        progress_callback : callable, optional
            Function to call with progress updates
        
        Returns
        -------
        Tuple[np.ndarray, pd.DataFrame]
            (dosages, variant_info)
        """
        self._ensure_open()

        dtype = _validate_dtype(dtype)
        validate_region_bounds(region_chrom, region_start, region_end)
        # Validate / coerce sample_indices at the public boundary before it is
        # cast to a raw C pointer downstream.
        sample_indices = self._validate_sample_indices(sample_indices)

        # Get variant metadata based on query type
        cdef vector[VariantMetadata] variant_metadata
        cdef vector[VariantInfo] variant_infos
        cdef string cpp_chrom
        cdef vector[uint32_t] filter_positions
        cdef vector[string] filter_alleles1
        cdef vector[string] filter_alleles2

        if variant_filter is not None:
            # Converted before the lock is taken: its values may be generators,
            # possibly ones that read this same reader.
            self._filter_to_native(variant_filter, cpp_chrom, filter_positions,
                                   filter_alleles1, filter_alleles2)

        # Every load holds the reader from selecting its rows until its decode
        # ends, so a close() on another thread waits for it instead of freeing
        # the file under a fetch or a decode.
        self._hold()
        try:
            if variant_filter is not None:
                # Filtered variants. A memory-mapped file decodes the matches
                # while their metadata is still being built.
                variant_infos = self.bgi_reader.get().find_variants_by_filter(
                    cpp_chrom, filter_positions, filter_alleles1, filter_alleles2, 1000)
                if self._can_stream_selection(sample_indices, dtype, progress_callback):
                    streamed = self._load_rows_streaming(variant_infos, dtype)
                    if streamed is not None:
                        return streamed
            elif region_chrom is not None:
                # Region query. A memory-mapped file decodes the region's rows
                # while the query steps them when the index is bounded on
                # chromosome and position (bgenix's key); otherwise counting them
                # first would scan the table or the chromosome a second time, so
                # it reads the rows once and decodes them while it builds their
                # metadata.
                cpp_chrom = region_chrom.encode('utf-8')
                have_rows = False
                # A single position (start == end, the point lookup) holds one
                # or a few variants, too few for streaming to pay: it would
                # cost a query-plan check and a count on top of the query.
                point = (region_start is not None and region_end is not None
                         and region_end <= region_start)
                if not point and self._can_stream_selection(sample_indices, dtype, progress_callback):
                    if self.bgi_reader.get().region_query_uses_index():
                        streamed = self._load_region_streaming(
                            cpp_chrom, region_start or 0, region_end or 0xFFFFFFFF, dtype)
                        # An empty count leaves variant_infos empty, as the query would.
                        have_rows = streamed is _EMPTY_SELECTION
                    else:
                        variant_infos = self.bgi_reader.get().query_region(
                            cpp_chrom, region_start or 0, region_end or 0xFFFFFFFF
                        )
                        streamed = self._load_rows_streaming(variant_infos, dtype)
                        have_rows = True
                    if streamed is not None and streamed is not _EMPTY_SELECTION:
                        return streamed
                if not have_rows:
                    variant_infos = self.bgi_reader.get().query_region(
                        cpp_chrom, region_start or 0, region_end or 0xFFFFFFFF
                    )
            else:
                # All variants. A memory-mapped file decodes while the index is
                # still being scanned; otherwise take the rows first.
                streamed = self._load_all_streaming(sample_indices, dtype, progress_callback)
                if streamed is not None:
                    return streamed
                variant_infos = self.bgi_reader.get().get_all_variants()
            # Size the remote readahead block to this selection before reading.
            self._tune_remote_block_size(variant_infos, 0, variant_infos.size(),
                                        _is_block_dtype(dtype))
            # Build decode-ready metadata straight from the BGI (no per-variant
            # metadata read): identity from the index, genotype located in-buffer
            # by the one-GET record read at decode time.
            variant_metadata = self._metadata_from_variant_infos(variant_infos)

            # Load variant data
            return self._load_variants_from_metadata(
                variant_metadata, sample_indices, dtype, progress_callback
            )
        finally:
            self._release()

    def iter_variants(
        self,
        region_chrom: Optional[str] = None,
        region_start: Optional[int] = None,
        region_end: Optional[int] = None,
        variant_filter: Optional[Dict] = None,
        sample_indices: Optional[np.ndarray] = None,
        dtype = np.float64,
        block_size: Optional[int] = None,
    ):
        """
        Stream variants one at a time without materializing the full matrix.

        Memory-bounded counterpart to ``load_variants``: variant dosages are
        read in blocks of ``block_size`` and yielded per variant, so peak memory
        is O(n_samples x block_size) rather than O(n_samples x n_variants).
        Accepts the same region/variant_filter/sample_indices selection as
        ``load_variants``. When the reader uses parallel decode (the default; see
        ``num_threads``), each block is decoded across worker threads (the
        per-block path is the same as ``load_variants``).

        Parameters
        ----------
        region_chrom, region_start, region_end : optional
            Restrict to a genomic region (uses the BGI index to seek).
        variant_filter : dict, optional
            Variant filter from a .z file (see load_variant_filter).
        sample_indices : np.ndarray, optional
            Sample indices to keep.
        dtype : np.dtype
            Data type for the per-variant dosage array.
        block_size : int, optional
            Number of variants whose dosages are decoded (and held) at once. The
            block matrix is O(n_samples x block_size), so a fixed default is a
            footgun at large sample counts (1000 x 500K x 8B = 4 GB). When None
            (the default), block_size auto-scales to keep each block near a 256 MB
            budget (so it shrinks as n_samples grows); pass an explicit value to
            override. block_size affects only memory/throughput, never the yielded
            values.

        Yields
        ------
        Tuple[dict, np.ndarray]
            (info, dosage) per variant, where ``info`` is a dict with keys
            chrom, pos, rsid, ref, alt (access as ``info["chrom"]``) and
            ``dosage`` is a 1-D array of per-sample dosages (NaN for missing),
            length n_samples (after any sample filtering).

            ``dosage`` is a view into the block it was decoded from, not a copy.
            Its values never change (a block is only ever written once), but
            holding onto one keeps that whole block alive, so call ``.copy()`` on
            the ones you keep if you are retaining a subset of a long stream.
        """
        if block_size is not None and block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self._ensure_open()
        dtype = _validate_dtype(dtype)
        validate_region_bounds(region_chrom, region_start, region_end)
        # Validate / coerce sample_indices at the public boundary before it is
        # cast to a raw C pointer downstream.
        sample_indices = self._validate_sample_indices(sample_indices)

        cdef string cpp_chrom
        cdef vector[uint32_t] filter_positions
        cdef vector[string] filter_alleles1
        cdef vector[string] filter_alleles2
        cdef vector[VariantInfo] variant_infos
        if variant_filter is not None:
            # Converted outside the lock: its values may be generators that
            # read this same reader.
            self._filter_to_native(variant_filter, cpp_chrom, filter_positions,
                                   filter_alleles1, filter_alleles2)
        self._hold()
        try:
            # Auto-scale block_size to a memory budget when not given explicitly,
            # so the per-block matrix (n_samples_out x block_size) stays bounded
            # as the sample count grows. Output is identical for any block_size.
            if block_size is None:
                n_out = len(sample_indices) if sample_indices is not None else self.header_info.n_samples
                itemsize = np.dtype(dtype).itemsize
                budget = 256 * 1024 * 1024
                block_size = max(1, min(4096, budget // max(1, n_out * itemsize)))
            variant_infos = self._resolve_variant_infos(
                region_chrom, region_start, region_end, variant_filter is not None,
                cpp_chrom, filter_positions, filter_alleles1, filter_alleles2
            )
        finally:
            self._release()
        cdef Py_ssize_t total = variant_infos.size()
        cdef Py_ssize_t start, end, j

        for start in range(0, total, block_size):
            end = min(start + block_size, total)
            # The reader is held for each block's fetch and decode and released
            # before anything is yielded, so a paused or abandoned iterator holds
            # nothing. A block after a close() raises as on a closed reader.
            self._hold()
            try:
                dosages, info = self._load_block_from_variant_infos(
                    variant_infos, start, end, sample_indices, dtype)
            finally:
                self._release()
            # Convert the block's variant_info to plain dicts once, instead of
            # building a pandas Series per variant via info.iloc[j] (which
            # dominated this loop). Dict subscript preserves info["chrom"] access.
            records = info.to_dict("records")
            for j in range(len(records)):
                yield records[j], np.ascontiguousarray(dosages[:, j])

    cdef vector[VariantInfo] _resolve_variant_infos(
        self, region_chrom, region_start, region_end,
        bint has_filter, string& cpp_chrom, vector[uint32_t]& positions,
        vector[string]& alleles1, vector[string]& alleles2
    ) except *:
        """Resolve a variant selection to BGI index entries (no genotype decode).

        Uses only the BGI index, so it is cheap even for whole-file streaming.
        A variant filter arrives already converted (``_filter_to_native``), and
        the caller holds the reader.
        """
        if has_filter:
            return self.bgi_reader.get().find_variants_by_filter(
                cpp_chrom, positions, alleles1, alleles2, 1000
            )
        elif region_chrom is not None:
            cpp_chrom = region_chrom.encode('utf-8')
            return self.bgi_reader.get().query_region(
                cpp_chrom, region_start or 0, region_end or 0xFFFFFFFF
            )
        else:
            return self.bgi_reader.get().get_all_variants()

    cdef void _tune_remote_block_size(self, vector[VariantInfo]& infos,
                                      Py_ssize_t start, Py_ssize_t end,
                                      bint block_dtype) except *:
        """Size the remote readahead block to the selection's access pattern.

        Random-access remote reads over-fetch by one readahead block per seek.
        A large block is what we want for a dense/contiguous selection (it
        coalesces neighboring variants into shared range GETs), but it is pure
        waste for a scattered selection (each isolated seek drags a full block).
        Using the BGI offsets (known before any genotype read), pick a large
        block when variants are packed and a one-variant block when they are
        scattered. No-op for local readers; the C++ reader clamps the value.

        The policy lives in ``choose_remote_block_size`` (pure Python, unit
        tested); this wires it to the selection's offsets and the reader.
        """
        # Only reads that go through the remote file handle use the block: a
        # single record, or the sequential decoder. A batched read of several
        # records fetches exact ranges (cat_ranges) and ignores it, and a local
        # reader always does; tuning there would only cost the offset list and,
        # on fsspec, a handle reopen (another metadata request).
        if not self._is_remote:
            return
        if end - start != 1 and block_dtype and (self.impl.get().decompressor_type() == b'parallel'
                                                 or self.impl.get().streams_ranges()):
            return
        offsets = [infos[k].file_offset for k in range(start, end)]
        cdef unsigned long long block = choose_remote_block_size(
            self.header_info.n_samples, offsets
        )
        if block > 0:
            self.impl.get().set_read_block_size(<size_t>block)

    cdef vector[VariantMetadata] _metadata_from_variant_infos(self, vector[VariantInfo]& variant_infos):
        """Build decode-ready metadata from BGI entries (no file read).

        Identity (chrom/pos/rsid/alleles) comes from the BGI; the genotype is
        located in-buffer by the one-GET record read at decode time.
        """
        cdef const VariantInfo* ptr = NULL
        if variant_infos.size() > 0:
            ptr = &variant_infos[0]
        return self.impl.get().build_metadata_from_index(ptr, variant_infos.size())

    cdef tuple _load_block_from_variant_infos(self, vector[VariantInfo]& variant_infos,
                                              Py_ssize_t start, Py_ssize_t end,
                                              np.ndarray sample_indices, dtype):
        """Decode one block of variants [start, end) from BGI entries into dosages."""
        cdef size_t n = <size_t>(end - start)
        cdef const VariantInfo* ptr = NULL
        if n > 0:
            ptr = &variant_infos[start]
        cdef vector[VariantMetadata] block = self.impl.get().build_metadata_from_index(ptr, n)
        self._tune_remote_block_size(variant_infos, start, end, _is_block_dtype(dtype))
        return self._load_variants_from_metadata(block, sample_indices, dtype, None)

    cdef void _filter_to_native(self, variant_filter, string& cpp_chrom,
                                vector[uint32_t]& positions, vector[string]& alleles1,
                                vector[string]& alleles2) except *:
        """Convert a .z-style filter to the index lookup's arguments.

        Each value is converted as it is drawn, in this order (chromosome,
        positions, allele1, allele2), so a generator's items and the errors a
        malformed filter raises are what they have always been.
        """
        cpp_chrom = variant_filter["chromosome"].encode('utf-8')
        for pos in variant_filter["positions"]:
            positions.push_back(pos)
        for a1 in variant_filter["allele1"]:
            alleles1.push_back(a1.encode('utf-8'))
        for a2 in variant_filter["allele2"]:
            alleles2.push_back(a2.encode('utf-8'))

    cdef bint _can_stream_selection(self, np.ndarray sample_indices, dtype, progress_callback) except -1:
        """Whether a region or variant-filter load may decode its rows while
        they are still being read.

        False for a remote or unmapped file, a sample filter, a progress
        callback, a dtype other than float32/float64, the sequential decoder, or
        a file with no samples; the caller then reads the rows first and decodes
        them in chunks. The streamed paths match that one exactly: the same rows
        in the same order, and the same dosage summary.
        """
        if (sample_indices is not None or progress_callback is not None
                or self._is_remote):
            return False
        cdef object out_dtype = np.dtype(dtype)
        if not (out_dtype == np.float32 or out_dtype == np.float64):
            return False
        if self.impl.get().decompressor_type() != b'parallel':
            return False
        if self.header_info.n_samples == 0:
            return False
        return self.impl.get().supports_streaming_decode()

    cdef object _load_region_streaming(self, string chrom, uint32_t start, uint32_t end, dtype):
        """Decode a region's rows while the region query steps them.

        Requires ``_can_stream_selection`` and an index bounded on chromosome
        and position (``region_query_uses_index``), since the rows are counted
        before they are read. Returns ``(dosages, variant_info)``;
        ``_EMPTY_SELECTION`` for an empty region; or ``None`` for a single
        variant.
        """
        cdef size_t n_variants, n_samples
        cdef vector[VariantMetadata] metadata
        cdef list frame_box = [self, None, None]
        cdef bint out_is_float32 = (np.dtype(dtype) == np.float32)
        dosages = None
        # The caller (load_variants) holds the reader for the whole decode.
        try:
            n_variants = self.bgi_reader.get().count_region(chrom, start, end)
        except MemoryError:
            raise
        except Exception:
            return None  # query_region on the chunked path reports it as before
        if n_variants == 0:
            return _EMPTY_SELECTION
        if n_variants < 2:
            return None
        n_samples = <size_t>self.header_info.n_samples
        self.dosage_stats = None
        dosages = np.empty((n_samples, n_variants), dtype=dtype, order='F')
        try:
            if out_is_float32:
                metadata = self.impl.get().read_decode_region_streaming(
                    deref(self.bgi_reader.get()), chrom, start, end, n_variants,
                    <float*>np.PyArray_DATA(dosages), n_samples, self.impl.get().num_threads(),
                    _when_metadata_ready, <void*>frame_box)
            else:
                metadata = self.impl.get().read_decode_region_streaming(
                    deref(self.bgi_reader.get()), chrom, start, end, n_variants,
                    <double*>np.PyArray_DATA(dosages), n_samples, self.impl.get().num_threads(),
                    _when_metadata_ready, <void*>frame_box)
        except BaseException:
            # An interrupt the frame build caught takes precedence over the
            # native error it caused.
            _raise_frame_interrupt(frame_box)
            raise
        return self._finish_streamed(dosages, metadata, frame_box)

    cdef object _load_rows_streaming(self, vector[VariantInfo]& variant_infos, dtype):
        """Decode index rows already queried, in their order, overlapping the
        metadata build and record lookup with the decode.

        Requires ``_can_stream_selection``. Returns ``(dosages, variant_info)``,
        or ``None`` for fewer than two rows.
        """
        cdef size_t n_variants = variant_infos.size()
        cdef size_t n_samples
        cdef vector[VariantMetadata] metadata
        cdef list frame_box = [self, None, None]
        if n_variants < 2:
            return None
        cdef bint out_is_float32 = (np.dtype(dtype) == np.float32)
        dosages = None
        # The caller (load_variants) holds the reader for the whole decode.
        n_samples = <size_t>self.header_info.n_samples
        self.dosage_stats = None
        dosages = np.empty((n_samples, n_variants), dtype=dtype, order='F')
        try:
            if out_is_float32:
                metadata = self.impl.get().read_decode_rows_streaming(
                    &variant_infos[0], n_variants, <float*>np.PyArray_DATA(dosages), n_samples,
                    self.impl.get().num_threads(), _when_metadata_ready, <void*>frame_box)
            else:
                metadata = self.impl.get().read_decode_rows_streaming(
                    &variant_infos[0], n_variants, <double*>np.PyArray_DATA(dosages), n_samples,
                    self.impl.get().num_threads(), _when_metadata_ready, <void*>frame_box)
        except BaseException:
            # An interrupt the frame build caught takes precedence over the
            # native error it caused.
            _raise_frame_interrupt(frame_box)
            raise
        return self._finish_streamed(dosages, metadata, frame_box)

    cdef object _load_all_streaming(self, np.ndarray sample_indices, dtype, progress_callback):
        """Decode every variant while the index scan is still running.

        Returns ``(dosages, variant_info)``, or ``None`` when this load does not
        qualify (a remote or unmapped file, a sample filter, a progress
        callback, a dtype other than float32/float64, the sequential decoder, or
        fewer than two variants); the
        caller then reads the rows first and decodes them in chunks. The output
        matches that path exactly: the same rows in the same order, and the same
        dosage summary.
        """
        if (sample_indices is not None or progress_callback is not None
                or self._is_remote):
            return None
        cdef bint out_is_float32 = (np.dtype(dtype) == np.float32)
        cdef bint out_is_float64 = (np.dtype(dtype) == np.float64)
        if not (out_is_float32 or out_is_float64):
            return None
        cdef size_t n_variants, n_samples
        cdef vector[VariantMetadata] metadata
        # The frame is built from the metadata by _when_metadata_ready, on this
        # thread while the workers are still decoding. Slot 1 receives the
        # frame, slot 2 an exception raised while building it.
        cdef list frame_box = [self, None, None]
        dosages = None
        # The caller (load_variants) holds the reader for the whole decode.
        if self.impl.get().decompressor_type() != b'parallel':
            return None
        if not self.impl.get().supports_streaming_decode():
            return None
        try:
            n_variants = self.bgi_reader.get().get_variant_count()
        except MemoryError:
            raise
        except Exception:
            return None  # get_all_variants on the chunked path reports it as before
        n_samples = <size_t>self.header_info.n_samples
        if n_variants < 2 or n_samples == 0:
            return None
        self.dosage_stats = None
        dosages = np.empty((n_samples, n_variants), dtype=dtype, order='F')
        try:
            if out_is_float32:
                metadata = self.impl.get().read_decode_all_streaming(
                    deref(self.bgi_reader.get()), n_variants,
                    <float*>np.PyArray_DATA(dosages), n_samples, self.impl.get().num_threads(),
                    _when_metadata_ready, <void*>frame_box)
            else:
                metadata = self.impl.get().read_decode_all_streaming(
                    deref(self.bgi_reader.get()), n_variants,
                    <double*>np.PyArray_DATA(dosages), n_samples, self.impl.get().num_threads(),
                    _when_metadata_ready, <void*>frame_box)
        except BaseException:
            # An interrupt the frame build caught takes precedence over the
            # native error it caused.
            _raise_frame_interrupt(frame_box)
            raise
        return self._finish_streamed(dosages, metadata, frame_box)

    cdef tuple _finish_streamed(self, dosages, const vector[VariantMetadata]& metadata, list frame_box):
        """Return a streamed decode's ``(dosages, variant_info)`` and record its stats.

        Raises an error stored by ``_when_metadata_ready``; builds the frame
        here if the callback did not run.
        """
        # The decode has succeeded: record its stats before raising an error
        # from the frame build, as the chunked path does (decode, stats, frame).
        cdef const DosageStats* stats = &self.impl.get().last_block_stats()
        self.dosage_stats = (stats.min_value, stats.max_value, True if stats.has_nan else False)
        if frame_box[2] is not None:
            raise frame_box[2]
        variant_info = frame_box[1]
        if variant_info is None:
            variant_info = self._build_variant_info_frame(metadata)
        return dosages, variant_info

    cdef tuple _load_variants_from_metadata(
        self,
        vector[VariantMetadata]& variant_metadata,
        np.ndarray sample_indices,
        dtype,
        progress_callback
    ):
        """Load variant dosages from metadata."""
        # Cleared up front so a decode path that gathers no stats reports None
        # rather than an answer left over from a previous load.
        self.dosage_stats = None
        cdef int n_variants = variant_metadata.size()
        if n_variants == 0:
            n_samples = len(sample_indices) if sample_indices is not None else self.header_info.n_samples
            return np.empty((n_samples, 0), dtype=dtype), pd.DataFrame()
        
        # Determine output dimensions
        cdef int n_samples_out
        if sample_indices is not None:
            n_samples_out = len(sample_indices)
        else:
            n_samples_out = self.header_info.n_samples
        
        # OPTIMIZATION: Pre-allocate the entire dosage array at once
        # This avoids reallocation and improves memory locality
        dosages = np.empty((n_samples_out, n_variants), dtype=dtype, order='F')  # Fortran order for column-wise access

        # The genotype kernel decodes in single precision. Two output paths:
        #  - float32 / float64: decode directly into column i of the F-order
        #    buffer (its elements are contiguous); the double overload widens on
        #    store, which fuses away a separate float32->float64 cast.
        #  - any other floating dtype: decode into a reused float32 scratch and
        #    cast once per column.
        cdef bint out_is_float32 = (np.dtype(dtype) == np.float32)
        cdef bint out_is_float64 = (np.dtype(dtype) == np.float64)
        # Parallel batched path: float32/float64 load with decompressor_type=
        # 'parallel'. Reads compressed bytes on this thread, then inflates +
        # decodes variants across worker threads writing into the F-order output
        # columns. Byte-identical to the serial loop; only the wall-clock changes.
        # Covers both the unfiltered (all-samples) and sample-filtered (cohort)
        # decode; other dtypes keep the serial path.
        # A remote reader that streams ranges takes the block path whatever its
        # decoder setting: the per-variant loop would fetch one record per round
        # trip (4-17x slower remotely). The sequential setting then decodes on
        # one worker.
        cdef bint decoder_parallel = self.impl.get().decompressor_type() == b'parallel'
        cdef bint streamed = (self._is_remote and n_variants > 1
                              and self.impl.get().streams_ranges())
        cdef bint parallel_active = (
            (out_is_float32 or out_is_float64)
            and n_variants > 1
            and (decoder_parallel or streamed)
        )
        cdef np.ndarray[np.float32_t, ndim=2] f32_out = None
        cdef np.ndarray[np.float64_t, ndim=2] f64_out = None
        cdef np.ndarray[np.float32_t, ndim=1] scratch = None
        if out_is_float32:
            f32_out = dosages
        elif out_is_float64:
            f64_out = dosages
        else:
            scratch = np.empty(n_samples_out, dtype=np.float32)

        cdef size_t num_threads, out_stride, chunk_bytes
        cdef int chunk_start, chunk_end, chunk_n_variants
        # Sample filter as the native kernels take it (NULL = all samples).
        cdef const int* si_ptr = NULL
        cdef int n_indices = 0
        if sample_indices is not None:
            si_ptr = <const int*>np.PyArray_DATA(sample_indices)
            n_indices = <int>len(sample_indices)
        # Range / missing-call summary, folded across chunks (or variants). The
        # decode gathers it while each column is still in cache, which is what
        # lets load_bgen validate the result without scanning the whole matrix
        # again.
        cdef const DosageStats* chunk_stats
        cdef ColumnStats variant_stats
        # The serial loop reports a summary only when every column's kernel
        # gathered one (not full-sample v1.1 or 32-bit unphased); scanning the
        # others here would cost more than load_bgen's vectorized rescan.
        cdef bint stats_complete = out_is_float32 or out_is_float64
        cdef double stats_min = float('inf')
        cdef double stats_max = float('-inf')
        cdef bint stats_has_nan = False
        # Cap on compressed bytes held in memory per parallel chunk. The C++ path
        # reads a whole chunk's compressed bytes up front (on this thread) before
        # the parallel inflate+decode, so chunking keeps peak memory bounded
        # regardless of how many variants are selected (e.g. 500K x 5000), and
        # lets progress fire per chunk. The output matrix itself is still O(all).
        cdef size_t chunk_byte_budget = <size_t>256 * 1024 * 1024
        # A remote transport that streams ranges holds only a bounded window of
        # the selection at a time and decodes each request as it lands, so the
        # whole selection goes in one call: a chunk boundary would drain that
        # window (1.28x slower on a full read). Progress is then reported from
        # inside the decode, as variants finish, through _progress_hook.
        cdef list progress_box = [progress_callback, None]
        if parallel_active and streamed:
            chunk_byte_budget = <size_t>-1
        if parallel_active:
            num_threads = self.impl.get().num_threads() if decoder_parallel else 1
            out_stride = <size_t>n_samples_out
            chunk_start = 0
            while chunk_start < n_variants:
                # Grow the chunk until its compressed bytes reach the budget
                # (always at least one variant, even if a single block exceeds it).
                chunk_bytes = 0
                chunk_end = chunk_start
                while chunk_end < n_variants:
                    # variant_size (full record) is the BGI-sourced size; for
                    # BGI metadata genotype_length is unset (0) until decode, so
                    # use variant_size to bound the chunk's compressed bytes.
                    chunk_bytes += variant_metadata[chunk_end].variant_size
                    chunk_end += 1
                    if chunk_bytes >= chunk_byte_budget:
                        break
                chunk_n_variants = chunk_end - chunk_start
                if streamed and progress_callback is not None:
                    self.impl.get().set_progress_hook(_progress_hook, <void*>progress_box)
                try:
                    if sample_indices is None:
                        if out_is_float32:
                            self.impl.get().read_decode_block_parallel(
                                &variant_metadata[chunk_start], <size_t>chunk_n_variants,
                                &f32_out[0, chunk_start], out_stride, num_threads)
                        else:
                            self.impl.get().read_decode_block_parallel(
                                &variant_metadata[chunk_start], <size_t>chunk_n_variants,
                                &f64_out[0, chunk_start], out_stride, num_threads)
                    else:
                        if out_is_float32:
                            self.impl.get().read_decode_block_filtered_parallel(
                                &variant_metadata[chunk_start], <size_t>chunk_n_variants, si_ptr, n_indices,
                                &f32_out[0, chunk_start], out_stride, num_threads)
                        else:
                            self.impl.get().read_decode_block_filtered_parallel(
                                &variant_metadata[chunk_start], <size_t>chunk_n_variants, si_ptr, n_indices,
                                &f64_out[0, chunk_start], out_stride, num_threads)
                except BaseException:
                    # The progress callback's own error, or a Ctrl-C during a
                    # remote fetch, is raised as itself, not as the RuntimeError
                    # it became on the way through C++.
                    if progress_box[1] is not None:
                        err = progress_box[1]
                        progress_box[1] = None
                        self._drop_transport_interrupt()  # superseded
                        raise err
                    self._raise_transport_interrupt()
                    raise
                finally:
                    if streamed and progress_callback is not None:
                        self.impl.get().set_progress_hook(NULL, NULL)
                chunk_stats = &self.impl.get().last_block_stats()
                if chunk_stats.min_value < stats_min:
                    stats_min = chunk_stats.min_value
                if chunk_stats.max_value > stats_max:
                    stats_max = chunk_stats.max_value
                if chunk_stats.has_nan:
                    stats_has_nan = True
                if progress_callback is not None and not streamed:
                    progress_callback(chunk_end)
                chunk_start = chunk_end
            # `bool` here is the C++ type from the .pxd, so build the Python
            # bool explicitly.
            self.dosage_stats = (stats_min, stats_max, True if stats_has_nan else False)
            variant_info = self._build_variant_info_frame(variant_metadata)
            return dosages, variant_info

        cdef int i, batch_start, batch_end
        # Batching here sets the progress-callback cadence only; decoding is
        # per-variant either way.
        cdef int batch_size
        if n_variants < 1000:
            batch_size = 100
        elif n_variants < 10000:
            batch_size = 1000
        else:
            batch_size = 5000

        for batch_start in range(0, n_variants, batch_size):
            batch_end = min(batch_start + batch_size, n_variants)

            for i in range(batch_start, batch_end):
                # Column i of an F-order array is contiguous; decode straight in.
                if out_is_float32:
                    variant_stats = self.impl.get().decode_variant(
                        variant_metadata[i], si_ptr, n_indices, &f32_out[0, i])
                elif out_is_float64:
                    variant_stats = self.impl.get().decode_variant(
                        variant_metadata[i], si_ptr, n_indices, &f64_out[0, i])
                else:
                    variant_stats = self.impl.get().decode_variant(
                        variant_metadata[i], si_ptr, n_indices, <float*>np.PyArray_DATA(scratch))
                    dosages[:, i] = scratch
                if not variant_stats.valid:
                    stats_complete = False
                elif stats_complete:
                    if variant_stats.min_value < stats_min:
                        stats_min = variant_stats.min_value
                    if variant_stats.max_value > stats_max:
                        stats_max = variant_stats.max_value
                    if variant_stats.has_nan:
                        stats_has_nan = True

                # Progress callback
                if progress_callback is not None:
                    progress_callback(i + 1)

        # The summary describes float32 / float64 output exactly. Another dtype
        # holds a rounded copy of the float32 decode, so it stays None and the
        # caller scans what was actually returned.
        if stats_complete:
            self.dosage_stats = (stats_min, stats_max, True if stats_has_nan else False)

        # Create variant info DataFrame
        variant_info = self._build_variant_info_frame(variant_metadata)

        return dosages, variant_info
    
    cdef void _drop_transport_interrupt(self) except *:
        """Discard an interrupt set aside by the last remote read, if any."""
        cdef void* pending = self.impl.get().take_pending_interrupt()
        if pending != NULL:
            err = <object>pending
            Py_DECREF(err)  # the reference take_pending_interrupt handed over

    cdef void _raise_transport_interrupt(self) except *:
        """Raise the interrupt that ended the last remote read, if one was set aside."""
        cdef void* pending = self.impl.get().take_pending_interrupt()
        if pending == NULL:
            return
        err = <object>pending
        Py_DECREF(err)  # the reference take_pending_interrupt handed over
        raise err

    cdef object _build_variant_info_frame(self, const vector[VariantMetadata]& metadata):
        """Build the variant-info DataFrame from metadata.

        A cdef method, so the metadata is read in place by reference. Through a
        Python-level call, Cython would first convert the whole vector to a list
        of dicts and then back into a fresh vector.

        Columns are filled as already-typed arrays rather than Python lists:
        handed lists, pandas re-infers a dtype per column, which costs more than
        writing the values did. Each entry is read through a pointer, since
        copying a VariantMetadata per variant would copy three std::strings and
        the allele vector with it. Same columns, order, and dtypes as before.
        """
        cdef Py_ssize_t n = metadata.size()
        if n == 0:
            return pd.DataFrame()

        chroms = np.empty(n, dtype=object)
        rsids = np.empty(n, dtype=object)
        refs = np.empty(n, dtype=object)
        alts = np.empty(n, dtype=object)
        positions = np.empty(n, dtype=np.int64)

        cdef object[:] chrom_view = chroms
        cdef object[:] rsid_view = rsids
        cdef object[:] ref_view = refs
        cdef object[:] alt_view = alts
        cdef np.int64_t[:] pos_view = positions

        cdef const VariantMetadata* var
        cdef Py_ssize_t i
        for i in range(n):
            var = &metadata[i]
            chrom_view[i] = var.chromosome.decode('utf-8')
            pos_view[i] = var.position
            rsid_view[i] = var.rsid.decode('utf-8')
            ref_view[i] = var.alleles[0].decode('utf-8') if var.alleles.size() > 0 else ''
            alt_view[i] = var.alleles[1].decode('utf-8') if var.alleles.size() > 1 else ''

        return pd.DataFrame(
            {
                'chrom': chroms,
                'pos': positions,
                'rsid': rsids,
                'ref': refs,
                'alt': alts,
            },
            copy=False,
        )
    
    cdef void _ensure_open(self) except *:
        """Raise unless the reader is open and this thread is not inside one of
        its own loads (a progress callback). Does not wait for another
        thread's load; _hold does."""
        self._after_fork()
        if self._owner == get_ident():
            raise RuntimeError(_REENTRY_MESSAGE)
        if not self.is_open or self._closers > 0:
            raise ValueError("BGEN reader is closed")

    def _closers_waiting(self):
        """Number of close() calls waiting for the reader (for tests)."""
        return self._closers

    cdef void _after_fork(self) except *:
        """In a forked child, start with a fresh lock: the parent's may be held
        by a thread that does not exist here. A remote reader is refused
        outright: its transport (obstore's runtime, an fsspec handle a parent
        thread may have been reopening) does not survive the fork."""
        cdef pid_t pid = getpid()
        if pid != self._pid:
            self._lock = threading.Lock()
            self._owner = 0
            self._closers = 0
            self._pid = pid
            if self._is_remote:
                self._forked_remote = True
        if self._forked_remote:
            raise RuntimeError(
                "a remote BgenReader cannot be used in a forked process; "
                "open a new reader in the child")

    cdef void _hold(self) except *:
        """Hold the reader for one load or iterator block (released by _release).

        Another thread's close() waits for it. A close() already waiting is
        reported before this waits, so a stream of short holds (an iterator's
        blocks) cannot starve it; the lock is not first-come first-served.
        """
        cdef unsigned long tid = get_ident()
        self._after_fork()
        if self._owner == tid:
            raise RuntimeError(_REENTRY_MESSAGE)
        if not self.is_open or self._closers > 0:
            raise ValueError("BGEN reader is closed")
        self._lock.acquire()
        self._owner = tid
        if not self.is_open or self._closers > 0:
            self._owner = 0
            self._lock.release()
            raise ValueError("BGEN reader is closed")

    cdef void _release(self) except *:
        self._owner = 0
        self._lock.release()

    cdef void _close_now(self) except *:
        if self.impl:
            self.impl.get().close()

    def close(self):
        """Close the BGEN reader.

        A load running on another thread is finished first. Calling close()
        from inside one of the reader's own loads (a progress callback) raises
        RuntimeError; close it after the load returns.

        ``samples`` stays readable afterwards. A local file whose embedded
        sample IDs have not been read yet stays memory-mapped (no file
        descriptor is held) until they are read or the reader is freed, so the
        IDs are parsed from the file as it was opened: replacing or truncating
        the file in place before then is undefined. A reader given a .sample
        file, or whose IDs were already read, releases the file here.
        """
        cdef unsigned long tid = get_ident()
        try:
            self._after_fork()
        except RuntimeError:
            # An inherited remote reader: nothing of its transport is touched
            # here; the parent's copy is unaffected.
            self.is_open = False
            return
        if self._owner == tid:
            raise RuntimeError(_REENTRY_MESSAGE)
        if not self.is_open and self._owner == 0:
            return
        self._closers += 1
        try:
            self._lock.acquire()
            try:
                if self.is_open:
                    self._owner = tid
                    self.is_open = False
                    try:
                        self._close_now()
                    finally:
                        self._owner = 0
            finally:
                self._lock.release()
        finally:
            self._closers -= 1

    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
    
    def __dealloc__(self):
        """Cleanup. No load can be running: a load holds a reference."""
        if self._is_remote and (self._forked_remote or getpid() != self._pid):
            # An inherited remote reader in a forked child: closing its
            # transport handle could wait on the parent's event loop or
            # threads, which do not exist here. Leave it to the process exit.
            self.is_open = False
            self.impl.release()
            return
        if self.is_open:
            self._close_now()
            self.is_open = False
    
    # Properties
    @property
    def nsamples(self) -> int:
        """Number of samples."""
        return self.header_info.n_samples
    
    @property
    def nvariants(self) -> int:
        """Number of variants."""
        if self.bgi_reader:
            return self.bgi_reader.get().get_variant_count()
        return self.header_info.n_variants
    
    @property
    def last_dosage_stats(self):
        """Summary of the values the most recent decode wrote, or None.

        Returns ``(min, max, has_nan)``, where min and max ignore missing calls
        (so an all-missing result reports ``inf`` and ``-inf``) and has_nan says
        whether any missing call was written. The block decode collects this as
        it goes, at no meaningful cost, which saves callers a second pass over
        the result. It is None before the first load, for an output dtype
        other than float32 or float64, and for a per-variant (serial) load whose
        decode kernel does not gather it (full-sample v1.1 or 32-bit unphased
        data); callers that need the answer must then compute it from the
        returned array.
        """
        return self.dosage_stats

    @property
    def samples(self) -> List[str]:
        """List of sample IDs (materialized on first access, then cached).

        Taken from ``sample_path`` (ID_2) if given, else the BGEN's embedded
        block, else placeholders ``sample_0 .. sample_{n-1}``. The list cannot
        tell these apart; ``sample_id_source`` can.
        """
        if self.sample_ids is None:
            if self._deferred_sample_ids is not None:
                self._take_deferred_samples()
            if self.sample_ids is None:
                self._load_samples()
        return self.sample_ids

    @property
    def has_embedded_sample_ids(self) -> bool:
        """Whether the BGEN header flags embedded sample IDs (bit 31).

        Independent of ``sample_path``; does not materialize the IDs.
        """
        return self.header_info.has_sample_ids

    @property
    def sample_id_source(self) -> str:
        """``"sample_file"``, ``"embedded"`` or ``"placeholder"``: where
        ``samples`` comes from, without materializing it."""
        if self.sample_path:
            return "sample_file"
        return "embedded" if self.header_info.has_sample_ids else "placeholder"
    
    @property
    def compression(self) -> str:
        """Compression type."""
        if self.header_info.compression == 0:
            return "none"
        elif self.header_info.compression == 1:
            return "zlib"
        elif self.header_info.compression == 2:
            return "zstd"
        else:
            return "unknown"
    
    @property
    def layout(self) -> int:
        """Layout version."""
        return self.header_info.layout
    
    def get_sample_indices(self, sample_ids: List[str]) -> Tuple[List[int], List[str]]:
        """
        Get indices of requested samples.
        
        Parameters
        ----------
        sample_ids : List[str]
            Sample IDs to find
        
        Returns
        -------
        Tuple[List[int], List[str]]
            (indices, found_sample_ids)
        """
        samples = self.samples
        if len(sample_ids) * 3 <= len(samples):
            # Small cohort: index only the samples that were asked for. Building
            # a position for every sample in the file costs far more than the
            # lookups it serves when a study wants a few thousand of half a
            # million. Measured on 500k samples, this wins up to about a third of
            # them and loses beyond that, hence the ratio above; both branches
            # keep the last position of a repeated ID, as a single dict
            # comprehension would.
            wanted = set(sample_ids)
            sample_map = {}
            for i, sid in enumerate(samples):
                if sid in wanted:
                    sample_map[sid] = i
        else:
            sample_map = {sid: i for i, sid in enumerate(samples)}

        indices = []
        found_ids = []
        
        for sid in sample_ids:
            if sid in sample_map:
                indices.append(sample_map[sid])
                found_ids.append(sid)
        
        return indices, found_ids
