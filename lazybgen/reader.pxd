# cython: language_level=3
# Cython declarations for new BGEN reader implementation

from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t, int32_t
from libcpp.string cimport string
from libcpp.vector cimport vector
from libcpp.memory cimport unique_ptr, shared_ptr
from libcpp.utility cimport move
from libcpp cimport bool
from libcpp.unordered_map cimport unordered_map

# Import numpy array API
cimport numpy as np

# BGEN structures from C++
cdef extern from "bgen_reader_impl.h" namespace "lazybgen::io::bgen":
    cdef struct BgenHeader:
        uint32_t offset
        uint32_t n_variants
        uint32_t n_samples
        uint32_t flags
        uint8_t compression
        uint8_t layout
        bool has_sample_ids

cdef extern from "format/variant_parser.h" namespace "lazybgen::bgen":
    cdef struct VariantMetadata:
        uint64_t file_offset
        string varid
        string rsid
        string chromosome
        uint32_t position
        uint16_t n_alleles
        vector[string] alleles
        uint64_t genotype_offset
        uint32_t genotype_length
        uint32_t variant_size

# Per-column summary a decode kernel gathers in its decode pass
cdef extern from "format/genotype_parser.h" namespace "lazybgen::bgen":
    cdef struct ColumnStats:
        double min_value
        double max_value
        bool has_nan
        bool valid

# BGI variant info structure
cdef extern from "bgi_reader.h" namespace "lazybgen::io::bgen::index":
    cdef struct VariantInfo:
        uint64_t file_offset
        uint32_t variant_size
        string chromosome
        uint32_t position
        string rsid
        string varid
        uint16_t n_alleles
        string allele1
        string allele2

# BGI index reader
cdef extern from "bgi_reader.h" namespace "lazybgen::io::bgen::index":
    cdef cppclass BgiReader:
        BgiReader(const string& filename) except +

        # Query methods
        vector[VariantInfo] query_region(
            const string& chromosome, uint32_t start_pos, uint32_t end_pos) except +
        vector[VariantInfo] find_variants_by_filter(
            const string& chromosome,
            const vector[uint32_t]& positions,
            const vector[string]& alleles1,
            const vector[string]& alleles2,
            size_t batch_size) except +
        vector[VariantInfo] get_all_variants() except +

        size_t count_region(
            const string& chromosome, uint32_t start_pos, uint32_t end_pos) except +
        bint region_query_uses_index() except +

        # Index info
        size_t get_variant_count() except +

# Main BGEN reader class
cdef extern from "bgen_reader_impl.h" namespace "lazybgen::io::bgen":
    size_t default_num_threads()
    size_t cgroup_cpu_limit_from(const string& mountinfo_path, const string& cgroup_path, const string& prefix)

cdef extern from "bgen_reader_impl.h" namespace "lazybgen::io::bgen":
    ctypedef void (*MetadataReadyFn)(void* context, const vector[VariantMetadata]& metadata) noexcept
    ctypedef int (*ProgressHookFn)(void* context, size_t decoded) noexcept

cdef extern from "bgen_reader_impl.h" namespace "lazybgen::io::bgen":
    cdef struct DosageStats:
        double min_value
        double max_value
        bool has_nan

    cdef cppclass BgenReaderImpl:
        BgenReaderImpl(const string& filename, const string& bgi_filename, object storage_options,
                       const string& remote_transport, bint skip_embedded_sample_ids) except +
        
        # Header access
        const BgenHeader& header() except +

        # Sample access
        const vector[string]& sample_ids() except +
        const DosageStats& last_block_stats() except +

        # Variant access
        vector[VariantMetadata] build_metadata_from_index(const VariantInfo* infos, size_t n) except +
        # Single-variant read + inflate + decode on the calling thread (the
        # serial loop). sample_indices NULL means all samples.
        # Returns the summary the decode kernel gathered (valid false if none).
        ColumnStats decode_variant(const VariantMetadata& metadata, const int* sample_indices,
                                   int n_indices, float* out) except +
        ColumnStats decode_variant(const VariantMetadata& metadata, const int* sample_indices,
                                   int n_indices, double* out) except +

        # Batched parallel read + decode (unfiltered, all samples). Overloaded on
        # output precision; writes column-major into out (out_stride per variant).
        void read_decode_block_parallel(const VariantMetadata* block, size_t n_variants,
                                        float* out, size_t out_stride, size_t num_threads) except +
        void read_decode_block_parallel(const VariantMetadata* block, size_t n_variants,
                                        double* out, size_t out_stride, size_t num_threads) except +
        # Whole-index decode that overlaps the index scan with the decode
        # (memory-mapped local files only; see supports_streaming_decode).
        bint supports_streaming_decode() except +
        bint streams_ranges() except +
        void* take_pending_interrupt()
        vector[VariantMetadata] read_decode_all_streaming(BgiReader& bgi, size_t n_variants,
                                                          float* out, size_t out_stride,
                                                          size_t num_threads,
                                                          MetadataReadyFn on_metadata,
                                                          void* context) except +
        vector[VariantMetadata] read_decode_all_streaming(BgiReader& bgi, size_t n_variants,
                                                          double* out, size_t out_stride,
                                                          size_t num_threads,
                                                          MetadataReadyFn on_metadata,
                                                          void* context) except +
        # Region and variant-filter counterparts (same requirements).
        vector[VariantMetadata] read_decode_region_streaming(BgiReader& bgi, const string& chromosome,
                                                             uint32_t start_pos, uint32_t end_pos,
                                                             size_t n_variants, float* out,
                                                             size_t out_stride, size_t num_threads,
                                                             MetadataReadyFn on_metadata, void* context) except +
        vector[VariantMetadata] read_decode_region_streaming(BgiReader& bgi, const string& chromosome,
                                                             uint32_t start_pos, uint32_t end_pos,
                                                             size_t n_variants, double* out,
                                                             size_t out_stride, size_t num_threads,
                                                             MetadataReadyFn on_metadata, void* context) except +
        vector[VariantMetadata] read_decode_rows_streaming(const VariantInfo* infos, size_t n_variants,
                                                           float* out, size_t out_stride,
                                                           size_t num_threads,
                                                           MetadataReadyFn on_metadata, void* context) except +
        vector[VariantMetadata] read_decode_rows_streaming(const VariantInfo* infos, size_t n_variants,
                                                           double* out, size_t out_stride,
                                                           size_t num_threads,
                                                           MetadataReadyFn on_metadata, void* context) except +
        # Sample-filtered (cohort) parallel decode. Overloaded on output precision.
        void read_decode_block_filtered_parallel(const VariantMetadata* block, size_t n_variants,
                                                 const int* sample_indices, int n_indices,
                                                 float* out, size_t out_stride,
                                                 size_t num_threads) except +
        void read_decode_block_filtered_parallel(const VariantMetadata* block, size_t n_variants,
                                                 const int* sample_indices, int n_indices,
                                                 double* out, size_t out_stride,
                                                 size_t num_threads) except +

        # Decompressor configuration
        void set_decompressor_type(const string& type) except +
        string decompressor_type() except +
        size_t num_threads() except +
        void set_num_threads(size_t n) except +
        void set_progress_hook(ProgressHookFn hook, void* context)
        void set_read_block_size(size_t block_size) except +
        
        # File info
        bool is_open() except +
        void close() except +
        void discard_embedded_sample_ids() except +

# Cython wrapper classes
cdef class BgenReader:
    cdef unique_ptr[BgenReaderImpl] impl
    cdef unique_ptr[BgiReader] bgi_reader
    cdef BgenHeader header_info
    cdef list sample_ids
    cdef tuple _deferred_sample_ids
    cdef bool is_open
    cdef str file_path
    cdef str bgi_path
    cdef str sample_path
    cdef object dosage_stats
    cdef object storage_options
    cdef readonly str remote_backend
    # One lock, held by each load and iterator block, set_decompressor_type
    # and close(). _owner is the holding thread (0 when none), so a re-entrant
    # call from it (a progress callback) raises instead of deadlocking.
    # _closers counts close() calls waiting for it. _pid is the process that
    # made the lock (a forked child starts with a fresh one).
    cdef object _lock
    cdef unsigned long _owner
    cdef int _closers
    cdef long _pid
    cdef bint _initialized
    cdef bint _is_remote
    cdef bint _forked_remote

    # Private methods
    cdef str _build_reader(self, str file_path, str bgi_path, object storage_options,
                           str backend, bint skip_embedded_sample_ids,
                           unique_ptr[BgenReaderImpl]& impl_out,
                           unique_ptr[BgiReader]& bgi_out)
    cdef void _load_samples(self) except *
    cdef void _take_deferred_samples(self) except *
    cdef list _sample_ids_from_bgen(self)
    cdef void _ensure_open(self) except *
    cdef void _after_fork(self) except *
    cdef void _hold(self) except *
    cdef void _release(self) except *
    cdef void _raise_transport_interrupt(self) except *
    cdef void _drop_transport_interrupt(self) except *
    cdef void _close_now(self) except *
    cdef np.ndarray _validate_sample_indices(self, object sample_indices)
    cdef void _filter_to_native(self, variant_filter, string& cpp_chrom,
                                vector[uint32_t]& positions, vector[string]& alleles1,
                                vector[string]& alleles2) except *
    cdef vector[VariantMetadata] _metadata_from_variant_infos(self, vector[VariantInfo]& variant_infos)
    cdef vector[VariantInfo] _resolve_variant_infos(self, region_chrom, region_start, region_end,
                                                    bint has_filter, string& cpp_chrom,
                                                    vector[uint32_t]& positions, vector[string]& alleles1,
                                                    vector[string]& alleles2) except *
    cdef void _tune_remote_block_size(self, vector[VariantInfo]& infos, Py_ssize_t start, Py_ssize_t end,
                                      bint block_dtype) except *
    cdef tuple _load_block_from_variant_infos(self, vector[VariantInfo]& variant_infos, Py_ssize_t start, Py_ssize_t end, np.ndarray sample_indices, dtype)
    cdef object _load_all_streaming(self, np.ndarray sample_indices, dtype, progress_callback)
    cdef bint _can_stream_selection(self, np.ndarray sample_indices, dtype, progress_callback) except -1
    cdef object _load_region_streaming(self, string chrom, uint32_t start, uint32_t end, dtype)
    cdef object _load_rows_streaming(self, vector[VariantInfo]& variant_infos, dtype)
    cdef tuple _finish_streamed(self, dosages, const vector[VariantMetadata]& metadata, list frame_box)
    cdef tuple _load_variants_from_metadata(
        self, vector[VariantMetadata]& metadata, np.ndarray sample_indices,
        dtype, progress_callback)
    cdef object _build_variant_info_frame(self, const vector[VariantMetadata]& metadata)