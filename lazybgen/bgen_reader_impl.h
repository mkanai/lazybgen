#ifndef LAZYBGEN_BGEN_READER_IMPL_H
#define LAZYBGEN_BGEN_READER_IMPL_H

#include <Python.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "format/genotype_parser.h"  // ColumnStats
#include "format/variant_parser.h"
#include "index/bgi_reader.h"
#include "io/reader_interface.h"

namespace lazybgen {
namespace io {
namespace bgen {

// Import VariantMetadata from the format namespace
using ::lazybgen::bgen::VariantMetadata;

// BGEN header structure
struct BgenHeader {
    uint32_t offset;
    uint32_t n_variants;
    uint32_t n_samples;
    uint32_t flags;
    uint8_t compression;
    uint8_t layout;
    bool has_sample_ids;
};

/**
 * BgenReaderImpl - Main implementation of BGEN file reader
 *
 * This class handles reading BGEN files, managing decompression,
 * and providing efficient access to genetic variants.
 */
/**
 * Summary of the dosage values a block decode wrote.
 *
 * min_value / max_value ignore NaN, so an all-NaN (or empty) block leaves them
 * at +inf / -inf and any range test on them is correctly a no-op. has_nan
 * reports whether any missing call was written.
 *
 * The decode touches every value while it is still hot in cache, so gathering
 * this there costs almost nothing, whereas scanning the finished matrix for the
 * same answers is gigabytes of DRAM traffic per read at biobank scale.
 */
struct DosageStats {
    // Defaulted so a value-initialized instance (an unwritten slot in the
    // per-variant array a block decode fills) is the identity for the fold
    // rather than a zero that would clamp the range to include 0.
    double min_value = std::numeric_limits<double>::infinity();
    double max_value = -std::numeric_limits<double>::infinity();
    bool has_nan = false;
};

// Worker threads a block decode starts when num_threads is 0: on Linux, the
// CPUs this thread may run on (its affinity mask, read on each call) capped by
// the tightest cgroup CPU quota (read once per process); elsewhere, the
// machine's core count.
size_t default_num_threads();

// The tightest cgroup CPU quota for the process described by `cgroup_path`
// (a /proc/self/cgroup file), with mount points and roots taken from
// `mountinfo_path` and `prefix` prepended to each mount point; 0 if none.
// Exposed so tests can point it at a fake cgroup tree.
size_t cgroup_cpu_limit_from(const std::string& mountinfo_path, const std::string& cgroup_path,
                             const std::string& prefix);

// Called by the streaming decodes on the calling thread once every row's
// metadata is known, while the workers may still be decoding. It runs on the
// thread that called the decode, so it may use the interpreter if that thread
// holds the GIL. It must not throw.
using MetadataReadyFn = void (*)(void* context, const std::vector<VariantMetadata>& metadata);

// Progress hook for streamed remote block decodes; see set_progress_hook.
using ProgressHookFn = int (*)(void* context, size_t decoded);

class BgenReaderImpl {
   public:
    /**
     * Constructor
     *
     * @param filename Path to BGEN file
     * @param bgi_filename Path to BGI index file
     * @param storage_options Borrowed dict of kwargs for a remote FileSystem
     * @param remote_transport Which remote transport serves the reads,
     *        "fsspec" or "obstore"; ignored for a local file
     * @param skip_embedded_sample_ids The caller takes its sample IDs from a
     *        .sample file: a remote reader does not fetch the embedded block
     *        (its size and count are still checked), and close() releases the
     *        file instead of keeping it for IDs nobody will ask for
     * @throws std::runtime_error if files cannot be opened
     */
    BgenReaderImpl(const std::string& filename, const std::string& bgi_filename,
                   PyObject* storage_options = nullptr,
                   const std::string& remote_transport = "fsspec",
                   bool skip_embedded_sample_ids = false);

    /**
     * Destructor
     */
    ~BgenReaderImpl();

    /**
     * Get BGEN header information
     *
     * @return Reference to header structure
     */
    const BgenHeader& header() const;

    /**
     * Get sample IDs from BGEN file
     *
     * Returned by reference: at biobank scale this vector holds hundreds of
     * thousands of strings, so callers must not pay for a copy they do not
     * want. A file with no sample block has its placeholder IDs built on the
     * first call rather than at open.
     *
     * @return Reference to the vector of sample IDs
     */
    const std::vector<std::string>& sample_ids();

    /**
     * Stats for the values written by the most recent block decode
     *
     * Only the read_decode_block_* entry points set this; it is meaningless
     * before the first such call.
     *
     * @return Reference to the last block's dosage stats
     */
    const DosageStats& last_block_stats() const;

    /**
     * Build decode-ready variant metadata from BGI index entries, without
     * reading the BGEN file. The genotype location is left unset; variant_size
     * carries the BGI size_in_bytes so the decode path reads the whole record in
     * a single range request (1 GET/variant) and locates the genotype in-buffer.
     * Identity fields (chrom/pos/rsid/alleles) are sourced from the BGI.
     *
     * @param infos Pointer to a contiguous array of BGI index entries
     * @param n Number of entries
     * @return Decode-ready metadata, in input order
     */
    std::vector<VariantMetadata> build_metadata_from_index(const index::VariantInfo* infos,
                                                           size_t n);

    /**
     * Read, inflate, and decode one variant on the calling thread: the
     * per-variant (serial) loop and single-variant loads. The record is
     * inflated into a scratch buffer the reader keeps between calls, so a
     * load of many variants allocates nothing per variant.
     *
     * With sample_indices null, all n_samples dosages are written to out;
     * otherwise the n_indices requested samples are, and every index must
     * already be in [0, n_samples) (BgenReader._validate_sample_indices
     * checks them once per load; the kernels do not). Overloaded on output
     * precision; the double output is the exact widening of the float one.
     *
     * @param metadata Variant metadata (BGI-sourced; variant_size is the record size)
     * @param sample_indices Requested samples, or null for all
     * @param n_indices Number of requested samples (ignored when sample_indices is null)
     * @param out Output column
     * @return Range and missing-call summary of the values written, as the
     *         decode kernel gathered it in the same pass; valid is false for
     *         the kernels that gather none (full-sample v1.1 and 32-bit
     *         unphased), which this does not scan for
     */
    ::lazybgen::bgen::ColumnStats decode_variant(const VariantMetadata& metadata,
                                                 const int* sample_indices, int n_indices,
                                                 float* out);
    ::lazybgen::bgen::ColumnStats decode_variant(const VariantMetadata& metadata,
                                                 const int* sample_indices, int n_indices,
                                                 double* out);

    /**
     * Batched parallel read + decode of an unfiltered (all-samples) block of
     * variants into a column-major (Fortran-order) output buffer. Variant i is
     * written to out[i * out_stride .. i * out_stride + n_samples). Compressed
     * bytes are read on the calling thread; inflate + decode run across
     * num_threads worker threads (0 = default_num_threads(), the CPUs the job
     * may use). Overloaded on output precision (float / double) to match
     * GenotypeParser::compute_dosages_direct.
     *
     * @param block Pointer to a contiguous array of variant metadata
     * @param n_variants Number of variants in the block
     * @param out Output buffer (column-major; out_stride elements per variant)
     * @param out_stride Elements between consecutive variant columns (n_samples)
     * @param num_threads Worker threads (0 = default_num_threads())
     */
    void read_decode_block_parallel(const VariantMetadata* block, size_t n_variants, float* out,
                                    size_t out_stride, size_t num_threads);
    void read_decode_block_parallel(const VariantMetadata* block, size_t n_variants, double* out,
                                    size_t out_stride, size_t num_threads);

    /**
     * Whether the open file can hand out every record in place (a memory-mapped
     * local file), which read_decode_all_streaming requires.
     */
    bool supports_streaming_decode() const;

    /**
     * Whether a multi-variant block decode streams its records over a remote
     * transport (a window of requests, each decoded as it lands) rather than
     * fetching them in batches first. A streamed block is best passed whole:
     * splitting it drains the window at every split.
     */
    bool streams_ranges() const;

    /**
     * An interrupt that ended the last remote read, set aside to be raised as
     * itself (a new reference to the exception, as void*), or null.
     */
    void* take_pending_interrupt();

    /**
     * Decode every variant of the index into a column-major output, all
     * samples, overlapping the index scan with the decode: the calling thread
     * steps the index rows (in file order) while the workers decode the rows
     * already read. Requires supports_streaming_decode(). n_variants is the
     * index's row count and sizes out (out_stride elements per variant).
     *
     * When on_metadata is given, it is called once with the complete metadata
     * on the calling thread as soon as the scan finishes (for an index whose
     * storage order is not the file order, once the rows are in file order),
     * before that thread joins the decode, so work on the metadata overlaps
     * the workers' decode. Each variant is decoded once either way.
     * The region and row variants below take it the same way.
     *
     * @return The rows' metadata, identical to build_metadata_from_index over
     *         bgi.get_all_variants()
     */
    std::vector<VariantMetadata> read_decode_all_streaming(index::BgiReader& bgi, size_t n_variants,
                                                           float* out, size_t out_stride,
                                                           size_t num_threads,
                                                           MetadataReadyFn on_metadata = nullptr,
                                                           void* context = nullptr);
    std::vector<VariantMetadata> read_decode_all_streaming(index::BgiReader& bgi, size_t n_variants,
                                                           double* out, size_t out_stride,
                                                           size_t num_threads,
                                                           MetadataReadyFn on_metadata = nullptr,
                                                           void* context = nullptr);

    /**
     * Decode the rows of bgi.query_region(chromosome, start_pos, end_pos), all
     * samples, in that order, while the calling thread is still stepping them.
     * Requires supports_streaming_decode(). n_variants is
     * bgi.count_region(chromosome, start_pos, end_pos) and sizes out.
     *
     * @return The rows' metadata, identical to build_metadata_from_index over
     *         the same rows
     */
    std::vector<VariantMetadata> read_decode_region_streaming(index::BgiReader& bgi,
                                                              const std::string& chromosome,
                                                              uint32_t start_pos, uint32_t end_pos,
                                                              size_t n_variants, float* out,
                                                              size_t out_stride, size_t num_threads,
                                                              MetadataReadyFn on_metadata = nullptr,
                                                              void* context = nullptr);
    std::vector<VariantMetadata> read_decode_region_streaming(index::BgiReader& bgi,
                                                              const std::string& chromosome,
                                                              uint32_t start_pos, uint32_t end_pos,
                                                              size_t n_variants, double* out,
                                                              size_t out_stride, size_t num_threads,
                                                              MetadataReadyFn on_metadata = nullptr,
                                                              void* context = nullptr);

    /**
     * Decode the given index rows, all samples, in their order, overlapping
     * the metadata build and record lookup with the decode. Requires
     * supports_streaming_decode().
     *
     * @return The rows' metadata, identical to build_metadata_from_index(infos,
     *         n_variants)
     */
    std::vector<VariantMetadata> read_decode_rows_streaming(const index::VariantInfo* infos,
                                                            size_t n_variants, float* out,
                                                            size_t out_stride, size_t num_threads,
                                                            MetadataReadyFn on_metadata = nullptr,
                                                            void* context = nullptr);
    std::vector<VariantMetadata> read_decode_rows_streaming(const index::VariantInfo* infos,
                                                            size_t n_variants, double* out,
                                                            size_t out_stride, size_t num_threads,
                                                            MetadataReadyFn on_metadata = nullptr,
                                                            void* context = nullptr);

    /**
     * Sample-filtered (cohort) counterpart of read_decode_block_parallel. Each
     * variant's full block is still inflated (decompression is independent of
     * cohort size), but only the n_indices requested samples are decoded, via
     * the filtered SIMD kernel. Variant i is written to
     * out[i * out_stride .. i * out_stride + n_indices). out_stride = n_indices.
     * Overloaded on output precision (float / double).
     */
    void read_decode_block_filtered_parallel(const VariantMetadata* block, size_t n_variants,
                                             const int* sample_indices, int n_indices, float* out,
                                             size_t out_stride, size_t num_threads);
    void read_decode_block_filtered_parallel(const VariantMetadata* block, size_t n_variants,
                                             const int* sample_indices, int n_indices, double* out,
                                             size_t out_stride, size_t num_threads);

    /**
     * Number of worker threads used by the parallel block decode path
     * (0 = default_num_threads(), the CPUs the job may use).
     */
    size_t num_threads() const;

    /**
     * Set the decode routing flag.
     *
     * @param type "sequential" (per-variant loop) or "parallel" (block decode
     *             across worker threads). The stored decompressor is always
     *             sequential; this flag selects the multi-variant decode path.
     */
    void set_decompressor_type(const std::string& type);

    /**
     * Get the active decode routing flag
     *
     * @return "sequential" or "parallel"
     */
    std::string decompressor_type() const;

    /**
     * Set the worker-thread count used by the parallel block decode path
     *
     * @param n Number of threads (0 = default_num_threads(), the CPUs the job may use)
     */
    void set_num_threads(size_t n);

    /**
     * Progress hook for streamed remote block decodes (streams_ranges()):
     * called on the calling thread with the number of variants decoded so far,
     * as it grows and once more at the end with the block's size. A nonzero
     * return stops the decode with an error. Null clears it. Other decode
     * paths ignore it.
     */
    using ProgressHook = ProgressHookFn;
    void set_progress_hook(ProgressHook hook, void* context);

    /**
     * Size the remote readahead block (in bytes) to the access pattern.
     *
     * For remote (fsspec) readers this controls how much each random-access
     * read fetches: a large block coalesces neighboring variants on dense
     * selections, a one-variant block avoids over-fetching on scattered ones.
     * No-op for local readers. The reader clamps to a sane range.
     *
     * @param block_size Suggested readahead block size in bytes
     */
    void set_read_block_size(size_t block_size);

    /**
     * Check if file is open
     *
     * @return true if file is open
     */
    bool is_open() const;

    /**
     * Close the file
     */
    void close();

    /**
     * Tell the reader its embedded sample IDs will not be read (the caller
     * supplies a .sample file), so close() releases the file instead of
     * keeping it mapped for them.
     */
    void discard_embedded_sample_ids();

   private:
    // Implementation details hidden with pimpl
    class Impl;
    std::unique_ptr<Impl> pimpl_;
};

}  // namespace bgen
}  // namespace io
}  // namespace lazybgen

#endif  // LAZYBGEN_BGEN_READER_IMPL_H