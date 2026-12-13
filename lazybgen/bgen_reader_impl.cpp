#include "bgen_reader_impl.h"

#include "format/simd_target.h"
#if defined(LAZYBGEN_X86_AVX2)
#include <immintrin.h>
#endif

#include "format/bgen_header.h"
#include "format/genotype_parser.h"
#include "format/genotype_parser_simd.h"  // cpu_has_avx2
#include "format/variant_parser.h"
#include "index/bgi_reader.h"
#include "io/fsspec_file_reader.h"
#include <fcntl.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <fstream>
#include <sstream>
#include <limits>
#include <mutex>
#include <thread>

#include "decompress/compression_utils.h"

namespace lazybgen {
namespace io {
namespace bgen {

namespace {
bool is_remote_scheme(const std::string& f) {
    return f.rfind("gs://", 0) == 0 || f.rfind("s3://", 0) == 0;
}

// CPUs a cgroup quota allows ("max" or unset -> 0, meaning no limit). v2 keeps
// "quota period" in cpu.max; v1 keeps the two in cpu.cfs_quota_us and
// cpu.cfs_period_us, with quota -1 for unlimited. A fractional quota rounds up.
size_t quota_cpus(long long quota, long long period) {
    if (quota <= 0 || period <= 0) {
        return 0;
    }
    return static_cast<size_t>(std::max<long long>(1, (quota + period - 1) / period));
}

size_t cgroup_v2_cpus(const std::string& dir) {
    std::ifstream f(dir + "/cpu.max");
    std::string quota;
    long long period = 0;
    if (!(f >> quota >> period) || quota == "max") {
        return 0;
    }
    try {
        return quota_cpus(std::stoll(quota), period);
    } catch (const std::exception&) {
        return 0;
    }
}

size_t cgroup_v1_cpus(const std::string& dir) {
    long long quota = -1;
    long long period = 0;
    std::ifstream fq(dir + "/cpu.cfs_quota_us");
    std::ifstream fp(dir + "/cpu.cfs_period_us");
    if (!(fq >> quota) || !(fp >> period)) {
        return 0;
    }
    return quota_cpus(quota, period);
}

// mountinfo escapes space, tab, newline and backslash in paths as \ooo.
std::string unescape_mount_path(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size() &&
            std::isdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isdigit(static_cast<unsigned char>(s[i + 2])) &&
            std::isdigit(static_cast<unsigned char>(s[i + 3]))) {
            out.push_back(static_cast<char>((s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 +
                                            (s[i + 3] - '0')));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

bool has_token(const std::string& list, const std::string& token) {
    return ("," + list + ",").find("," + token + ",") != std::string::npos;
}

}  // namespace

// Tightest CPU quota on this process's cgroup or any ancestor visible in its
// mount, or 0. Mount points and mount roots come from mountinfo rather than
// being assumed: a v1 cpu controller may be mounted at cpu,cpuacct while
// /proc/self/cgroup lists it as cpuacct,cpu, and a container's cgroup mount is
// often rooted below the hierarchy's root, so the process's cgroup path must
// be taken relative to that root. A path outside the mount's root (a container
// without a cgroup namespace) falls back to the mount point's own files.
// `prefix` is prepended to every mount point, so tests can use a fake tree.
size_t cgroup_cpu_limit_from(const std::string& mountinfo_path, const std::string& cgroup_path,
                             const std::string& prefix) {
    struct Mount {
        bool v2;
        std::string root;
        std::string point;
    };
    std::vector<Mount> mounts;
    {
        std::ifstream f(mountinfo_path);
        std::string line;
        while (std::getline(f, line)) {
            // id parent major:minor root mount-point options [optional...] - fstype source super-options
            std::istringstream in(line);
            std::vector<std::string> fields;
            std::string w;
            while (in >> w) {
                fields.push_back(w);
            }
            size_t dash = 0;
            while (dash < fields.size() && fields[dash] != "-") {
                ++dash;
            }
            if (fields.size() < 5 || dash + 3 > fields.size()) {
                continue;
            }
            const std::string& fstype = fields[dash + 1];
            const std::string& superopts = dash + 3 < fields.size() ? fields[dash + 3] : std::string();
            if (fstype == "cgroup2") {
                mounts.push_back({true, unescape_mount_path(fields[3]), unescape_mount_path(fields[4])});
            } else if (fstype == "cgroup" && has_token(superopts, "cpu")) {
                mounts.push_back({false, unescape_mount_path(fields[3]), unescape_mount_path(fields[4])});
            }
        }
    }

    size_t limit = 0;
    auto take = [&limit](size_t n) {
        if (n > 0 && (limit == 0 || n < limit)) {
            limit = n;
        }
    };
    std::ifstream f(cgroup_path);
    std::string line;
    while (std::getline(f, line)) {
        // "hierarchy-id:controllers:path"; v2 is "0::path".
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string controllers = line.substr(a + 1, b - a - 1);
        const std::string path = line.substr(b + 1);
        const bool v2 = controllers.empty();
        if (!v2 && !has_token(controllers, "cpu")) {
            continue;
        }
        // The process's cgroup relative to each mount's root, for the mounts
        // whose root contains it. A mount of some other subtree (a runtime or
        // monitoring agent bind-mounting a container's cgroup, say) says
        // nothing about this process, so its quota is not taken. Only when no
        // mount resolves the path (a container whose cgroup namespace hides
        // the real path) is the process taken to sit at the mount point.
        std::vector<std::pair<const Mount*, std::string>> resolved;
        for (const Mount& m : mounts) {
            if (m.v2 != v2) {
                continue;
            }
            if (m.root == "/") {
                resolved.emplace_back(&m, path.empty() ? "/" : path);
            } else if (path == m.root) {
                resolved.emplace_back(&m, "/");
            } else if (path.compare(0, m.root.size() + 1, m.root + "/") == 0) {
                resolved.emplace_back(&m, path.substr(m.root.size()));
            }
        }
        if (resolved.empty()) {
            for (const Mount& m : mounts) {
                if (m.v2 == v2) {
                    resolved.emplace_back(&m, "/");
                }
            }
        }
        for (auto& entry : resolved) {
            const Mount& m = *entry.first;
            std::string rel = entry.second;
            // Walk from the process's cgroup up to the mount point; a parent's
            // quota caps its children.
            while (true) {
                const std::string dir = prefix + m.point + (rel == "/" ? std::string() : rel);
                take(v2 ? cgroup_v2_cpus(dir) : cgroup_v1_cpus(dir));
                if (rel == "/") {
                    break;
                }
                const size_t slash = rel.find_last_of('/');
                rel = slash == 0 || slash == std::string::npos ? "/" : rel.substr(0, slash);
            }
        }
    }
    return limit;
}

namespace {
#if defined(__linux__)
// CPUs in this thread's affinity mask, or 0 if unknown. The mask is read with a
// buffer that grows until the kernel accepts it, so a machine with more CPUs
// than a cpu_set_t holds still reports them.
size_t affinity_cpus() {
    for (int ncpu = CPU_SETSIZE; ncpu <= (1 << 20); ncpu *= 2) {
        cpu_set_t* set = CPU_ALLOC(ncpu);
        if (!set) {
            return 0;
        }
        const size_t bytes = CPU_ALLOC_SIZE(ncpu);
        CPU_ZERO_S(bytes, set);
        const int rc = sched_getaffinity(0, bytes, set);
        const int count = rc == 0 ? CPU_COUNT_S(bytes, set) : 0;
        const bool too_small = rc != 0 && errno == EINVAL;
        CPU_FREE(set);
        if (rc == 0) {
            return count > 0 ? static_cast<size_t>(count) : 0;
        }
        if (!too_small) {
            return 0;
        }
    }
    return 0;
}

// The cgroup quota, read once per process: parsing mountinfo costs tens of
// microseconds, and this is consulted on every block decode. A forked child
// re-reads it, since it may have been moved to another cgroup. No lock: a
// child forked while another thread held one would deadlock on its first
// decode. Threads racing on the first call each compute the same value, and
// the release/acquire pair publishes the value before the pid that marks it.
size_t cached_cgroup_cpu_limit() {
    static std::atomic<pid_t> cached_pid{-1};
    static std::atomic<size_t> cached{0};
    const pid_t pid = getpid();
    if (cached_pid.load(std::memory_order_acquire) != pid) {
        cached.store(cgroup_cpu_limit_from("/proc/self/mountinfo", "/proc/self/cgroup", ""),
                     std::memory_order_relaxed);
        cached_pid.store(pid, std::memory_order_release);
    }
    return cached.load(std::memory_order_relaxed);
}
#endif

}  // namespace

size_t default_num_threads() {
    size_t cpus = std::thread::hardware_concurrency();
#if defined(__linux__)
    // A SLURM allocation, taskset or a container cpuset narrows the CPUs this
    // process may run on without changing the machine's core count, and a
    // cgroup quota limits how much of them it may use. Starting one worker per
    // core of the machine then oversubscribes the job. The affinity mask is read
    // on every call (one system call), so a later taskset or a forked child
    // pinned to fewer CPUs is seen.
    const size_t allowed = affinity_cpus();
    if (allowed > 0 && (cpus == 0 || allowed < cpus)) {
        cpus = allowed;
    }
    const size_t quota = cached_cgroup_cpu_limit();
    if (quota > 0 && (cpus == 0 || quota < cpus)) {
        cpus = quota;
    }
#endif
    return cpus == 0 ? static_cast<size_t>(1) : cpus;
}

// Using directives for nested namespaces
using index::BgiReader;
using ::lazybgen::bgen::BgenHeaderParser;
using ::lazybgen::bgen::CompressionType;
using ::lazybgen::bgen::LayoutType;
using ::lazybgen::bgen::SampleBlockParser;
using ::lazybgen::bgen::VariantMetadata;
using ::lazybgen::bgen::VariantParser;

// Decompress namespace
namespace decompress = ::lazybgen::bgen::decompress;

namespace {

// Filtered (sample-subset) decode of one already-decompressed variant into an
// output column. Overloaded on output precision so the filtered paths work for
// both dtypes: GenotypeParser::compute_dosages_filtered is float-only, so the
// float overload writes straight into the column, while the double overload
// decodes into a thread-local float scratch and widens (output is the exact
// widening of the float decode). The kernel fills stats with the range of the
// float values, which widening does not change.
inline void filtered_decode_into(float* out_col, const uint8_t* buf, size_t size,
                                 ::lazybgen::bgen::LayoutType layout, uint32_t n_samples,
                                 uint16_t n_alleles, const int* sample_indices, int n_indices,
                                 ::lazybgen::bgen::ColumnStats* stats) {
    ::lazybgen::bgen::GenotypeParser::compute_dosages_filtered(
        buf, size, layout, ::lazybgen::bgen::CompressionType::None, n_samples, n_alleles,
        sample_indices, n_indices, out_col, stats);
}

inline void filtered_decode_into(double* out_col, const uint8_t* buf, size_t size,
                                 ::lazybgen::bgen::LayoutType layout, uint32_t n_samples,
                                 uint16_t n_alleles, const int* sample_indices, int n_indices,
                                 ::lazybgen::bgen::ColumnStats* stats) {
    thread_local std::vector<float> scratch;
    if (static_cast<int>(scratch.size()) < n_indices) {
        scratch.resize(n_indices);
    }
    ::lazybgen::bgen::GenotypeParser::compute_dosages_filtered(
        buf, size, layout, ::lazybgen::bgen::CompressionType::None, n_samples, n_alleles,
        sample_indices, n_indices, scratch.data(), stats);
    for (int k = 0; k < n_indices; ++k) {
        out_col[k] = static_cast<double>(scratch[k]);
    }
}

}  // namespace

// Regular file reader implementation
class RegularFileReader : public FileReader {
   public:
    explicit RegularFileReader(const std::string& filename) : filename_(filename), file_size_(0) {
        file_.open(filename, std::ios::binary);
        if (!file_.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }

        // Get file size
        file_.seekg(0, std::ios::end);
        file_size_ = file_.tellg();
        file_.seekg(0, std::ios::beg);
    }

    ~RegularFileReader() override {
        close();
    }

    size_t read(uint8_t* buffer, size_t size) override {
        if (!file_.is_open()) {
            return 0;
        }
        file_.read(reinterpret_cast<char*>(buffer), size);
        return file_.gcount();
    }

    size_t read_at(uint64_t offset, uint8_t* buffer, size_t size) override {
        if (!file_.is_open()) {
            return 0;
        }
        auto current_pos = file_.tellg();
        file_.seekg(offset);
        size_t bytes_read = read(buffer, size);
        // A short read sets eof/fail, and a stream in that state ignores
        // seekg, so clear it before restoring the position.
        file_.clear();
        file_.seekg(current_pos);
        return bytes_read;
    }

    void seek(uint64_t offset) override {
        if (file_.is_open()) {
            file_.seekg(offset);
        }
    }

    uint64_t tell() const override {
        if (!file_.is_open()) {
            return 0;
        }
        return file_.tellg();
    }

    uint64_t size() const override {
        return file_size_;
    }

    bool is_open() const override {
        return file_.is_open();
    }

    void close() override {
        if (file_.is_open()) {
            file_.close();
        }
    }

    const std::string& filename() const override {
        return filename_;
    }

   private:
    std::string filename_;
    mutable std::ifstream file_;
    uint64_t file_size_;
};

// Memory-mapped file reader implementation
class MMapFileReader : public FileReader {
   public:
    explicit MMapFileReader(const std::string& filename)
        : filename_(filename), data_(nullptr), file_size_(0), current_pos_(0), fd_(-1) {
        // Open file
        fd_ = ::open(filename.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open file: " + filename);
        }

        // Get file size
        struct stat st;
        if (fstat(fd_, &st) < 0) {
            ::close(fd_);
            throw std::runtime_error("Failed to stat file: " + filename);
        }
        file_size_ = st.st_size;

        // Memory map the file
        data_ = static_cast<uint8_t*>(mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("Failed to mmap file: " + filename);
        }
        // The mapping stays valid without the descriptor, so do not hold one
        // per open reader (a process keeping many readers would otherwise run
        // into its open-file limit).
        ::close(fd_);
        fd_ = -1;

        // Let the kernel adapt its readahead to the actual access pattern
        // (MADV_NORMAL): it ramps up for sequential scans (full-file / large
        // contiguous region decodes) and stays modest for indexed lookups. The
        // alternative, MADV_RANDOM, disables readahead entirely, which suits
        // scattered point reads but makes a cold full/region scan fault one page
        // at a time off disk (an order of magnitude slower than warm). Local
        // readahead over-fetch is nearly free (page cache, fast disk), unlike the
        // remote byte-range path, which sizes its own block (choose_remote_block_size).
        madvise(data_, file_size_, MADV_NORMAL);
    }

    ~MMapFileReader() override {
        close();
    }

    size_t read(uint8_t* buffer, size_t size) override {
        if (!data_ || current_pos_ >= file_size_) {
            return 0;
        }

        size_t bytes_to_read = std::min(size, static_cast<size_t>(file_size_ - current_pos_));
        memcpy(buffer, data_ + current_pos_, bytes_to_read);
        current_pos_ += bytes_to_read;
        return bytes_to_read;
    }

    size_t read_at(uint64_t offset, uint8_t* buffer, size_t size) override {
        if (!data_ || offset >= file_size_) {
            return 0;
        }

        size_t bytes_to_read = std::min(size, static_cast<size_t>(file_size_ - offset));
        memcpy(buffer, data_ + offset, bytes_to_read);
        return bytes_to_read;
    }

    // The whole file is already mapped, so any in-bounds range can be handed
    // out in place. Out-of-bounds ranges return nullptr and the caller falls
    // back to read_at, which clamps to EOF and reports the short read.
    const uint8_t* view_at(uint64_t offset, size_t size) const override {
        if (!data_ || offset > file_size_ || size > file_size_ - offset) {
            return nullptr;
        }
        return data_ + offset;
    }

    void seek(uint64_t offset) override {
        current_pos_ = std::min(offset, file_size_);
    }

    uint64_t tell() const override {
        return current_pos_;
    }

    uint64_t size() const override {
        return file_size_;
    }

    bool is_open() const override {
        return data_ != nullptr;
    }

    void close() override {
        if (data_ && data_ != MAP_FAILED) {
            munmap(data_, file_size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    const std::string& filename() const override {
        return filename_;
    }

   private:
    std::string filename_;
    uint8_t* data_;
    uint64_t file_size_;
    uint64_t current_pos_;
    int fd_;
};

// Implementation class (pimpl idiom)
class BgenReaderImpl::Impl {
   public:
    // Constructor
    Impl(const std::string& filename, const std::string& bgi_filename,
         PyObject* storage_options = nullptr, const std::string& remote_transport = "fsspec",
         bool skip_embedded_sample_ids = false)
        : filename_(filename),
          bgi_filename_(bgi_filename),
          file_reader_(),
          header_(),
          sample_ids_(),
          is_open_(false),
          num_threads_(0),
          decompressor_type_("sequential") {
        try {
            // Open the BGEN file
            open_file(storage_options, remote_transport);

            // Read and parse header
            parse_header();

            // Read sample IDs if present. A caller with a .sample file never
            // uses the embedded ones, so their block is not even fetched; the
            // discarded state is set first, so close() releases a remote reader
            // whatever happens later in the caller's own setup.
            embedded_ids_discarded_ = skip_embedded_sample_ids;
            read_sample_ids();

            is_open_ = true;
        } catch (const std::exception& e) {
            // Clean up on error
            close();
            throw;
        }
    }

    // Destructor
    ~Impl() {
        close();
        release_id_reader();
    }

    // Get header
    const BgenHeader& header() const {
        return header_;
    }

    // Get sample IDs. A file with no sample block carries placeholder IDs, which
    // are built here on demand: generating them at open costs one string per
    // sample (hundreds of thousands at biobank scale) for a list most reads
    // never look at, and callers that supply their own .sample file discard
    // them outright.
    const std::vector<std::string>& sample_ids() {
        if (header_.has_sample_ids && !embedded_ids_loaded_) {
            load_embedded_sample_ids();
        }
        if (sample_ids_.empty() && !header_.has_sample_ids && header_.n_samples > 0) {
            sample_ids_.reserve(header_.n_samples);
            for (uint32_t i = 0; i < header_.n_samples; ++i) {
                sample_ids_.push_back("sample_" + std::to_string(i));
            }
        }
        return sample_ids_;
    }

    // Build decode-ready metadata from BGI index entries without touching the
    // file. The genotype location (genotype_offset / genotype_length) is left
    // unset (0); variant_size carries the BGI size_in_bytes so the decode path
    // reads the whole record in a single range request (1 GET/variant) and parses
    // the ID block in-buffer to locate the genotype. Identity fields
    // (chrom/pos/rsid/alleles) are sourced from the BGI, not the bgen record.
    std::vector<VariantMetadata> build_metadata_from_index(const index::VariantInfo* infos,
                                                           size_t n) {
        std::vector<VariantMetadata> out;
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(metadata_from_info(infos[i]));
        }
        return out;
    }

    // One BGI entry as decode-ready metadata (see build_metadata_from_index).
    static VariantMetadata metadata_from_info(const index::VariantInfo& info) {
        // The reader trusts the BGI; only a zero record size is unusable
        // (the one-GET read would fetch nothing), so guard against just that.
        if (info.variant_size == 0) {
            throw std::runtime_error("BGI entry has zero size_in_bytes at file offset " +
                                     std::to_string(info.file_offset));
        }
        VariantMetadata md;
        md.file_offset = info.file_offset;
        md.variant_size = info.variant_size;
        md.varid = info.varid;
        md.rsid = info.rsid;
        md.chromosome = info.chromosome;
        md.position = info.position;
        md.n_alleles = info.n_alleles;
        md.alleles.reserve(2);
        md.alleles.push_back(info.allele1);
        md.alleles.push_back(info.allele2);
        md.genotype_offset = 0;
        md.genotype_length = 0;
        return md;
    }

    // Locate the genotype payload to decompress within [gdata, gdata + glen) and
    // compute its declared uncompressed size. For v1.2 this strips the 4-byte D
    // field (the uncompressed length) and validates it against a per-sample
    // bound; for v1.1 the uncompressed size is fixed at n_samples * 6.
    // Uncompressed BGEN is rejected. All size arithmetic is done in size_t so the
    // byte reconstruction and the bound cannot overflow on a crafted header. The
    // single source of truth for the v1.2 prologue, shared by the per-variant and
    // batched block paths.
    void locate_genotype_payload(const uint8_t* gdata, size_t glen,
                                 decompress::CompressionType comp_type, const uint8_t*& out_ptr,
                                 size_t& out_compressed, size_t& out_uncompressed) const {
        if (comp_type == decompress::CompressionType::None) {
            throw std::runtime_error(
                "Uncompressed BGEN files are not supported. "
                "Please use compressed BGEN files (zlib or zstd). "
                "You can compress your BGEN file using bgenix or qctool2.");
        }
        const uint8_t* dp = gdata;
        size_t compressed_size = glen;
        size_t uncompressed_size = 0;
        if (header_.layout == 2) {  // v1.2: block starts with the 4-byte D field.
            if (compressed_size < 4) {
                throw std::runtime_error("Invalid compressed genotype data size for v1.2 variant");
            }
            uncompressed_size = static_cast<size_t>(dp[0]) | (static_cast<size_t>(dp[1]) << 8) |
                                (static_cast<size_t>(dp[2]) << 16) |
                                (static_cast<size_t>(dp[3]) << 24);
            size_t max_expected_size = static_cast<size_t>(header_.n_samples) * 10 + 1000;
            if (uncompressed_size > max_expected_size || uncompressed_size == 0) {
                throw std::runtime_error(
                    "Invalid uncompressed size in BGEN file: " + std::to_string(uncompressed_size) +
                    " bytes. Expected at most " + std::to_string(max_expected_size) +
                    " bytes for " + std::to_string(header_.n_samples) + " samples.");
            }
            dp += 4;
            compressed_size -= 4;
        } else {  // v1.1
            uncompressed_size = static_cast<size_t>(header_.n_samples) * 6;  // 3 * 2 bytes/sample
        }
        out_ptr = dp;
        out_compressed = compressed_size;
        out_uncompressed = uncompressed_size;
    }

    // Locate the compressed genotype payload of one whole record (the
    // variant_size bytes at record): skip the ID block in place (its fields are
    // never used; identity comes from the BGI), check the declared block fits
    // the record, then strip the v1.2 D field as locate_genotype_payload does.
    void locate_record_payload(const VariantMetadata& md, const uint8_t* record,
                               decompress::CompressionType comp_type, const uint8_t*& out_ptr,
                               size_t& out_compressed, size_t& out_uncompressed) const {
        const size_t got = md.variant_size;
        size_t goff;
        uint32_t glen;
        VariantParser::locate_genotype(record, got, static_cast<LayoutType>(header_.layout),
                                       static_cast<CompressionType>(header_.compression),
                                       header_.n_samples, goff, glen);
        // Guard against a BGI size_in_bytes that understates the record (would
        // otherwise read past the buffer). goff <= got after the locator.
        if (glen > got - goff) {
            throw std::runtime_error("Variant record smaller than BGI size_in_bytes for variant " +
                                     md.varid);
        }
        locate_genotype_payload(record + goff, glen, comp_type, out_ptr, out_compressed,
                                out_uncompressed);
    }

    // Read one variant's record and inflate its genotype block into
    // serial_scratch_, returning the decoded bytes; they stay valid until the
    // next call. Backs the per-variant (serial) path. The scratch buffer (and,
    // for a reader that cannot hand out views, the record buffer) is kept
    // between calls, so a serial load allocates nothing per variant.
    const uint8_t* inflate_variant(const VariantMetadata& metadata, size_t& size_out) {
        if (!is_open_) {
            throw std::runtime_error("BGEN file is not open");
        }
        // A memory-mapped reader hands the record back in place; every other
        // reader fills a buffer we own.
        const size_t got = metadata.variant_size;
        const uint8_t* record = file_reader_->view_at(metadata.file_offset, metadata.variant_size);
        if (!record) {
            serial_record_.resize(metadata.variant_size);
            if (file_reader_->read_at(metadata.file_offset, serial_record_.data(),
                                      metadata.variant_size) != got) {
                // BGI-sourced metadata carries no varid, so identify the record
                // by where it starts as well.
                throw std::runtime_error("Failed to read complete variant record for variant " +
                                         metadata.varid + " at offset " +
                                         std::to_string(metadata.file_offset));
            }
            record = serial_record_.data();
        }

        const auto comp_type = static_cast<decompress::CompressionType>(header_.compression);
        const uint8_t* data_ptr;
        size_t compressed_size;
        size_t expected_size;
        locate_record_payload(metadata, record, comp_type, data_ptr, compressed_size,
                              expected_size);
        if (serial_scratch_size_ < expected_size) {
            serial_scratch_.reset(new uint8_t[expected_size]);
            serial_scratch_size_ = expected_size;
        }
        decompress::CompressionResult r;
        if (comp_type == decompress::CompressionType::Zlib) {
            r = decompress::decompress_zlib(data_ptr, compressed_size, serial_scratch_.get(),
                                            expected_size);
        } else if (comp_type == decompress::CompressionType::Zstd) {
            r = decompress::decompress_zstd(data_ptr, compressed_size, serial_scratch_.get(),
                                            expected_size);
        } else {
            r = decompress::CompressionResult(false, "Unsupported compression type");
        }
        const std::string where =
            "Failed to decompress variant at offset " + std::to_string(metadata.file_offset) + ": ";
        if (!r.success) {
            throw std::runtime_error(where + r.error_message);
        }
        // The v1.2 D field (and the v1.1 fixed size) is the exact decoded size,
        // so a mismatch means a malformed or truncated block.
        if (r.bytes_processed != expected_size) {
            throw std::runtime_error(where + "Decompressed size mismatch: expected " +
                                     std::to_string(expected_size) + ", got " +
                                     std::to_string(r.bytes_processed));
        }
        size_out = expected_size;
        return serial_scratch_.get();
    }

    // Read, inflate, and decode one variant into out (see the public
    // decode_variant), returning the summary the decode kernel gathered, which
    // is invalid for a kernel that gathers none. Filtered decodes go through
    // filtered_decode_into, the same step the parallel filtered block path
    // takes.
    template <typename T>
    ::lazybgen::bgen::ColumnStats decode_variant(const VariantMetadata& metadata,
                                                 const int* sample_indices, int n_indices,
                                                 T* out) {
        size_t size;
        const uint8_t* buf = inflate_variant(metadata, size);
        const auto layout = (header_.layout == 1) ? ::lazybgen::bgen::LayoutType::V11
                                                  : ::lazybgen::bgen::LayoutType::V12;
        ::lazybgen::bgen::ColumnStats fused;
        if (sample_indices) {
            filtered_decode_into(out, buf, size, layout, header_.n_samples, metadata.n_alleles,
                                 sample_indices, n_indices, &fused);
        } else {
            ::lazybgen::bgen::GenotypeParser::compute_dosages_direct(
                buf, size, layout, ::lazybgen::bgen::CompressionType::None, header_.n_samples,
                metadata.n_alleles, out, &fused);
        }
        return fused;
    }

    // Range and missing-call summary for one decoded column, gathered while the
    // values are still in cache. NaN compares false against everything, so it
    // never moves the bounds; it is picked up by the self-comparison instead.
    template <typename T>
    static DosageStats scan_dosages_scalar(const T* values, size_t n) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        bool nan_seen = false;
        for (size_t k = 0; k < n; ++k) {
            const double v = static_cast<double>(values[k]);
            nan_seen |= (v != v);
            if (v < lo) {
                lo = v;
            }
            if (v > hi) {
                hi = v;
            }
        }
        return DosageStats{lo, hi, nan_seen};
    }

    template <typename T>
    static DosageStats scan_dosages(const T* values, size_t n) {
        return scan_dosages_scalar(values, n);
    }

#if defined(LAZYBGEN_X86_AVX2)
    // The scalar loop above will not auto-vectorize, and cannot be made to:
    // vminpd returns its second operand when either is NaN, so a NaN would
    // poison the accumulator, and the compiler will not reorder around that.
    // std::fmin / std::fmax have the semantics we want but compile to calls and
    // measure three times slower still. Replacing NaN lanes with the identity
    // before the vector min/max makes the vector form exact, and it runs 2.6x
    // faster than the scalar loop on this scan, which is 5-12% of a decode.
    //
    // Only the double column is vectorized. It is the default output type and
    // the one the measurements above are for; a float column is half the bytes,
    // so it keeps the scalar loop rather than a second copy of this.
    // A non-template overload, which wins over the template above for an exact
    // double match. An explicit specialization is not allowed at class scope.
    // It takes the AVX2 path only on a CPU that has it.
    static DosageStats scan_dosages(const double* values, size_t n) {
        return ::lazybgen::bgen::cpu_has_avx2() ? scan_dosages_avx2(values, n)
                                                : scan_dosages_scalar(values, n);
    }

    LAZYBGEN_TARGET_AVX2 static DosageStats scan_dosages_avx2(const double* values, size_t n) {
        const __m256d pos_inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
        const __m256d neg_inf = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
        const __m256d all_ones = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
        __m256d lo_v = pos_inf;
        __m256d hi_v = neg_inf;
        __m256d nan_v = _mm256_setzero_pd();

        size_t k = 0;
        for (; k + 4 <= n; k += 4) {
            const __m256d v = _mm256_loadu_pd(values + k);
            // Lanes that are not NaN compare ordered against themselves.
            const __m256d ordered = _mm256_cmp_pd(v, v, _CMP_ORD_Q);
            nan_v = _mm256_or_pd(nan_v, _mm256_andnot_pd(ordered, all_ones));
            lo_v = _mm256_min_pd(lo_v, _mm256_blendv_pd(pos_inf, v, ordered));
            hi_v = _mm256_max_pd(hi_v, _mm256_blendv_pd(neg_inf, v, ordered));
        }

        double lo_lanes[4];
        double hi_lanes[4];
        _mm256_storeu_pd(lo_lanes, lo_v);
        _mm256_storeu_pd(hi_lanes, hi_v);
        double lo = lo_lanes[0];
        double hi = hi_lanes[0];
        for (int lane = 1; lane < 4; ++lane) {
            if (lo_lanes[lane] < lo) {
                lo = lo_lanes[lane];
            }
            if (hi_lanes[lane] > hi) {
                hi = hi_lanes[lane];
            }
        }
        bool nan_seen = _mm256_movemask_pd(nan_v) != 0;

        // Tail, and the whole column when it is shorter than one vector.
        for (; k < n; ++k) {
            const double v = values[k];
            nan_seen |= (v != v);
            if (v < lo) {
                lo = v;
            }
            if (v > hi) {
                hi = v;
            }
        }
        return DosageStats{lo, hi, nan_seen};
    }
#endif  // LAZYBGEN_X86_AVX2

    // A decoded column's summary: the decode kernel's own when it gathered one
    // in the same pass (fused.valid: v1.2 8/16-bit unphased, phased, and every
    // filtered decode), otherwise a scan of the column while it is in cache
    // (v1.1 and 32-bit unphased full-sample decodes).
    template <typename T>
    static DosageStats column_stats(const ::lazybgen::bgen::ColumnStats& fused, const T* column,
                                    size_t n) {
        return fused.valid ? DosageStats{fused.min_value, fused.max_value, fused.has_nan}
                           : scan_dosages(column, n);
    }

    // Fold per-variant summaries into one. DosageStats defaults to +inf/-inf,
    // so an entry no worker wrote leaves the combined bounds unchanged instead
    // of dragging them toward zero.
    static DosageStats combine_dosage_stats(const std::vector<DosageStats>& parts) {
        DosageStats out{std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(), false};
        for (const DosageStats& p : parts) {
            if (p.min_value < out.min_value) {
                out.min_value = p.min_value;
            }
            if (p.max_value > out.max_value) {
                out.max_value = p.max_value;
            }
            out.has_nan = out.has_nan || p.has_nan;
        }
        return out;
    }

    // How a producer ends a streamed decode early; see parallel_inflate_decode.
    struct DecodeStop {
        std::atomic<size_t> next{0};
        std::atomic<size_t> limit{std::numeric_limits<size_t>::max()};
    };

    // One variant's compressed payload, located on the main thread in Phase 1.
    struct CompressedJob {
        // Owned copy of the record, used only when the reader cannot hand out a
        // view; left empty when compressed_ptr points into a mapping instead.
        std::vector<uint8_t> raw;
        const uint8_t* compressed_ptr;      // compressed payload (D field stripped)
        size_t compressed_size;
        size_t uncompressed_size;  // decompressed size
        uint64_t offset;
        uint16_t n_alleles;
    };

    // The pages of a block's records when every one of them is a view into a
    // memory mapping, as runs of whole pages: each record widened to the pages
    // it touches, and a record whose pages start inside or right after the
    // last run's extending it. Records in file order (a full decode, a
    // region) make one run; records scattered through the file make one run
    // each, so only pages a record touched are ever released. A single range
    // from the lowest record to the highest would also cover the untouched
    // file between them, gigabytes for a few hundred scattered records, and
    // releasing that costs far more than the decode on some kernels (macOS).
    // Records out of file order (a variant filter in its own order, the rest
    // of an out-of-order index) can open runs that overlap earlier ones, so
    // whoever completes the span calls finalize() before the workers read it,
    // which sorts and merges the runs so that every page counts and is
    // released once. Empty when any record was copied.
    struct MappedSpan {
        struct Run {
            uintptr_t lo;
            uintptr_t hi;
        };
        std::vector<Run> runs;
        uintptr_t bytes = 0;  // sum of the runs' lengths
        bool in_order = true;  // every run starts past the previous one's end

        void add(const uint8_t* b, size_t size) {
            static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
            const uintptr_t lo = reinterpret_cast<uintptr_t>(b) & ~(page - 1);
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(b) + size + page - 1) & ~(page - 1);
            if (!runs.empty()) {
                Run& last = runs.back();
                if (lo >= last.lo && lo <= last.hi) {
                    if (hi > last.hi) {
                        bytes += hi - last.hi;
                        last.hi = hi;
                    }
                    return;
                }
                if (lo < last.lo) {
                    in_order = false;
                }
            }
            runs.push_back(Run{lo, hi});
            bytes += hi - lo;
        }

        // Sort and merge overlapping or touching runs, and recount bytes. A
        // no-op for records added in file order.
        void finalize() {
            if (in_order) {
                return;
            }
            std::sort(runs.begin(), runs.end(),
                      [](const Run& a, const Run& b) { return a.lo < b.lo; });
            size_t out = 0;
            for (size_t k = 1; k < runs.size(); ++k) {
                if (runs[k].lo <= runs[out].hi) {
                    runs[out].hi = std::max(runs[out].hi, runs[k].hi);
                } else {
                    runs[++out] = runs[k];
                }
            }
            runs.resize(out + 1);
            bytes = 0;
            for (const Run& r : runs) {
                bytes += r.hi - r.lo;
            }
            in_order = true;
        }

        // Whether releasing is worth a barrier across the workers: enough pages
        // in all, in runs long enough that each madvise call (a TLB shootdown
        // across the process's threads) releases more than a few pages. Records
        // scattered one or two pages apiece are not worth it, and leave few
        // page-table entries behind anyway.
        bool worth_releasing() const {
            return bytes >= kMinReleaseBytes && bytes >= runs.size() * kMinAverageRunBytes;
        }

        // Release the share-th of n equal shares of the pages, counted across
        // the runs in order.
        void release_share(size_t share, size_t n) const {
#ifdef MADV_DONTNEED
            static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
            const uintptr_t n_pages = bytes / page;
            uintptr_t first = n_pages * share / n;  // in pages, across all runs
            uintptr_t last = n_pages * (share + 1) / n;
            uintptr_t before = 0;  // pages in the runs already passed
            for (const Run& r : runs) {
                if (first >= last) {
                    break;
                }
                const uintptr_t len = (r.hi - r.lo) / page;
                if (first < before + len) {
                    const uintptr_t from = first - before;
                    const uintptr_t to = std::min(last - before, len);
                    madvise(reinterpret_cast<void*>(r.lo + from * page), (to - from) * page,
                            MADV_DONTNEED);  // errors ignored
                    first = before + to;
                }
                before += len;
            }
#else
            (void)share;
            (void)n;
#endif
        }

        static constexpr uintptr_t kMinReleaseBytes = static_cast<uintptr_t>(4) << 20;
        static constexpr uintptr_t kMinAverageRunBytes = static_cast<uintptr_t>(64) << 10;
    };

    // Phase 1 (main thread): locate each variant's compressed payload and its
    // decoded size. All file I/O happens here, so the GIL (for the Python-backed
    // fsspec reader) and the non-thread-safe RegularFileReader stream are only
    // touched on the calling thread; the parallel phase below never does I/O.
    // A memory-mapped reader can point at the record in place, so for a local
    // file this phase copies nothing and the pages are first touched by the
    // worker threads instead.
    std::vector<CompressedJob> read_compressed_block(const VariantMetadata* block,
                                                     size_t n_variants,
                                                     decompress::CompressionType comp_type,
                                                     MappedSpan* span = nullptr) {
        std::vector<CompressedJob> jobs(n_variants);

        // One-GET path: take each whole record (variant_size bytes at
        // file_offset) and parse the ID block in-buffer to locate the genotype
        // slice, so a scattered remote read costs 1 GET/variant.
        //
        // Records the reader can show us in place cost nothing; the rest are
        // fetched in a single read_many so a remote store has them all in flight
        // at once instead of paying one round trip after another.
        std::vector<const uint8_t*> records(n_variants, nullptr);
        std::vector<uint64_t> fetch_offsets;
        std::vector<size_t> fetch_sizes;
        std::vector<uint8_t*> fetch_buffers;
        std::vector<size_t> fetch_indices;
        for (size_t i = 0; i < n_variants; ++i) {
            const VariantMetadata& md = block[i];
            records[i] = file_reader_->view_at(md.file_offset, md.variant_size);
            if (!records[i]) {
                jobs[i].raw.resize(md.variant_size);
                fetch_offsets.push_back(md.file_offset);
                fetch_sizes.push_back(md.variant_size);
                fetch_buffers.push_back(jobs[i].raw.data());
                fetch_indices.push_back(i);
            }
        }
        if (span) {
            *span = MappedSpan{};
            if (fetch_indices.empty()) {
                for (size_t i = 0; i < n_variants; ++i) {
                    span->add(records[i], block[i].variant_size);
                }
                span->finalize();
            }
        }
        if (!fetch_indices.empty()) {
            std::vector<size_t> bytes_read(fetch_indices.size(), 0);
            file_reader_->read_many(fetch_offsets.data(), fetch_sizes.data(), fetch_buffers.data(),
                                    bytes_read.data(), fetch_indices.size());
            for (size_t k = 0; k < fetch_indices.size(); ++k) {
                const size_t i = fetch_indices[k];
                if (bytes_read[k] != fetch_sizes[k]) {
                    // BGI-sourced metadata carries no varid, so identify the
                    // record by where it starts as well.
                    throw std::runtime_error("Failed to read complete variant record for variant " +
                                             block[i].varid + " at offset " +
                                             std::to_string(block[i].file_offset));
                }
                records[i] = jobs[i].raw.data();
            }
        }

        for (size_t i = 0; i < n_variants; ++i) {
            locate_job(block[i], records[i], comp_type, jobs[i]);
        }
        return jobs;
    }

    // Point j at the compressed genotype payload of one whole record.
    void locate_job(const VariantMetadata& md, const uint8_t* record,
                    decompress::CompressionType comp_type, CompressedJob& j) const {
        const uint8_t* dp;
        size_t compressed_size;
        size_t uncompressed_size;
        locate_record_payload(md, record, comp_type, dp, compressed_size, uncompressed_size);
        j.compressed_ptr = dp;
        j.compressed_size = compressed_size;
        j.uncompressed_size = uncompressed_size;
        j.offset = md.file_offset;
        j.n_alleles = md.n_alleles;
    }

    // Inflate one job's payload into decomp (resized to fit) and return the
    // decompressed size. Pure CPU; safe on any thread.
    static size_t inflate_job(const CompressedJob& j, decompress::CompressionType comp_type,
                              std::vector<uint8_t>& decomp) {
        decomp.resize(j.uncompressed_size);
        decompress::CompressionResult r;
        if (comp_type == decompress::CompressionType::Zlib) {
            r = decompress::decompress_zlib(j.compressed_ptr, j.compressed_size, decomp.data(), j.uncompressed_size);
        } else if (comp_type == decompress::CompressionType::Zstd) {
            r = decompress::decompress_zstd(j.compressed_ptr, j.compressed_size, decomp.data(), j.uncompressed_size);
        } else {
            throw std::runtime_error("Unsupported compression type");
        }
        if (!r.success) {
            throw std::runtime_error("Decompression failed for variant at offset " +
                                     std::to_string(j.offset) + ": " + r.error_message);
        }
        // As in inflate_variant: the BGEN D field is the exact uncompressed
        // size, so a mismatch means a malformed or truncated block. Reject
        // rather than decode a short or partial buffer.
        if (r.bytes_processed != j.uncompressed_size) {
            throw std::runtime_error("Decompressed size mismatch for variant at offset " +
                                     std::to_string(j.offset) + ": got " +
                                     std::to_string(r.bytes_processed) + ", expected " +
                                     std::to_string(j.uncompressed_size));
        }
        return r.bytes_processed;
    }

    // Phase 2 (worker threads): pure-CPU inflate of each job into a thread-local
    // buffer, then call `decode(i, decompressed_ptr, decompressed_size, job)` to
    // write variant i's dosages. No file I/O, no Python, no shared mutable state,
    // so it is safe to run with the GIL held; worker threads never call into the
    // interpreter. The first decode/inflate error is captured and rethrown here.
    //
    // With a producer, jobs is sized up front but filled while the workers run:
    // the calling thread runs producer(), which fills jobs in order and
    // publishes how many are filled through *ready (release order); a worker
    // waits until its claimed run is published. The calling thread joins the
    // claim loop once producer() returns. An exception from producer() stops
    // the workers and is rethrown as is.
    //
    // With a span (read once every worker is done, so a producer may still be
    // filling it while the decode runs), the workers release the page-table
    // entries of the span's mapped bytes after the decode; see below.
    //
    // With a stop, the workers claim their runs from stop->next, so a producer
    // can end the decode early: it exchanges next to jobs.size(), which ends
    // further claims and returns the end of the runs claimed so far, stores in
    // stop->limit an end no greater than that or than what it has published,
    // then publishes jobs.size(). Every claimed run is then decoded up to
    // limit and no further, and jobs past limit are never read.
    template <typename DecodeFn>
    void parallel_inflate_decode(std::vector<CompressedJob>& jobs,
                                 decompress::CompressionType comp_type, size_t num_threads,
                                 DecodeFn decode, size_t column_bytes = 0,
                                 const std::function<void()>* producer = nullptr,
                                 const std::atomic<size_t>* ready = nullptr,
                                 const MappedSpan* span = nullptr,
                                 DecodeStop* stop = nullptr,
                                 const std::atomic<bool>* span_final = nullptr) {
        const size_t n_variants = jobs.size();
        if (n_variants == 0) {
            return;
        }
        size_t hw = num_threads ? num_threads : default_num_threads();
        if (hw == 0) {
            hw = 1;
        }
        if (hw > n_variants) {
            hw = n_variants;
        }

        // Workers claim runs of adjacent variants rather than one at a time.
        // The output is a fresh column-major matrix whose pages the kernel maps
        // on first touch. Claiming one variant at a time puts every worker on
        // adjacent columns at the same moment, so they all first-touch the same
        // region and serialize in the kernel: page-table locking, made worse by
        // the transparent huge pages NumPy asks for on large arrays. The decode
        // then runs no faster than a single-threaded write of its own output.
        // Giving each worker a run of columns spreads those first touches out.
        //
        // The run targets a few megabytes of output. That is tuned, not derived:
        // throughput is flat between roughly 2 and 8 MB and falls off past about
        // 16 MB as the tail of the work stops dividing evenly. Runs are capped
        // so every worker still gets several claims, which bounds how unevenly
        // the work can land. At biobank sample counts a single column already
        // exceeds the target, so the run collapses to one variant, i.e. to
        // claiming one at a time. column_bytes == 0 (a caller that does not know
        // its output geometry) claims one at a time too.
        size_t chunk = 1;
        if (column_bytes > 0) {
            const size_t run_target_bytes = static_cast<size_t>(4) << 20;
            const size_t per_run = (run_target_bytes + column_bytes - 1) / column_bytes;
            const size_t claims_per_worker = n_variants / (hw * 4);
            chunk = std::max<size_t>(1, std::min(per_run, claims_per_worker));
        }

        // Near the end a full run would leave the other workers idle for up to
        // one run's decode time while the last claims finish, so each claim
        // takes at most an even share of what is left (guided self-scheduling):
        // runs shrink toward the end until they are single variants, and
        // the workers finish within about one variant of each other.
        std::atomic<size_t> own_next{0};
        std::atomic<size_t>& next = stop ? stop->next : own_next;
        const auto claim = [&](size_t& run_start, size_t& run_end) {
            run_start = next.load(std::memory_order_relaxed);
            size_t run;
            do {
                if (run_start >= n_variants) {
                    return false;
                }
                const size_t share = (n_variants - run_start + hw - 1) / hw;
                run = std::max<size_t>(1, std::min(chunk, share));
            } while (!next.compare_exchange_weak(run_start, run_start + run,
                                                 std::memory_order_relaxed));
            run_end = run_start + run;
            return true;
        };
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string err_msg;

        // When the records are all views into a read-only mapping of some size,
        // drop the page-table entries the decode faulted in once every worker
        // is done, each worker zapping its own slice in parallel. The mapping
        // is private and never written, so a later access refaults the same
        // page-cache bytes and every pointer into it stays valid; what this
        // saves is the serial teardown of those entries when the file is
        // unmapped at close. Doing it once per worker after the decode, rather
        // than per claim, keeps the TLB shootdowns out of the decode itself.
        //
        // A worker that finishes early yields for up to 100 us (the workers
        // normally end within about one variant of each other, and a sleep and
        // wake costs more than such a wait) and then sleeps until the last one
        // arrives, rather than spinning on: when a producer ends the decode
        // early (an out-of-order index) and keeps scanning, the wait lasts the
        // rest of the scan, and a spinning worker would take CPU from the
        // producer on a busy or quota-limited host.
        std::atomic<size_t> done{0};
        std::atomic<size_t> slice_next{0};
        std::mutex barrier_mu;
        std::condition_variable barrier_cv;
        const auto wake_barrier = [&]() {
            std::lock_guard<std::mutex> lk(barrier_mu);
            barrier_cv.notify_all();
        };
        const auto barrier_open = [&]() {
            return done.load(std::memory_order_acquire) >= hw ||
                   failed.load(std::memory_order_relaxed);
        };
        // A worker need not wait at all once the span is final (the producer
        // has added its last record, or there is no producer) and too small to
        // release: then nothing will be released, and in the common case the
        // workers leave while the calling thread still builds the metadata.
        const auto nothing_to_release = [&]() {
            if (span_final && !span_final->load(std::memory_order_acquire)) {
                return false;
            }
            return !span->worth_releasing();
        };
        const auto may_leave = [&]() { return barrier_open() || nothing_to_release(); };

        auto release_slice = [&]() {
#ifdef MADV_DONTNEED
            const auto spin_end =
                std::chrono::steady_clock::now() + std::chrono::microseconds(100);
            while (!may_leave() && std::chrono::steady_clock::now() < spin_end) {
                for (int k = 0; k < 16 && !may_leave(); ++k) {
                    std::this_thread::yield();
                }
            }
            if (!may_leave()) {
                // The producer marks the span final without a notify, so a
                // sleeper also wakes periodically to look.
                std::unique_lock<std::mutex> lk(barrier_mu);
                while (!barrier_cv.wait_for(lk, std::chrono::microseconds(200), may_leave)) {
                }
            }
            if (failed.load(std::memory_order_relaxed) || !barrier_open() ||
                !span->worth_releasing()) {
                return;
            }
            span->release_share(slice_next.fetch_add(1, std::memory_order_relaxed), hw);
#endif
        };

        auto decode_claims = [&]() {
            std::vector<uint8_t> decomp;
            size_t run_start, run_end;
            while (claim(run_start, run_end)) {
              if (ready) {
                  // Yield while the run is about to be published, then sleep in
                  // short steps: when the index scan is slower than the decode
                  // (few samples, or a stalled read) a spinning worker would
                  // take CPU from the producer on a busy or quota-limited host,
                  // the cost the page-release barrier below also avoids.
                  const auto spin_end =
                      std::chrono::steady_clock::now() + std::chrono::microseconds(100);
                  while (ready->load(std::memory_order_acquire) < run_end) {
                      if (failed.load(std::memory_order_relaxed)) {
                          return;
                      }
                      if (std::chrono::steady_clock::now() < spin_end) {
                          std::this_thread::yield();
                      } else {
                          std::this_thread::sleep_for(std::chrono::microseconds(50));
                      }
                  }
                  if (stop) {
                      run_end = std::min(run_end, stop->limit.load(std::memory_order_relaxed));
                  }
              }
              for (size_t i = run_start; i < run_end; ++i) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const CompressedJob& j = jobs[i];
                try {
                    // Inflate first: it resizes decomp, which moves its data.
                    const size_t size = inflate_job(j, comp_type, decomp);
                    decode(i, decomp.data(), size, j);
                } catch (const std::exception& e) {
                    bool expected = false;
                    if (failed.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = e.what();
                    }
                    wake_barrier();
                    return;
                }
              }
            }
        };

        auto worker = [&]() {
            decode_claims();
            // acq_rel: a producer's writes to *span, made before the calling
            // thread got here, are visible to every worker past the barrier.
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == hw) {
                wake_barrier();
            }
            if (span) {
                release_slice();
            }
        };

        // Spawn workers. If thread creation itself throws (e.g. resource
        // exhaustion), signal the already-started workers to stop and join them
        // before rethrowing - otherwise a joinable std::thread destructs during
        // unwinding and calls std::terminate.
        std::vector<std::thread> pool;
        pool.reserve(hw - 1);
        try {
            for (size_t t = 1; t < hw; ++t) {
                pool.emplace_back(worker);
            }
        } catch (...) {
            failed.store(true);
            wake_barrier();
            for (auto& th : pool) {
                if (th.joinable()) {
                    th.join();
                }
            }
            throw;
        }
        std::exception_ptr producer_error;
        if (producer) {
            try {
                (*producer)();
            } catch (...) {
                producer_error = std::current_exception();
                failed.store(true);
                wake_barrier();
            }
        }
        if (!producer_error) {
            worker();  // main thread participates
        }
        for (auto& th : pool) {
            th.join();
        }

        if (producer_error) {
            std::rethrow_exception(producer_error);
        }
        if (failed.load()) {
            throw std::runtime_error(err_msg);
        }
    }

    // Remote counterpart of read_compressed_block + parallel_inflate_decode.
    // The records are grouped into requests (neighbours closer than 64 KiB
    // merge, up to the stream's request size) and a window of requests is kept
    // in flight across the whole block, each new one issued as soon as one
    // finishes, rather than in batches that each wait for their slowest
    // request. Each request's bytes are decoded where they landed, as soon as
    // they land, by workers that take whichever request is ready: every record
    // decodes into its own output column, so the order in which requests
    // finish cannot change the result. A request's bytes are freed once its
    // records are decoded.
    //
    // The calling thread runs the window and does no decoding; num_threads
    // workers decode. Two bounds hold the window: the bytes in flight, and the
    // bytes held (in flight, or fetched and not yet decoded). The bytes in
    // flight start at the stream's initial window. Measured throughput only
    // raises it, to what the link delivers in kTargetSeconds, and only a slow
    // request lowers it (halved when one takes longer than kSlowSeconds), so
    // on a slow link the requests in flight finish well inside the transport's
    // request timeout (30 s for obstore), while a link limited per connection
    // rather than in total is not cut back to a request or two. A request
    // larger than either bound is issued only when nothing else is in flight
    // or held.
    template <typename DecodeFn>
    void stream_inflate_decode(const VariantMetadata* block, size_t n_variants,
                               decompress::CompressionType comp_type, size_t num_threads,
                               DecodeFn decode, size_t column_bytes, RangeStream& stream) {
        const RangeStream::Limits limits = stream.limits();
        const size_t max_request = std::max<size_t>(1, limits.max_request_bytes);
        const size_t max_requests = std::max<size_t>(1, limits.max_requests);
        const size_t max_window = std::max<size_t>(max_request, limits.max_window);
        const size_t max_held = std::max<size_t>(max_window, limits.max_held);
        size_t window = std::min(max_window, std::max<size_t>(max_request, limits.initial_window));
        constexpr uint64_t kMaxMergeGap = 64u * 1024u;
        // Throughput: the bytes of the requests that finished in the last
        // kRateSpanSeconds (or the last request's duration, if longer),
        // divided by the time since the earliest of them started, so the
        // interval covers every counted byte's transfer.
        constexpr double kTargetSeconds = 6.0;
        constexpr double kSlowSeconds = 10.0;
        constexpr double kRateSpanSeconds = 2.0;
        using Clock = std::chrono::steady_clock;
        const Clock::time_point began = Clock::now();
        struct Done {
            double started;   // seconds since began
            double finished;
            size_t bytes;
            size_t seq;
        };
        std::deque<Done> recent;      // in completion order
        std::deque<Done> earliest_q;  // increasing starts: front is the earliest in recent
        size_t recent_bytes = 0;
        size_t done_seq = 0;
        const auto seconds_now = [&]() {
            return std::chrono::duration<double>(Clock::now() - began).count();
        };
        double last_cut = -kSlowSeconds;
        // Halve the window, at most once per kSlowSeconds: the requests of one
        // slow round all report slow, and one cut is the response to it.
        const auto cut_window = [&](double now, size_t in_flight_bytes) {
            if (now - last_cut >= kSlowSeconds) {
                window = std::max(max_request, std::min(window, in_flight_bytes) / 2);
                last_cut = now;
            }
        };

        // Records in file order, grouped into requests.
        std::vector<size_t> order(n_variants);
        for (size_t i = 0; i < n_variants; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [block](size_t a, size_t b) {
            return block[a].file_offset < block[b].file_offset;
        });
        struct Group {
            uint64_t offset;
            size_t size;
            size_t first;  // range of order[] this request serves
            size_t last;
        };
        std::vector<Group> groups;
        for (size_t k = 0; k < n_variants; ++k) {
            const VariantMetadata& md = block[order[k]];
            const uint64_t begin = md.file_offset;
            const uint64_t end = begin + md.variant_size;
            if (!groups.empty()) {
                Group& g = groups.back();
                const uint64_t group_end = g.offset + g.size;
                const uint64_t gap = begin > group_end ? begin - group_end : 0;
                const uint64_t merged = std::max(end, group_end) - g.offset;
                if (gap <= kMaxMergeGap && merged <= max_request) {
                    g.size = static_cast<size_t>(merged);
                    g.last = k + 1;
                    continue;
                }
            }
            groups.push_back(Group{begin, md.variant_size, k, k + 1});
        }
        const size_t n_groups = groups.size();

        size_t hw = num_threads ? num_threads : default_num_threads();
        if (hw == 0) {
            hw = 1;
        }
        hw = std::min(hw, n_variants);
        // Records per unit of decode work: a few megabytes of output, as in
        // parallel_inflate_decode, so neighbouring columns go to one worker,
        // but never more than an even share of one request per worker (below),
        // since every record costs a full inflate however narrow its output (a
        // sample filter, a small file).
        size_t per_run = 1;
        if (column_bytes > 0) {
            const size_t run_target_bytes = static_cast<size_t>(4) << 20;
            per_run = std::max<size_t>(1, (run_target_bytes + column_bytes - 1) / column_bytes);
        }

        // Requests are issued in group order, so the oldest one in flight is
        // the first issued group that has not landed.
        std::vector<double> issued_at(n_groups, 0.0);
        std::vector<char> landed(n_groups, 0);
        size_t oldest = 0;
        double last_landed = 0.0;   // when a request last landed (or the start)
        double last_seconds = 0.0;  // how long that request took
        std::vector<CompressedJob> jobs(n_variants);
        std::vector<void*> handles(n_groups, nullptr);
        std::unique_ptr<std::atomic<size_t>[]> runs_left(new std::atomic<size_t>[n_groups]);
        struct Run {
            size_t group;
            size_t first;
            size_t last;
        };
        std::mutex mu;
        std::condition_variable work_cv;  // workers: a run is ready, or the end
        std::condition_variable done_cv;  // calling thread: a request is decoded
        std::deque<Run> ready;
        // Groups whose records are all decoded. Reserved for every group, so a
        // worker's push never allocates (and so never throws).
        std::vector<size_t> decoded;
        decoded.reserve(n_groups);
        bool fetched_all = false;
        std::atomic<bool> failed{false};
        std::string err_msg;
        // Variants decoded so far, for the progress hook.
        std::atomic<size_t> n_decoded{0};
        size_t reported = 0;
        const auto report = [&](size_t done) {
            if (progress_hook_ && done != reported) {
                reported = done;
                if (progress_hook_(progress_context_, done) != 0) {
                    throw std::runtime_error("progress callback raised");
                }
            }
        };

        const auto fail = [&](const std::string& msg) {
            std::lock_guard<std::mutex> lk(mu);
            if (!failed.load(std::memory_order_relaxed)) {
                err_msg = msg;
                failed.store(true);
            }
            work_cv.notify_all();
            done_cv.notify_all();
        };

        // Decode runs until there are none left (or never will be).
        auto decode_runs = [&]() {
            std::vector<uint8_t> decomp;
            for (;;) {
                Run run;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    work_cv.wait(lk, [&] {
                        return !ready.empty() || fetched_all || failed.load();
                    });
                    if (failed.load() || ready.empty()) {
                        return;
                    }
                    run = ready.front();
                    ready.pop_front();
                }
                try {
                    for (size_t k = run.first; k < run.last; ++k) {
                        if (failed.load(std::memory_order_relaxed)) {
                            return;
                        }
                        const size_t i = order[k];
                        // Inflate first: it resizes decomp, which moves its data.
                        const size_t size = inflate_job(jobs[i], comp_type, decomp);
                        decode(i, decomp.data(), size, jobs[i]);
                    }
                } catch (const std::exception& e) {
                    fail(e.what());
                    return;
                }
                n_decoded.fetch_add(run.last - run.first, std::memory_order_relaxed);
                if (runs_left[run.group].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu);
                    decoded.push_back(run.group);
                    done_cv.notify_one();
                }
            }
        };

        std::vector<std::thread> pool;
        const size_t n_workers = hw;
        try {
            pool.reserve(n_workers);
            for (size_t t = 0; t < n_workers; ++t) {
                pool.emplace_back(decode_runs);
            }
        } catch (...) {
            fail("could not start decode threads");
            for (auto& th : pool) {
                th.join();
            }
            throw;
        }

        // Frees what every worker is done with. Calling thread only.
        size_t held = 0;
        const auto release_decoded = [&]() {
            std::vector<size_t> done;
            {
                std::lock_guard<std::mutex> lk(mu);
                done.assign(decoded.begin(), decoded.end());
                decoded.clear();  // keeps its capacity
            }
            for (size_t g : done) {
                stream.release(handles[g]);
                handles[g] = nullptr;
                held -= groups[g].size;
            }
        };

        std::exception_ptr producer_error;
        try {
            size_t next = 0;
            size_t in_flight = 0;
            size_t in_flight_bytes = 0;
            std::vector<RangeCompletion> completions;
            while (!failed.load()) {
                release_decoded();
                report(n_decoded.load(std::memory_order_relaxed));
                // A request in flight for over kSlowSeconds on a link that is
                // itself slow (nothing landed for kTargetSeconds, or the last
                // request took over kTargetSeconds / 2) means the window is
                // too large: issue nothing more until it lands, so what is in
                // flight drains inside the transport's timeout, and cut the
                // window. One straggler on a fast link (a stuck connection, a
                // retry) does not pause the rest. Checked before every
                // refill, not only when a request finishes.
                while (oldest < next && landed[oldest]) {
                    ++oldest;
                }
                const double now = seconds_now();
                const bool link_slow =
                    now - last_landed > kTargetSeconds || last_seconds > kTargetSeconds / 2;
                const bool stalled =
                    oldest < next && now - issued_at[oldest] > kSlowSeconds && link_slow;
                if (stalled) {
                    cut_window(now, in_flight_bytes);
                }
                // Issue what the bounds allow, in file order.
                bool held_back = false;
                while (!stalled && next < n_groups && in_flight < max_requests) {
                    const size_t size = groups[next].size;
                    if (in_flight_bytes > 0 && in_flight_bytes + size > window) {
                        break;
                    }
                    if (held > 0 && held + size > max_held) {
                        held_back = true;
                        break;
                    }
                    stream.submit(next, groups[next].offset, size);
                    issued_at[next] = now;
                    ++in_flight;
                    in_flight_bytes += size;
                    held += size;
                    ++next;
                }
                if (in_flight == 0) {
                    if (next == n_groups) {
                        break;  // everything fetched
                    }
                    // Held back with nothing in flight: wait for the decode.
                    stream.unlocked([&] {
                        std::unique_lock<std::mutex> lk(mu);
                        done_cv.wait(lk, [&] { return !decoded.empty() || failed.load(); });
                    });
                    continue;
                }
                // When requests are held back for memory, wake soon to use
                // what the decode frees; otherwise wake for a finished request.
                completions.clear();
                stream.wait(completions, held_back ? 0.005 : 1.0);
                // Owned before anything below can throw, so they are freed.
                for (const RangeCompletion& c : completions) {
                    handles[c.id] = c.handle;
                }
                for (const RangeCompletion& c : completions) {
                    const Group& g = groups[c.id];
                    --in_flight;
                    in_flight_bytes -= g.size;
                    landed[c.id] = 1;
                    const double now = seconds_now();
                    last_landed = now;
                    last_seconds = c.seconds;
                    const Done d{now - c.seconds, now, g.size, done_seq++};
                    recent.push_back(d);
                    recent_bytes += g.size;
                    while (!earliest_q.empty() && earliest_q.back().started >= d.started) {
                        earliest_q.pop_back();
                    }
                    earliest_q.push_back(d);
                    const double keep = std::max(kRateSpanSeconds, c.seconds);
                    while (recent.size() > 1 && now - recent.front().finished > keep) {
                        if (earliest_q.front().seq == recent.front().seq) {
                            earliest_q.pop_front();
                        }
                        recent_bytes -= recent.front().bytes;
                        recent.pop_front();
                    }
                    const double earliest = earliest_q.front().started;
                    const double rate = static_cast<double>(recent_bytes) / std::max(now - earliest, 1e-3);
                    if (c.seconds > kSlowSeconds) {
                        cut_window(now, in_flight_bytes + g.size);
                    } else {
                        const double target = std::min<double>(static_cast<double>(max_window),
                                                               rate * kTargetSeconds);
                        window = std::max(window, static_cast<size_t>(target));
                        if (c.seconds < kTargetSeconds) {
                            // Probe: one more request per window's worth of
                            // completions, for a path limited per connection,
                            // where more requests do not slow each one.
                            window = std::min(max_window, window + std::max<size_t>(
                                1, static_cast<size_t>(static_cast<double>(g.size) * g.size / window)));
                        }
                    }
                    for (size_t k = g.first; k < g.last; ++k) {
                        const size_t i = order[k];
                        const VariantMetadata& md = block[i];
                        const size_t start = static_cast<size_t>(md.file_offset - g.offset);
                        if (start > c.size || c.size - start < md.variant_size) {
                            // BGI-sourced metadata carries no varid, so
                            // identify the record by where it starts as well.
                            throw std::runtime_error(
                                "Failed to read complete variant record for variant " + md.varid +
                                " at offset " + std::to_string(md.file_offset));
                        }
                        locate_job(md, c.data + start, comp_type, jobs[i]);
                    }
                    const size_t n_records = g.last - g.first;
                    const size_t run = std::max<size_t>(
                        1, std::min(per_run, (n_records + hw - 1) / hw));
                    const size_t n_runs = (n_records + run - 1) / run;
                    runs_left[c.id].store(n_runs, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        for (size_t k = g.first; k < g.last; k += run) {
                            ready.push_back(Run{c.id, k, std::min(k + run, g.last)});
                        }
                    }
                    work_cv.notify_all();
                }
            }
        } catch (...) {
            producer_error = std::current_exception();
        }
        if (producer_error) {
            fail("");
        } else {
            {
                std::lock_guard<std::mutex> lk(mu);
                fetched_all = true;
            }
            work_cv.notify_all();
        }
        // With a progress hook, keep reporting while the decode drains what
        // was fetched (with one worker that can be most of the load).
        while (progress_hook_ && !producer_error && !failed.load() &&
               n_decoded.load(std::memory_order_relaxed) < n_variants) {
            stream.unlocked([&] {
                std::unique_lock<std::mutex> lk(mu);
                done_cv.wait_for(lk, std::chrono::milliseconds(100), [&] {
                    return failed.load() ||
                           n_decoded.load(std::memory_order_relaxed) >= n_variants;
                });
            });
            try {
                report(n_decoded.load(std::memory_order_relaxed));
            } catch (...) {
                producer_error = std::current_exception();
                fail("");
            }
        }
        // Wait for the decode without the interpreter lock, so other Python
        // threads (another reader, the fetch pool) run meanwhile.
        stream.unlocked([&] {
            for (auto& th : pool) {
                th.join();
            }
        });
        // Every worker is done with every request's bytes now.
        for (size_t g = 0; g < n_groups; ++g) {
            if (handles[g]) {
                stream.release(handles[g]);
            }
        }
        if (producer_error) {
            std::rethrow_exception(producer_error);
        }
        if (failed.load()) {
            throw std::runtime_error(err_msg);
        }
        report(n_variants);
    }

    // Batched parallel read + decode of an unfiltered (all-samples) block of
    // variants into a column-major (Fortran-order) output. Variant i is written
    // to out[i * out_stride .. i * out_stride + n_samples). This is the parallel
    // counterpart to the per-variant Cython loop: at UKBB scale (~500K samples)
    // both the inflate (~50%) and the scalar decode kernel (~41%) are per-variant
    // independent work, so spreading them across worker threads is the dominant
    // speedup.
    // Shared read + parallel-inflate prologue for the block decode paths. Reads
    // the compressed block (main-thread I/O), validates the file is open,
    // compressed, and non-empty, derives the layout, then drives
    // parallel_inflate_decode with the caller's per-variant decode step. The two
    // public block paths (all-samples and sample-filtered, each float/double)
    // differ ONLY in that decode step; everything else is identical here. The
    // decode callback is invoked as decode(i, buf, size, job, layout, n_samples).
    template <typename DecodeStep>
    void read_decode_block_impl(const VariantMetadata* block, size_t n_variants, size_t num_threads,
                                DecodeStep decode_step, size_t column_bytes = 0) {
        if (!is_open_) {
            throw std::runtime_error("BGEN file is not open");
        }
        if (n_variants == 0) {
            return;
        }
        const uint32_t n_samples = header_.n_samples;
        const auto comp_type = static_cast<decompress::CompressionType>(header_.compression);
        const auto layout = (header_.layout == 1) ? ::lazybgen::bgen::LayoutType::V11
                                                  : ::lazybgen::bgen::LayoutType::V12;
        if (comp_type == decompress::CompressionType::None) {
            throw std::runtime_error(
                "Uncompressed BGEN files are not supported. "
                "Please use compressed BGEN files (zlib or zstd).");
        }
        if (n_variants > 1 && file_reader_->has_range_stream()) {
            std::unique_ptr<RangeStream> stream = file_reader_->open_range_stream();
            stream_inflate_decode(
                block, n_variants, comp_type, num_threads,
                [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j) {
                    decode_step(i, buf, size, j, layout, n_samples);
                },
                column_bytes, *stream);
            return;
        }
        MappedSpan span;
        auto jobs = read_compressed_block(block, n_variants, comp_type, &span);
        parallel_inflate_decode(
            jobs, comp_type, num_threads,
            [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j) {
                decode_step(i, buf, size, j, layout, n_samples);
            },
            column_bytes, nullptr, nullptr, span.worth_releasing() ? &span : nullptr);
    }

    template <typename T>
    void read_decode_block_parallel(const VariantMetadata* block, size_t n_variants, T* out,
                                    size_t out_stride, size_t num_threads) {
        // One slot per variant, written only by the worker that decoded it, so
        // the summary costs no synchronization.
        std::vector<DosageStats> per_variant(n_variants);
        read_decode_block_impl(
            block, n_variants, num_threads,
            [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j,
                ::lazybgen::bgen::LayoutType layout, uint32_t n_samples) {
                // Data is already decompressed; pass the format-layer
                // CompressionType::None (distinct from decompress::).
                T* column = out + i * out_stride;
                ::lazybgen::bgen::ColumnStats fused;
                ::lazybgen::bgen::GenotypeParser::compute_dosages_direct(
                    buf, size, layout, ::lazybgen::bgen::CompressionType::None, n_samples,
                    j.n_alleles, column, &fused);
                per_variant[i] = column_stats(fused, column, n_samples);
            },
            out_stride * sizeof(T));
        last_block_stats_ = combine_dosage_stats(per_variant);
    }

    bool streams_ranges() const {
        return is_open_ && file_reader_ && file_reader_->has_range_stream();
    }

    void* take_pending_interrupt() {
        return file_reader_ ? file_reader_->take_pending_interrupt() : nullptr;
    }

    // Whether every record can be read in place (a memory-mapped local file).
    bool supports_streaming_decode() const {
        return is_open_ && file_reader_ && file_reader_->view_at(0, 1) != nullptr;
    }

    // Whole-index counterpart of read_decode_block_parallel for a reader that
    // supports views: the calling thread steps the index rows in file order and
    // locates each record in place while the workers already decode the rows
    // published so far, so the index scan overlaps the decode instead of
    // preceding it. n_variants is the index's row count and sizes out; a scan
    // that returns a different count throws. Returns the rows' metadata, as
    // build_metadata_from_index would build it from get_all_variants().
    template <typename T>
    std::vector<VariantMetadata> read_decode_all_streaming(index::BgiReader& bgi, size_t n_variants,
                                                           T* out, size_t out_stride,
                                                           size_t num_threads,
                                                           MetadataReadyFn on_metadata,
                                                           void* context) {
        if (!is_open_) {
            throw std::runtime_error("BGEN file is not open");
        }
        std::vector<VariantMetadata> metadata;
        if (n_variants == 0) {
            return metadata;
        }
        const uint32_t n_samples = header_.n_samples;
        const auto comp_type = static_cast<decompress::CompressionType>(header_.compression);
        const auto layout = (header_.layout == 1) ? ::lazybgen::bgen::LayoutType::V11
                                                  : ::lazybgen::bgen::LayoutType::V12;
        if (comp_type == decompress::CompressionType::None) {
            throw std::runtime_error(
                "Uncompressed BGEN files are not supported. "
                "Please use compressed BGEN files (zlib or zstd).");
        }
        metadata.reserve(n_variants);
        std::vector<CompressedJob> jobs(n_variants);
        std::vector<DosageStats> per_variant(n_variants);
        const auto decode = [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j) {
            T* column = out + i * out_stride;
            ::lazybgen::bgen::ColumnStats fused;
            ::lazybgen::bgen::GenotypeParser::compute_dosages_direct(
                buf, size, layout, ::lazybgen::bgen::CompressionType::None, n_samples, j.n_alleles,
                column, &fused);
            per_variant[i] = column_stats(fused, column, n_samples);
        };
        MappedSpan span;
        MappedSpan rest_span;
        // Where located records are added: span while the rows stream to the
        // first pass, rest_span once an out-of-order row has ended it.
        MappedSpan* add_to = &span;
        std::atomic<bool> span_final{false};
        const auto add_row = [&](const index::VariantInfo& info, size_t i) {
            metadata.push_back(metadata_from_info(info));
            const VariantMetadata& md = metadata.back();
            const uint8_t* record = file_reader_->view_at(md.file_offset, md.variant_size);
            if (!record) {
                throw std::runtime_error("Failed to read complete variant record for variant " +
                                         md.varid + " at offset " +
                                         std::to_string(md.file_offset));
            }
            add_to->add(record, md.variant_size);
            locate_job(md, record, comp_type, jobs[i]);
        };

        // The index's storage order (its primary key) is normally the file
        // order, and rows stream to the workers while that holds. The first row
        // whose offset is below the previous one ends the streamed decode at
        // the rows already both published and claimed, which are decoded in
        // place; the rest of the scan only locates its records. Once every row
        // is in hand, the decoded columns move to their place in file order and
        // the other rows are decoded straight into theirs, so each variant is
        // decoded once and the index is read once.
        std::atomic<size_t> ready{0};
        DecodeStop stop;
        bool in_file_order = true;
        size_t decoded_end = n_variants;  // rows [0, decoded_end) decode in the streamed pass
        const std::function<void()> producer = [&]() {
            size_t i = 0;
            uint64_t previous_offset = 0;
            bgi.for_each_variant_in_storage_order([&](index::VariantInfo& info) {
                if (i >= n_variants) {
                    throw std::runtime_error("BGI index returned more rows than it counted");
                }
                if (in_file_order) {
                    if (info.file_offset < previous_offset) {
                        in_file_order = false;
                        const size_t claimed = stop.next.exchange(n_variants, std::memory_order_relaxed);
                        decoded_end = std::min(claimed, i);
                        stop.limit.store(decoded_end, std::memory_order_relaxed);
                        ready.store(n_variants, std::memory_order_release);
                        // The records past decoded_end are decoded by the second
                        // pass, which releases their pages after it (dropping
                        // them now would only make it fault them in again), so
                        // the first pass releases nothing and its workers need
                        // not wait for the rest of the scan.
                        rest_span = span;
                        add_to = &rest_span;
                        span = MappedSpan{};
                        span_final.store(true, std::memory_order_release);
                    } else {
                        previous_offset = info.file_offset;
                    }
                }
                add_row(info, i);
                ++i;
                if (in_file_order) {
                    ready.store(i, std::memory_order_release);
                }
                return true;
            });
            if (i != n_variants) {
                throw std::runtime_error("BGI index returned fewer rows than it counted");
            }
            if (!in_file_order) {
                // rest_span is read by the second pass, after this returns.
                rest_span.finalize();
                return;
            }
            span.finalize();
            span_final.store(true, std::memory_order_release);
            // Every row is published and metadata is final: the workers read
            // only jobs, so the callback can read metadata while they decode.
            if (on_metadata) {
                on_metadata(context, metadata);
            }
        };
        parallel_inflate_decode(jobs, comp_type, num_threads, decode, out_stride * sizeof(T),
                                &producer, &ready, &span, &stop, &span_final);
        if (!in_file_order) {
            // Row s (storage order) goes to column rank[s]: rows ordered by file
            // offset, equal offsets kept in storage order.
            std::vector<size_t> order(n_variants);
            for (size_t s = 0; s < n_variants; ++s) {
                order[s] = s;
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return metadata[a].file_offset < metadata[b].file_offset;
            });
            std::vector<size_t> rank(n_variants);
            for (size_t p = 0; p < n_variants; ++p) {
                rank[order[p]] = p;
            }
            std::vector<VariantMetadata> in_order;
            in_order.reserve(n_variants);
            for (size_t p = 0; p < n_variants; ++p) {
                in_order.push_back(std::move(metadata[order[p]]));
            }
            metadata.swap(in_order);

            // The other rows, in file order, except that those whose column
            // still holds a decoded row waiting to move come last: they are
            // published only once the moves are done, while the workers
            // already decode the rest.
            std::vector<CompressedJob> rest;
            std::vector<size_t> rest_column;
            rest.reserve(n_variants - decoded_end);
            rest_column.reserve(n_variants - decoded_end);
            const auto take = [&](size_t first, size_t last) {
                for (size_t p = first; p < last; ++p) {
                    if (order[p] >= decoded_end) {
                        rest.push_back(std::move(jobs[order[p]]));
                        rest_column.push_back(p);
                    }
                }
            };
            take(decoded_end, n_variants);
            const size_t n_free = rest.size();
            take(0, decoded_end);
            const auto decode_rest = [&](size_t i, const uint8_t* buf, size_t size,
                                         const CompressedJob& j) {
                decode(rest_column[i], buf, size, j);
            };
            std::atomic<size_t> rest_ready{n_free};
            const std::function<void()> finish_moves = [&]() {
                move_decoded_columns(out, out_stride, n_samples, rank, decoded_end, per_variant);
                rest_ready.store(rest.size(), std::memory_order_release);
                if (on_metadata) {
                    on_metadata(context, metadata);
                }
            };
            if (rest.empty()) {
                finish_moves();
            } else {
                parallel_inflate_decode(rest, comp_type, num_threads, decode_rest,
                                        out_stride * sizeof(T), &finish_moves, &rest_ready,
                                        &rest_span);
            }
        }
        last_block_stats_ = combine_dosage_stats(per_variant);
        return metadata;
    }

    // Move the dosage columns of rows [0, n_moved), each decoded into the column
    // of its own index, to column rank[s], along with each row's summary. Those
    // rows came out of the index in file order, so rank is increasing on them
    // and rank[s] >= s: moving the last row first never overwrites a column
    // still to be moved, and no other row targets rank[s].
    template <typename T>
    static void move_decoded_columns(T* out, size_t out_stride, size_t n_samples,
                                     const std::vector<size_t>& rank, size_t n_moved,
                                     std::vector<DosageStats>& per_variant) {
        for (size_t s = n_moved; s-- > 0;) {
            const size_t to = rank[s];
            if (to == s) {
                continue;
            }
            if (to < s || (s + 1 < n_moved && to >= rank[s + 1])) {
                throw std::logic_error("decoded rows are not in file order");
            }
            std::memcpy(out + to * out_stride, out + s * out_stride, n_samples * sizeof(T));
            per_variant[to] = per_variant[s];
        }
    }

    using RowVisitor = std::function<bool(index::VariantInfo&)>;
    using RowSource = std::function<bool(const RowVisitor&)>;

    // Selection counterpart of read_decode_all_streaming: the calling thread
    // takes the rows from rows() one at a time, in the order given, builds each
    // row's metadata and locates its record in place while the workers already
    // decode the rows published so far. Row i is written to column i.
    // n_variants is the row count and sizes out; a source that yields a
    // different count throws. Returns the rows' metadata, as
    // build_metadata_from_index would build it from the same rows.
    template <typename T>
    std::vector<VariantMetadata> read_decode_rows_streaming(const RowSource& rows, size_t n_variants,
                                                            T* out, size_t out_stride,
                                                            size_t num_threads,
                                                            MetadataReadyFn on_metadata,
                                                            void* context) {
        if (!is_open_) {
            throw std::runtime_error("BGEN file is not open");
        }
        std::vector<VariantMetadata> metadata;
        if (n_variants == 0) {
            return metadata;
        }
        const uint32_t n_samples = header_.n_samples;
        const auto comp_type = static_cast<decompress::CompressionType>(header_.compression);
        const auto layout = (header_.layout == 1) ? ::lazybgen::bgen::LayoutType::V11
                                                  : ::lazybgen::bgen::LayoutType::V12;
        if (comp_type == decompress::CompressionType::None) {
            throw std::runtime_error(
                "Uncompressed BGEN files are not supported. "
                "Please use compressed BGEN files (zlib or zstd).");
        }
        metadata.reserve(n_variants);
        std::vector<CompressedJob> jobs(n_variants);
        std::vector<DosageStats> per_variant(n_variants);
        const auto decode = [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j) {
            T* column = out + i * out_stride;
            ::lazybgen::bgen::ColumnStats fused;
            ::lazybgen::bgen::GenotypeParser::compute_dosages_direct(
                buf, size, layout, ::lazybgen::bgen::CompressionType::None, n_samples, j.n_alleles,
                column, &fused);
            per_variant[i] = column_stats(fused, column, n_samples);
        };
        MappedSpan span;
        std::atomic<bool> span_final{false};
        std::atomic<size_t> ready{0};
        const std::function<void()> producer = [&]() {
            size_t i = 0;
            rows([&](index::VariantInfo& info) {
                if (i >= n_variants) {
                    throw std::runtime_error("BGI index returned more rows than it counted");
                }
                // The fields metadata_from_info sets, filled in place. Spelled
                // out rather than called so this path leaves that helper's
                // callers as they are.
                if (info.variant_size == 0) {
                    throw std::runtime_error("BGI entry has zero size_in_bytes at file offset " +
                                             std::to_string(info.file_offset));
                }
                metadata.emplace_back();
                VariantMetadata& md = metadata.back();
                md.file_offset = info.file_offset;
                md.variant_size = info.variant_size;
                md.varid = info.varid;
                md.rsid = info.rsid;
                md.chromosome = info.chromosome;
                md.position = info.position;
                md.n_alleles = info.n_alleles;
                md.alleles.reserve(2);
                md.alleles.push_back(info.allele1);
                md.alleles.push_back(info.allele2);
                md.genotype_offset = 0;
                md.genotype_length = 0;
                const uint8_t* record = file_reader_->view_at(md.file_offset, md.variant_size);
                if (!record) {
                    throw std::runtime_error("Failed to read complete variant record for variant " +
                                             md.varid + " at offset " +
                                             std::to_string(md.file_offset));
                }
                span.add(record, md.variant_size);
                locate_job(md, record, comp_type, jobs[i]);
                ready.store(++i, std::memory_order_release);
                return true;
            });
            if (i != n_variants) {
                throw std::runtime_error("BGI index returned fewer rows than it counted");
            }
            span.finalize();
            span_final.store(true, std::memory_order_release);
            // As in read_decode_all_streaming: metadata is final here.
            if (on_metadata) {
                on_metadata(context, metadata);
            }
        };
        parallel_inflate_decode(jobs, comp_type, num_threads, decode, out_stride * sizeof(T),
                                &producer, &ready, &span, nullptr, &span_final);
        last_block_stats_ = combine_dosage_stats(per_variant);
        return metadata;
    }

    // query_region's rows, decoded in query_region's order while the query is
    // still stepping them; n_variants is count_region over the same arguments.
    template <typename T>
    std::vector<VariantMetadata> read_decode_region_streaming(index::BgiReader& bgi,
                                                              const std::string& chromosome,
                                                              uint32_t start_pos, uint32_t end_pos,
                                                              size_t n_variants, T* out,
                                                              size_t out_stride,
                                                              size_t num_threads,
                                                              MetadataReadyFn on_metadata,
                                                              void* context) {
        const RowSource scan = [&](const RowVisitor& visit) {
            return bgi.for_each_in_region(chromosome, start_pos, end_pos, visit);
        };
        return read_decode_rows_streaming(scan, n_variants, out, out_stride, num_threads,
                                          on_metadata, context);
    }

    // Rows already queried (a variant filter's matches), decoded in their order.
    template <typename T>
    std::vector<VariantMetadata> read_decode_infos_streaming(const index::VariantInfo* infos,
                                                             size_t n_variants, T* out,
                                                             size_t out_stride,
                                                             size_t num_threads,
                                                             MetadataReadyFn on_metadata,
                                                             void* context) {
        const RowSource scan = [infos, n_variants](const RowVisitor& visit) {
            for (size_t i = 0; i < n_variants; ++i) {
                index::VariantInfo info = infos[i];
                if (!visit(info)) {
                    return false;
                }
            }
            return true;
        };
        return read_decode_rows_streaming(scan, n_variants, out, out_stride, num_threads,
                                          on_metadata, context);
    }

    // Batched parallel read + decode of a sample-FILTERED (cohort) block. Variant
    // i is written to out[i * out_stride .. i * out_stride + n_indices). This is
    // the cohort-extraction path: it still inflates each full variant block (the
    // probability stream is contiguous, so decompression is independent of cohort
    // size) but decodes only the requested samples via the filtered SIMD kernel.
    // Decompression is the floor here, so spreading it across workers is the win.
    template <typename T>
    void read_decode_block_filtered_parallel(const VariantMetadata* block, size_t n_variants,
                                             const int* sample_indices, int n_indices, T* out,
                                             size_t out_stride, size_t num_threads) {
        std::vector<DosageStats> per_variant(n_variants);
        read_decode_block_impl(
            block, n_variants, num_threads,
            [&](size_t i, const uint8_t* buf, size_t size, const CompressedJob& j,
                ::lazybgen::bgen::LayoutType layout, uint32_t n_samples) {
                T* column = out + i * out_stride;
                ::lazybgen::bgen::ColumnStats fused;
                filtered_decode_into(column, buf, size, layout, n_samples, j.n_alleles,
                                     sample_indices, n_indices, &fused);
                per_variant[i] = column_stats(fused, column, static_cast<size_t>(n_indices));
            },
            out_stride * sizeof(T));
        last_block_stats_ = combine_dosage_stats(per_variant);
    }

    const DosageStats& last_block_stats() const {
        return last_block_stats_;
    }

    size_t num_threads() const {
        return num_threads_;
    }

    // Select the decode route. The multi-variant block path
    // (read_decode_block_*) reads num_threads() directly and runs its own
    // parallel inflate; single-variant loads always take decode_variant. The
    // recorded type is purely the routing flag the Cython layer reads to send
    // multi-variant loads through the parallel block path ('parallel') or the
    // per-variant loop ('sequential').
    void set_decompressor_type(const std::string& type) {
        if (type != "sequential" && type != "parallel") {
            throw std::runtime_error("Unknown decompressor type: " + type);
        }
        decompressor_type_ = type;
    }

    // Get the active decompressor type
    const std::string& decompressor_type() const {
        return decompressor_type_;
    }

    // Set the worker-thread count used by the parallel block decode path.
    void set_num_threads(size_t n) {
        num_threads_ = n;
    }

    void set_progress_hook(BgenReaderImpl::ProgressHook hook, void* context) {
        progress_hook_ = hook;
        progress_context_ = context;
    }

    // Size the remote readahead block (bytes) to the access pattern. No-op for
    // local readers; the remote reader clamps to a sane range. Called by the
    // Cython layer per load once the variant offsets (hence pattern) are known.
    void set_read_block_size(size_t block_size) {
        if (file_reader_) {
            file_reader_->set_read_block_size(block_size);
        }
    }

    // Check if open
    bool is_open() const {
        return is_open_;
    }

    // Close file
    void close() {
        if (file_reader_) {
            if (header_.has_sample_ids && !embedded_ids_loaded_ && !embedded_ids_discarded_ &&
                sample_block_bytes_.empty()) {
                // A local reader whose embedded IDs nobody has read yet keeps
                // its mapping for them, so samples still work after close()
                // without open() copying the block for every reader; the
                // mapping goes once the IDs are parsed or the reader is freed.
                id_reader_ = std::move(file_reader_);
            } else {
                file_reader_->close();
                file_reader_.reset();
            }
        }
        serial_scratch_.reset();
        serial_scratch_size_ = 0;
        std::vector<uint8_t>().swap(serial_record_);
        is_open_ = false;
    }

   private:
    // Open the BGEN file
    void open_file(PyObject* storage_options, const std::string& remote_transport) {
        // Create appropriate reader based on filename
        if (is_remote_scheme(filename_)) {
            file_reader_ = std::unique_ptr<FsspecFileReader>(
                new FsspecFileReader(filename_, storage_options, remote_transport));
        } else {
            // Try memory-mapped file first for local files
            try {
                file_reader_ = std::unique_ptr<MMapFileReader>(new MMapFileReader(filename_));
                if (file_reader_->is_open()) {
                    return;
                }
            } catch (...) {
                // Fall back to regular file reader
            }

            // Use regular file reader
            file_reader_ = std::unique_ptr<RegularFileReader>(new RegularFileReader(filename_));
        }

        if (!file_reader_ || !file_reader_->is_open()) {
            throw std::runtime_error("Failed to open BGEN file: " + filename_);
        }
    }

    // Parse BGEN header
    void parse_header() {
        // Read header size first (need at least 20 bytes for initial fields)
        std::vector<uint8_t> initial_buffer(20);
        size_t bytes_read = file_reader_->read(initial_buffer.data(), 20);
        if (bytes_read < 20) {
            throw std::runtime_error("BGEN file too small to contain valid header");
        }

        // Get full header size
        size_t header_size = BgenHeaderParser::getHeaderSize(initial_buffer.data(), bytes_read);

        // Read full header
        std::vector<uint8_t> header_buffer(header_size);
        file_reader_->seek(0);
        bytes_read = file_reader_->read(header_buffer.data(), header_size);
        if (bytes_read < header_size) {
            throw std::runtime_error("Failed to read complete BGEN header");
        }

        // Parse header
        auto parsed_header = BgenHeaderParser::parse(header_buffer.data(), bytes_read);

        // Convert to our header structure
        header_.offset = parsed_header.offset;
        header_.n_variants = parsed_header.n_variants;
        header_.n_samples = parsed_header.n_samples;
        header_.flags = parsed_header.flags;
        header_.compression = static_cast<uint8_t>(parsed_header.compression);
        header_.layout = static_cast<uint8_t>(parsed_header.layout);
        header_.has_sample_ids = parsed_header.has_sample_ids;
    }

    // Check the embedded sample-ID block's shape without building the IDs.
    // Building one string per sample is the bulk of opening a biobank-scale
    // file, and a reader given a .sample file never uses them, so sample_ids()
    // parses the block the first time anyone asks. A local file is read from
    // its mapping then (copying the block at open cost every reader a few
    // milliseconds at 500k samples); a remote reader keeps the bytes now, so it
    // pays no second fetch and holds no connection open after close().
    void read_sample_ids() {
        if (header_.has_sample_ids) {
            // The block starts right after the header, at 4 + L_H.
            const uint64_t sample_block_pos = file_reader_->tell();

            // L_SI (the block's length, counting these 4 bytes) and N.
            uint8_t prefix[8];
            if (file_reader_->read(prefix, 8) < 8) {
                throw std::runtime_error("Failed to read sample block size");
            }
            const uint64_t block_size = read_u32_le(prefix);
            const uint64_t n_in_block = read_u32_le(prefix + 4);

            if (n_in_block != header_.n_samples) {
                throw std::runtime_error("Sample count mismatch: expected " +
                                         std::to_string(header_.n_samples) + ", got " +
                                         std::to_string(n_in_block));
            }
            // The block must hold L_SI, N and a 2-byte length per ID, can hold
            // no more than N IDs of the longest length a 2-byte field allows,
            // and must end where the variant data begins (offset + 4) or
            // before it. The upper bound keeps a corrupt L_SI from sizing an
            // allocation (or a remote download) by the file instead of by N.
            const uint64_t variants_pos = static_cast<uint64_t>(header_.offset) + 4;
            if (block_size < 8 + 2 * n_in_block || block_size > 8 + 65537 * n_in_block ||
                sample_block_pos + block_size > variants_pos ||
                variants_pos > file_reader_->size()) {
                throw std::runtime_error("Invalid sample block size: " +
                                         std::to_string(block_size));
            }
            sample_block_pos_ = sample_block_pos;
            sample_block_size_ = block_size;
            if (is_remote_scheme(filename_) && !embedded_ids_discarded_) {
                sample_block_bytes_.resize(block_size);
                std::memcpy(sample_block_bytes_.data(), prefix, 8);
                const size_t rest = static_cast<size_t>(block_size - 8);
                if (rest > 0 && file_reader_->read_exact(sample_block_bytes_.data() + 8, rest) < rest) {
                    throw std::runtime_error("Failed to read sample block");
                }
            }
        }
        // With no sample block there is nothing to read; sample_ids() builds the
        // placeholder IDs if anyone asks for them.
    }

    static uint32_t read_u32_le(const uint8_t* b) {
        return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    }

    // Parse the embedded sample-ID block: the bytes a remote reader kept at
    // open, or the block read from the local file (or the mapping close() kept
    // for it). Then drop whatever held them.
    void load_embedded_sample_ids() {
        const uint8_t* block = sample_block_bytes_.data();
        const size_t size = static_cast<size_t>(sample_block_size_);
        if (sample_block_bytes_.empty()) {
            FileReader* src = file_reader_ ? file_reader_.get() : id_reader_.get();
            if (!src) {
                throw std::runtime_error("Sample IDs are no longer available");
            }
            // Positional reads only, so a decode running on the same reader
            // is undisturbed.
            block = src->view_at(sample_block_pos_, size);
            if (!block) {
                // Publish the bytes only once the read is complete, so a short
                // read raises on every access instead of leaving a partial
                // buffer that the next access would parse as the block.
                std::vector<uint8_t> bytes(size);
                if (src->read_at(sample_block_pos_, bytes.data(), size) < size) {
                    throw std::runtime_error("Failed to read sample block");
                }
                sample_block_bytes_.swap(bytes);
                block = sample_block_bytes_.data();
            }
        }
        auto sample_block = SampleBlockParser::parse(block, size, header_.n_samples);
        sample_ids_ = std::move(sample_block.sample_ids);
        std::vector<uint8_t>().swap(sample_block_bytes_);
        embedded_ids_loaded_ = true;
        release_id_reader();
    }

   public:
    // The caller takes its sample IDs from elsewhere (a .sample file), so the
    // embedded block will not be read: drop a remote reader's copy of it now,
    // and let close() release a local mapping instead of keeping it for IDs
    // nobody will ask for. sample_ids() still works while the reader is open.
    void discard_embedded_sample_ids() {
        embedded_ids_discarded_ = true;
        std::vector<uint8_t>().swap(sample_block_bytes_);
        release_id_reader();
    }

   private:
    void release_id_reader() {
        if (id_reader_) {
            id_reader_->close();
            id_reader_.reset();
        }
    }

   private:
    std::string filename_;
    std::string bgi_filename_;
    std::unique_ptr<FileReader> file_reader_;
    BgenHeader header_;
    std::vector<std::string> sample_ids_;
    std::unique_ptr<FileReader> id_reader_;    // kept by close() for unread IDs
    uint64_t sample_block_pos_ = 0;
    uint64_t sample_block_size_ = 0;
    std::vector<uint8_t> sample_block_bytes_;  // remote: embedded ID block, until parsed
    bool embedded_ids_loaded_ = false;
    bool embedded_ids_discarded_ = false;
    DosageStats last_block_stats_{std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(), false};
    bool is_open_;
    size_t num_threads_ = 0;
    BgenReaderImpl::ProgressHook progress_hook_ = nullptr;  // see set_progress_hook
    void* progress_context_ = nullptr;
    std::string decompressor_type_;
    // decode_variant's inflate buffer, allocated on first use and grown to the
    // largest block seen; and the record buffer for readers without views.
    std::unique_ptr<uint8_t[]> serial_scratch_;
    size_t serial_scratch_size_ = 0;
    std::vector<uint8_t> serial_record_;
};

// BgenReaderImpl public methods (forwarding to pimpl)

BgenReaderImpl::BgenReaderImpl(const std::string& filename, const std::string& bgi_filename,
                               PyObject* storage_options, const std::string& remote_transport,
                               bool skip_embedded_sample_ids)
    : pimpl_(std::unique_ptr<Impl>(new Impl(filename, bgi_filename, storage_options,
                                            remote_transport, skip_embedded_sample_ids))) {}

BgenReaderImpl::~BgenReaderImpl() = default;

const BgenHeader& BgenReaderImpl::header() const {
    return pimpl_->header();
}

const std::vector<std::string>& BgenReaderImpl::sample_ids() {
    return pimpl_->sample_ids();
}

const DosageStats& BgenReaderImpl::last_block_stats() const {
    return pimpl_->last_block_stats();
}

std::vector<VariantMetadata> BgenReaderImpl::build_metadata_from_index(
    const index::VariantInfo* infos, size_t n) {
    return pimpl_->build_metadata_from_index(infos, n);
}

::lazybgen::bgen::ColumnStats BgenReaderImpl::decode_variant(const VariantMetadata& metadata,
                                                             const int* sample_indices,
                                                             int n_indices, float* out) {
    return pimpl_->decode_variant<float>(metadata, sample_indices, n_indices, out);
}

::lazybgen::bgen::ColumnStats BgenReaderImpl::decode_variant(const VariantMetadata& metadata,
                                                             const int* sample_indices,
                                                             int n_indices, double* out) {
    return pimpl_->decode_variant<double>(metadata, sample_indices, n_indices, out);
}

void BgenReaderImpl::read_decode_block_parallel(const VariantMetadata* block, size_t n_variants,
                                                float* out, size_t out_stride,
                                                size_t num_threads) {
    pimpl_->read_decode_block_parallel<float>(block, n_variants, out, out_stride, num_threads);
}

void BgenReaderImpl::read_decode_block_parallel(const VariantMetadata* block, size_t n_variants,
                                                double* out, size_t out_stride,
                                                size_t num_threads) {
    pimpl_->read_decode_block_parallel<double>(block, n_variants, out, out_stride, num_threads);
}

bool BgenReaderImpl::supports_streaming_decode() const {
    return pimpl_->supports_streaming_decode();
}

bool BgenReaderImpl::streams_ranges() const {
    return pimpl_->streams_ranges();
}

void* BgenReaderImpl::take_pending_interrupt() {
    return pimpl_->take_pending_interrupt();
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_all_streaming(
    index::BgiReader& bgi, size_t n_variants, float* out, size_t out_stride, size_t num_threads,
    MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_all_streaming<float>(bgi, n_variants, out, out_stride, num_threads,
                                                    on_metadata, context);
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_all_streaming(
    index::BgiReader& bgi, size_t n_variants, double* out, size_t out_stride, size_t num_threads,
    MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_all_streaming<double>(bgi, n_variants, out, out_stride, num_threads,
                                                     on_metadata, context);
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_region_streaming(
    index::BgiReader& bgi, const std::string& chromosome, uint32_t start_pos, uint32_t end_pos,
    size_t n_variants, float* out, size_t out_stride, size_t num_threads,
    MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_region_streaming<float>(bgi, chromosome, start_pos, end_pos,
                                                       n_variants, out, out_stride, num_threads,
                                                       on_metadata, context);
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_region_streaming(
    index::BgiReader& bgi, const std::string& chromosome, uint32_t start_pos, uint32_t end_pos,
    size_t n_variants, double* out, size_t out_stride, size_t num_threads,
    MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_region_streaming<double>(bgi, chromosome, start_pos, end_pos,
                                                        n_variants, out, out_stride, num_threads,
                                                        on_metadata, context);
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_rows_streaming(
    const index::VariantInfo* infos, size_t n_variants, float* out, size_t out_stride,
    size_t num_threads, MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_infos_streaming<float>(infos, n_variants, out, out_stride,
                                                      num_threads, on_metadata, context);
}

std::vector<VariantMetadata> BgenReaderImpl::read_decode_rows_streaming(
    const index::VariantInfo* infos, size_t n_variants, double* out, size_t out_stride,
    size_t num_threads, MetadataReadyFn on_metadata, void* context) {
    return pimpl_->read_decode_infos_streaming<double>(infos, n_variants, out, out_stride,
                                                       num_threads, on_metadata, context);
}

void BgenReaderImpl::read_decode_block_filtered_parallel(const VariantMetadata* block,
                                                         size_t n_variants,
                                                         const int* sample_indices, int n_indices,
                                                         float* out, size_t out_stride,
                                                         size_t num_threads) {
    pimpl_->read_decode_block_filtered_parallel<float>(block, n_variants, sample_indices, n_indices,
                                                       out, out_stride, num_threads);
}

void BgenReaderImpl::read_decode_block_filtered_parallel(const VariantMetadata* block,
                                                         size_t n_variants,
                                                         const int* sample_indices, int n_indices,
                                                         double* out, size_t out_stride,
                                                         size_t num_threads) {
    pimpl_->read_decode_block_filtered_parallel<double>(block, n_variants, sample_indices,
                                                        n_indices, out, out_stride, num_threads);
}

size_t BgenReaderImpl::num_threads() const {
    return pimpl_->num_threads();
}

void BgenReaderImpl::set_decompressor_type(const std::string& type) {
    pimpl_->set_decompressor_type(type);
}

void BgenReaderImpl::set_read_block_size(size_t block_size) {
    pimpl_->set_read_block_size(block_size);
}

std::string BgenReaderImpl::decompressor_type() const {
    return pimpl_->decompressor_type();
}

void BgenReaderImpl::set_num_threads(size_t n) {
    pimpl_->set_num_threads(n);
}

void BgenReaderImpl::set_progress_hook(ProgressHook hook, void* context) {
    pimpl_->set_progress_hook(hook, context);
}

bool BgenReaderImpl::is_open() const {
    return pimpl_->is_open();
}

void BgenReaderImpl::close() {
    pimpl_->close();
}

void BgenReaderImpl::discard_embedded_sample_ids() {
    pimpl_->discard_embedded_sample_ids();
}

}  // namespace bgen
}  // namespace io
}  // namespace lazybgen