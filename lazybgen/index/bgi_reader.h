#ifndef LAZYBGEN_BGEN_INDEX_BGI_READER_H
#define LAZYBGEN_BGEN_INDEX_BGI_READER_H

#include <cstdint>
#include <memory>
#include <functional>
#include <string>
#include <vector>

namespace lazybgen {
namespace io {
namespace bgen {
namespace index {

/**
 * VariantInfo - Information about a variant stored in the BGI index
 */
struct VariantInfo {
    uint64_t file_offset;    // Offset in BGEN file
    uint32_t variant_size;   // Size of variant data in BGEN file
    std::string chromosome;  // Chromosome name
    uint32_t position;       // 1-based position
    std::string rsid;        // RS ID
    std::string varid;       // Variant ID
    uint16_t n_alleles;      // Number of alleles
    std::string allele1;     // First allele (reference)
    std::string allele2;     // Second allele (alternate)

    // Constructor
    VariantInfo() : file_offset(0), variant_size(0), position(0), n_alleles(0) {}
};

/**
 * BgiReader - Reader for BGEN index files (.bgi)
 *
 * The BGI format is a SQLite database with specific tables:
 * - Variant: contains variant metadata and file offsets
 * - Metadata: contains index metadata
 *
 * This implementation provides thread-safe access to the index.
 */
class BgiReader {
   public:
    /**
     * Constructor
     *
     * @param bgi_path Path to BGI file
     * @throws std::runtime_error if file cannot be opened or is invalid
     */
    explicit BgiReader(const std::string& bgi_path);

    /**
     * Destructor
     */
    ~BgiReader();

    // Disable copy constructor and assignment
    BgiReader(const BgiReader&) = delete;
    BgiReader& operator=(const BgiReader&) = delete;

    // Enable move constructor and assignment
    BgiReader(BgiReader&&) noexcept;
    BgiReader& operator=(BgiReader&&) noexcept;

    /**
     * Query variants by genomic region
     *
     * @param chromosome Chromosome name
     * @param start_pos Start position (1-based, inclusive)
     * @param end_pos End position (1-based, inclusive)
     * @return Vector of variant information
     */
    std::vector<VariantInfo> query_region(const std::string& chromosome, uint32_t start_pos,
                                          uint32_t end_pos);

    /**
     * Number of rows query_region would return for the same arguments
     */
    size_t count_region(const std::string& chromosome, uint32_t start_pos, uint32_t end_pos);

    /**
     * Whether the region query and its count use an index on chromosome and
     * position (true for bgenix indexes) rather than a full table scan
     */
    bool region_query_uses_index();

    /**
     * Call fn on each row of query_region, in the same order, as it comes out of
     * the index. Stops early when fn returns false.
     *
     * @return true if every row was visited, false if fn stopped the scan
     */
    bool for_each_in_region(const std::string& chromosome, uint32_t start_pos, uint32_t end_pos,
                            const std::function<bool(VariantInfo&)>& fn);

    /**
     * Get all variant info, ordered by file offset
     *
     * @return Vector of all variant information
     */
    std::vector<VariantInfo> get_all_variants();

    /**
     * Call fn on each variant as its row comes out of the index (no vector of
     * all rows is built), in the table's storage order, which is not
     * necessarily file order. Stops early when fn returns false.
     *
     * @return true if every row was visited, false if fn stopped the scan
     */
    bool for_each_variant_in_storage_order(const std::function<bool(VariantInfo&)>& fn);

    /**
     * Get total number of variants in the index
     *
     * @return Number of variants
     */
    size_t get_variant_count();

    /**
     * Find variants matching chromosome, position, and allele combinations
     *
     * This method performs exact matching on chromosome, position, allele1, and allele2.
     * It uses batch queries for efficiency when searching for many variants.
     *
     * @param chromosome Chromosome to filter on
     * @param positions Positions to match
     * @param alleles1 First alleles (must match exactly)
     * @param alleles2 Second alleles (must match exactly)
     * @param batch_size Number of positions to query at once (default: 1000)
     * @return Vector of matched variants in order found
     * @throws std::invalid_argument if input vectors have different sizes
     */
    std::vector<VariantInfo> find_variants_by_filter(const std::string& chromosome,
                                                     const std::vector<uint32_t>& positions,
                                                     const std::vector<std::string>& alleles1,
                                                     const std::vector<std::string>& alleles2,
                                                     size_t batch_size = 1000);

   private:
    // Forward declaration of implementation
    class Impl;
    std::unique_ptr<Impl> pimpl_;
};

}  // namespace index
}  // namespace bgen
}  // namespace io
}  // namespace lazybgen

#endif  // LAZYBGEN_BGEN_INDEX_BGI_READER_H
