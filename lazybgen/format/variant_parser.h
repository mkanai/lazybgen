#ifndef LAZYBGEN_BGEN_FORMAT_VARIANT_PARSER_H
#define LAZYBGEN_BGEN_FORMAT_VARIANT_PARSER_H

#include <cstdint>
#include <string>
#include <vector>

#include "bgen_header.h"

namespace lazybgen {
namespace bgen {

// Structure to hold variant metadata
struct VariantMetadata {
    uint64_t file_offset;              // Offset in file where variant starts
    std::string varid;                 // Variant ID
    std::string rsid;                  // RS ID
    std::string chromosome;            // Chromosome
    uint32_t position;                 // Position
    uint16_t n_alleles;                // Number of alleles
    std::vector<std::string> alleles;  // Allele strings
    uint64_t genotype_offset;          // Offset to genotype data
    uint32_t genotype_length;          // Length of genotype data block
    uint32_t variant_size;             // Total record size (BGI size_in_bytes); 0 = unknown

    VariantMetadata()
        : file_offset(0),
          position(0),
          n_alleles(0),
          genotype_offset(0),
          genotype_length(0),
          variant_size(0) {}
};

// Locates the genotype block of one variant record.
class VariantParser {
   public:
    /**
     * Find the genotype block of a whole variant record without materializing
     * its identity fields: the ID strings and alleles are skipped by their
     * length prefixes, each prefix and field bound-checked against size, so a
     * corrupt record throws rather than reads past the buffer. The decode
     * paths take identity from the BGI and only need this offset.
     *
     * @param buffer Start of the variant record
     * @param size Bytes available at buffer (the record size)
     * @param layout BGEN layout version
     * @param compression Compression type (v1.1 uncompressed has no length field)
     * @param expected_samples The header's sample count (checked for v1.1)
     * @param genotype_offset Out: offset of the genotype block from buffer
     * @param genotype_length Out: the record's declared genotype block length
     *        (not checked against size here)
     */
    static void locate_genotype(const uint8_t* buffer, size_t size, LayoutType layout,
                                CompressionType compression, uint32_t expected_samples,
                                size_t& genotype_offset, uint32_t& genotype_length);

   private:
    // Helper to read little-endian integers
    template <typename T>
    static T read_le(const uint8_t* ptr) {
        T value = 0;
        for (size_t i = 0; i < sizeof(T); ++i) {
            value |= static_cast<T>(ptr[i]) << (8 * i);
        }
        return value;
    }

    // Step pos past a length-prefixed string (2- or 4-byte length)
    static void skipLengthPrefixedString(const uint8_t* buffer, size_t& pos, size_t max_size,
                                         bool use_32bit_length = false);
};

}  // namespace bgen
}  // namespace lazybgen

#endif  // LAZYBGEN_BGEN_FORMAT_VARIANT_PARSER_H