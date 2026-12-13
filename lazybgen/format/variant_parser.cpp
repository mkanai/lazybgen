#include "variant_parser.h"

#include <stdexcept>

namespace lazybgen {
namespace bgen {

void VariantParser::skipLengthPrefixedString(const uint8_t* buffer, size_t& pos, size_t max_size,
                                             bool use_32bit_length) {
    size_t length_size = use_32bit_length ? 4 : 2;

    // pos <= max_size on entry, so subtracting cannot wrap.
    if (length_size > max_size - pos) {
        throw std::runtime_error("Buffer too small for string length");
    }

    uint32_t length;
    if (use_32bit_length) {
        length = read_le<uint32_t>(buffer + pos);
    } else {
        length = read_le<uint16_t>(buffer + pos);
    }
    pos += length_size;

    if (length > max_size - pos) {
        throw std::runtime_error("Buffer too small for string data");
    }
    pos += length;
}

void VariantParser::locate_genotype(const uint8_t* buffer, size_t size, LayoutType layout,
                                    CompressionType compression, uint32_t expected_samples,
                                    size_t& genotype_offset, uint32_t& genotype_length) {
    size_t pos = 0;
    if (layout == LayoutType::V11) {
        // Number of samples (4 bytes)
        if (size < 4) {
            throw std::runtime_error("Buffer too small for v1.1 sample count");
        }
        uint32_t n_samples = read_le<uint32_t>(buffer);
        pos = 4;
        if (n_samples != expected_samples) {
            throw std::runtime_error("Sample count mismatch in variant");
        }
    } else if (layout != LayoutType::V12) {
        throw std::runtime_error("Unsupported BGEN layout version");
    }

    // Variant ID, rsID, chromosome
    skipLengthPrefixedString(buffer, pos, size, false);
    skipLengthPrefixedString(buffer, pos, size, false);
    skipLengthPrefixedString(buffer, pos, size, false);

    // Position (4 bytes)
    if (4 > size - pos) {
        throw std::runtime_error("Buffer too small for position");
    }
    pos += 4;

    // Alleles, each with a 32-bit length prefix: v1.1 is always biallelic;
    // v1.2 stores the count (2 bytes).
    uint32_t n_alleles = 2;
    if (layout == LayoutType::V12) {
        if (2 > size - pos) {
            throw std::runtime_error("Buffer too small for allele count");
        }
        n_alleles = read_le<uint16_t>(buffer + pos);
        pos += 2;
    }
    for (uint32_t i = 0; i < n_alleles; ++i) {
        skipLengthPrefixedString(buffer, pos, size, true);
    }

    if (layout == LayoutType::V11 && compression == CompressionType::None) {
        // Uncompressed v1.1: 6 bytes per sample, no length field.
        genotype_length = expected_samples * 6;
    } else {
        if (4 > size - pos) {
            throw std::runtime_error(layout == LayoutType::V11
                                         ? "Buffer too small for compressed genotype length"
                                         : "Buffer too small for genotype block length");
        }
        genotype_length = read_le<uint32_t>(buffer + pos);
        pos += 4;
    }
    genotype_offset = pos;
}

// Explicit template instantiation
template uint16_t VariantParser::read_le<uint16_t>(const uint8_t*);
template uint32_t VariantParser::read_le<uint32_t>(const uint8_t*);

}  // namespace bgen
}  // namespace lazybgen
