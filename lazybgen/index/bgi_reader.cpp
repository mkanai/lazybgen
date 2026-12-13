#include "bgi_reader.h"

#include <sqlite3.h>

#include <utility>
#include <algorithm>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

// C++17 feature detection for shared_mutex
#if __cplusplus >= 201703L
#include <shared_mutex>
#endif

namespace lazybgen {
namespace io {
namespace bgen {
namespace index {

namespace {
// RAII finalizer for ad-hoc (non-cached) prepared statements. Guarantees
// sqlite3_finalize on every exit path, including a throw from execute_query /
// stepping, so the statement is never leaked. The cached statements (stmt_*_)
// are owned by Impl and finalized in its destructor, so they are NOT wrapped.
class StmtFinalizer {
   public:
    explicit StmtFinalizer(sqlite3_stmt* stmt) : stmt_(stmt) {}
    ~StmtFinalizer() {
        if (stmt_) {
            sqlite3_finalize(stmt_);
        }
    }
    StmtFinalizer(const StmtFinalizer&) = delete;
    StmtFinalizer& operator=(const StmtFinalizer&) = delete;

   private:
    sqlite3_stmt* stmt_;
};

// Resets a cached statement on every exit path, including a throw from the
// caller's row visitor, so a statement left mid-step never keeps its read
// transaction (and the SHARED lock on the .bgi) open after the query.
class StmtResetter {
   public:
    explicit StmtResetter(sqlite3_stmt* stmt) : stmt_(stmt) {}
    ~StmtResetter() { sqlite3_reset(stmt_); }
    StmtResetter(const StmtResetter&) = delete;
    StmtResetter& operator=(const StmtResetter&) = delete;

   private:
    sqlite3_stmt* stmt_;
};
}  // namespace

// Implementation class
class BgiReader::Impl {
   private:
// C++17 feature detection for lock types
#if __cplusplus >= 201703L
    using mutex_type = std::shared_mutex;
    using read_lock = std::shared_lock<std::shared_mutex>;
    using write_lock = std::unique_lock<std::shared_mutex>;
#else
    using mutex_type = std::mutex;
    using read_lock = std::lock_guard<std::mutex>;
    using write_lock = std::lock_guard<std::mutex>;
#endif

   public:
    Impl(const std::string& bgi_path) : db_(nullptr), variant_count_(0) {
        // Open the BGI as a read-only SQLite database (default threading mode).
        int rc = sqlite3_open_v2(bgi_path.c_str(), &db_, SQLITE_OPEN_READONLY, nullptr);
        if (rc != SQLITE_OK) {
            throw std::runtime_error("Failed to open BGI file: " + bgi_path + " - " +
                                     sqlite3_errmsg(db_));
        }

        // Configure SQLite for optimal performance
        sqlite3_exec(db_, "PRAGMA cache_size = 10000", nullptr, nullptr, nullptr);
        sqlite3_exec(db_, "PRAGMA mmap_size = 268435456", nullptr, nullptr, nullptr);  // 256MB
        sqlite3_exec(db_, "PRAGMA temp_store = MEMORY", nullptr, nullptr, nullptr);

        // Verify database structure
        verify_database();

        // Prepare frequently used statements
        prepare_statements();
    }

    ~Impl() {
        // Finalize prepared statements
        if (stmt_by_region_)
            sqlite3_finalize(stmt_by_region_);
        if (stmt_count_region_)
            sqlite3_finalize(stmt_count_region_);

        // Close database
        if (db_)
            sqlite3_close(db_);
    }

    std::vector<VariantInfo> query_region(const std::string& chromosome, uint32_t start_pos,
                                          uint32_t end_pos) {
        write_lock lock(mutex_);  // a cached statement: one user at a time

        // Query database directly without cache
        sqlite3_reset(stmt_by_region_);
        sqlite3_bind_text(stmt_by_region_, 1, chromosome.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_int64(stmt_by_region_, 2, static_cast<sqlite3_int64>(start_pos));
        sqlite3_bind_int64(stmt_by_region_, 3, static_cast<sqlite3_int64>(end_pos));

        return execute_query(stmt_by_region_);
    }

    // Rows query_region would return, counted with the same WHERE clause.
    size_t count_region(const std::string& chromosome, uint32_t start_pos, uint32_t end_pos) {
        write_lock lock(mutex_);  // a cached statement: one user at a time

        // Cached like stmt_by_region_: preparing it per call costs more than the
        // count itself for a small region. Prepared on first use rather than
        // at open, so a reader that never streams a region does not pay it.
        if (!stmt_count_region_ &&
            sqlite3_prepare_v2(db_,
                               "SELECT COUNT(*) FROM Variant "
                               "WHERE chromosome = ? AND position >= ? AND position <= ?",
                               -1, &stmt_count_region_, nullptr) != SQLITE_OK) {
            stmt_count_region_ = nullptr;
            throw std::runtime_error("Failed to prepare region count query: " +
                                     std::string(sqlite3_errmsg(db_)));
        }
        sqlite3_stmt* stmt = stmt_count_region_;
        sqlite3_reset(stmt);
        StmtResetter resetter(stmt);
        sqlite3_bind_text(stmt, 1, chromosome.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(start_pos));
        sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(end_pos));
        if (sqlite3_step(stmt) != SQLITE_ROW) {
            throw std::runtime_error("Region count query failed: " + std::string(sqlite3_errmsg(db_)));
        }
        return static_cast<size_t>(sqlite3_column_int64(stmt, 0));
    }

    // Whether SQLite answers the region query (and its count) from an index
    // bounded on both chromosome and position rather than by scanning the
    // table or a whole chromosome. bgenix
    // indexes have one (their primary key); a table without one makes the count
    // a second full scan. Decided once from the query plan.
    bool region_query_uses_index() {
        std::call_once(region_plan_once_, [this]() {
            sqlite3_stmt* stmt = nullptr;
            if (sqlite3_prepare_v2(db_,
                                   "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM Variant "
                                   "WHERE chromosome = ? AND position >= ? AND position <= ?",
                                   -1, &stmt, nullptr) != SQLITE_OK) {
                region_uses_index_ = false;
                return;
            }
            StmtFinalizer finalizer(stmt);
            // A SEARCH on chromosome alone still visits the whole chromosome,
            // and one on position alone the whole range on every chromosome,
            // so both the chromosome equality and the position bounds must be in it.
            bool bounded = false;
            bool scanned = false;
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const unsigned char* detail = sqlite3_column_text(stmt, 3);
                if (!detail) continue;
                const std::string d(reinterpret_cast<const char*>(detail));
                if (d.rfind("SEARCH", 0) == 0 && d.find("chromosome=") != std::string::npos &&
                    d.find("position>") != std::string::npos) {
                    bounded = true;
                }
                if (d.rfind("SCAN", 0) == 0) scanned = true;
            }
            region_uses_index_ = bounded && !scanned;
        });
        return region_uses_index_;
    }

    // query_region's rows, in its order, handed to fn one at a time.
    bool for_each_in_region(const std::string& chromosome, uint32_t start_pos, uint32_t end_pos,
                            const std::function<bool(VariantInfo&)>& fn) {
        write_lock lock(mutex_);  // a cached statement: one user at a time

        sqlite3_reset(stmt_by_region_);
        sqlite3_bind_text(stmt_by_region_, 1, chromosome.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_int64(stmt_by_region_, 2, static_cast<sqlite3_int64>(start_pos));
        sqlite3_bind_int64(stmt_by_region_, 3, static_cast<sqlite3_int64>(end_pos));
        StmtResetter resetter(stmt_by_region_);

        int rc;
        while ((rc = sqlite3_step(stmt_by_region_)) == SQLITE_ROW) {
            VariantInfo info;
            read_row(stmt_by_region_, info);
            if (!fn(info)) {
                return false;
            }
        }
        if (rc != SQLITE_DONE) {
            throw std::runtime_error("Query execution failed: " + std::string(sqlite3_errmsg(db_)));
        }
        return true;
    }

    size_t get_variant_count() {
        return variant_count();
    }

    // Counted on demand and remembered. COUNT(*) is a full scan of the index, so
    // this is worth avoiding entirely for the many reads that never ask.
    size_t variant_count() {
        std::call_once(variant_count_once_, [this]() {
            sqlite3_stmt* stmt = nullptr;
            if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM Variant", -1, &stmt, nullptr) !=
                SQLITE_OK) {
                throw std::runtime_error("Failed to prepare count query");
            }
            StmtFinalizer finalizer(stmt);
            if (sqlite3_step(stmt) == SQLITE_ROW) {
                variant_count_ = static_cast<size_t>(sqlite3_column_int64(stmt, 0));
            }
        });
        return variant_count_;
    }

    std::vector<VariantInfo> get_all_variants() {
        read_lock lock(mutex_);

        // Read the rows in storage order and order them by file offset here: no
        // index covers file_start_position, so ORDER BY in the query would
        // make sqlite copy every row into a temporary sorter first.
        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db_, kAllVariantsQuery, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error("Failed to prepare all variants query");
        }
        StmtFinalizer finalizer(stmt);  // finalize on every path (incl. throw)

        std::vector<VariantInfo> results = execute_query(stmt);
        sort_by_file_offset(results);
        return results;
    }

    bool for_each_variant_in_storage_order(const std::function<bool(VariantInfo&)>& fn) {
        read_lock lock(mutex_);

        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db_, kAllVariantsQuery, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error("Failed to prepare all variants query");
        }
        StmtFinalizer finalizer(stmt);

        int rc;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            VariantInfo info;
            read_row(stmt, info);
            if (!fn(info)) {
                return false;
            }
        }
        if (rc != SQLITE_DONE) {
            throw std::runtime_error("Query execution failed: " + std::string(sqlite3_errmsg(db_)));
        }
        return true;
    }

    std::vector<VariantInfo> find_variants_by_filter(const std::string& chromosome,
                                                     const std::vector<uint32_t>& positions,
                                                     const std::vector<std::string>& alleles1,
                                                     const std::vector<std::string>& alleles2,
                                                     size_t batch_size) {
        read_lock lock(mutex_);

        if (positions.size() != alleles1.size() || positions.size() != alleles2.size()) {
            throw std::invalid_argument("Input vectors must have same size");
        }

        if (positions.empty()) {
            return std::vector<VariantInfo>();
        }

        // Build lookup table for allele matching with original indices
        struct AlleleMatch {
            std::string allele1;
            std::string allele2;
            size_t original_index;
        };
        std::unordered_map<uint32_t, std::vector<AlleleMatch>> allele_map;
        for (size_t i = 0; i < positions.size(); ++i) {
            allele_map[positions[i]].push_back({alleles1[i], alleles2[i], i});
        }

        // Result map to maintain original order
        std::unordered_map<size_t, VariantInfo> result_map;

        // Get unique positions for efficient querying
        std::set<uint32_t> unique_positions(positions.begin(), positions.end());
        std::vector<uint32_t> unique_pos_vec(unique_positions.begin(), unique_positions.end());

        // Process in batches
        for (size_t i = 0; i < unique_pos_vec.size(); i += batch_size) {
            size_t batch_end = std::min(i + batch_size, unique_pos_vec.size());
            size_t batch_size_actual = batch_end - i;

            // Build query with IN clause
            std::stringstream query;
            query << "SELECT file_start_position, size_in_bytes, chromosome, position, "
                  << "rsid, number_of_alleles, allele1, allele2 "
                  << "FROM Variant WHERE chromosome = ? AND position IN (";

            for (size_t j = 0; j < batch_size_actual; ++j) {
                if (j > 0)
                    query << ",";
                query << "?";
            }
            query << ") ORDER BY file_start_position";

            // Prepare statement
            sqlite3_stmt* stmt;
            if (sqlite3_prepare_v2(db_, query.str().c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
                throw std::runtime_error("Failed to prepare batch query: " +
                                         std::string(sqlite3_errmsg(db_)));
            }

            // Bind parameters
            sqlite3_bind_text(stmt, 1, chromosome.c_str(), -1, SQLITE_STATIC);
            for (size_t j = 0; j < batch_size_actual; ++j) {
                sqlite3_bind_int64(stmt, 2 + j, static_cast<sqlite3_int64>(unique_pos_vec[i + j]));
            }

            // Execute and collect results
            int rc;
            while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
                VariantInfo info;

                // Extract data from columns
                info.file_offset = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
                info.variant_size = static_cast<uint32_t>(sqlite3_column_int(stmt, 1));

                const char* chr = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
                if (chr)
                    info.chromosome = chr;

                info.position = static_cast<uint32_t>(sqlite3_column_int(stmt, 3));

                const char* rsid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
                if (rsid)
                    info.rsid = rsid;

                info.n_alleles = static_cast<uint16_t>(sqlite3_column_int(stmt, 5));

                const char* a1 = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 6));
                if (a1)
                    info.allele1 = a1;

                const char* a2 = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
                if (a2)
                    info.allele2 = a2;
                else
                    info.allele2 = "";  // Handle NULL as empty string

                // Check if this variant matches any of our allele combinations
                auto it = allele_map.find(info.position);
                if (it != allele_map.end()) {
                    for (const auto& match : it->second) {
                        if (info.allele1 == match.allele1 && info.allele2 == match.allele2) {
                            result_map[match.original_index] = info;
                        }
                    }
                }
            }

            if (rc != SQLITE_DONE) {
                sqlite3_finalize(stmt);
                throw std::runtime_error("Batch query execution failed: " +
                                         std::string(sqlite3_errmsg(db_)));
            }

            sqlite3_finalize(stmt);
        }

        // Build results in original order
        std::vector<VariantInfo> results;
        results.reserve(result_map.size());

        for (size_t i = 0; i < positions.size(); ++i) {
            auto it = result_map.find(i);
            if (it != result_map.end()) {
                results.push_back(it->second);
            }
        }

        return results;
    }

   private:
    void verify_database() {
        // Check if required tables exist
        const char* check_tables =
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='table' AND name IN ('Variant', 'Metadata')";

        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db_, check_tables, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error("Failed to prepare table check query");
        }

        int table_count = 0;
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            table_count = sqlite3_column_int(stmt, 0);
        }
        sqlite3_finalize(stmt);

        if (table_count < 1) {  // At least Variant table must exist
            throw std::runtime_error("Invalid BGI file: missing required tables");
        }

        // The variant count is deliberately NOT read here: COUNT(*) scans the
        // whole table, which on a per-chromosome index of a million variants
        // costs more than everything else about opening the file put together,
        // and a reader that only asks for regions never needs the number. See
        // variant_count().
    }

    void prepare_statements() {
        // Query by region
        const char* region_query =
            "SELECT file_start_position, size_in_bytes, chromosome, position, "
            "rsid, number_of_alleles, allele1, allele2 "
            "FROM Variant "
            "WHERE chromosome = ? AND position >= ? AND position <= ? "
            "ORDER BY position";

        if (sqlite3_prepare_v2(db_, region_query, -1, &stmt_by_region_, nullptr) != SQLITE_OK) {
            throw std::runtime_error("Failed to prepare region query");
        }
    }

    // Every row of the index, in the table's storage order (its primary key).
    static constexpr const char* kAllVariantsQuery =
        "SELECT file_start_position, size_in_bytes, chromosome, position, "
        "rsid, number_of_alleles, allele1, allele2 "
        "FROM Variant";

    // Order rows by file offset, keeping the storage order among equal offsets.
    // The storage order is normally the file order already, so this is usually
    // just the check.
    static void sort_by_file_offset(std::vector<VariantInfo>& rows) {
        const auto by_offset = [](const VariantInfo& a, const VariantInfo& b) {
            return a.file_offset < b.file_offset;
        };
        if (!std::is_sorted(rows.begin(), rows.end(), by_offset)) {
            std::stable_sort(rows.begin(), rows.end(), by_offset);
        }
    }

    // reserve_hint is the caller's expected row count. Growing a vector of
    // VariantInfo re-moves every string in it at each reallocation, so a whole
    // index scan is worth sizing up front; an over- or under-estimate is only a
    // sizing hint and stays correct either way.
    // Copy one result row (the column order every variant query selects) into info.
    static void read_row(sqlite3_stmt* stmt, VariantInfo& info) {
        // Extract data from columns
        info.file_offset = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        info.variant_size = static_cast<uint32_t>(sqlite3_column_int(stmt, 1));

        const char* chr = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        if (chr)
            info.chromosome = chr;

        info.position = static_cast<uint32_t>(sqlite3_column_int(stmt, 3));

        const char* rsid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        if (rsid)
            info.rsid = rsid;

        info.n_alleles = static_cast<uint16_t>(sqlite3_column_int(stmt, 5));

        const char* allele1 = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 6));
        if (allele1)
            info.allele1 = allele1;

        const char* allele2 = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (allele2)
            info.allele2 = allele2;
    }

    std::vector<VariantInfo> execute_query(sqlite3_stmt* stmt, size_t reserve_hint = 0) {
        std::vector<VariantInfo> results;
        if (reserve_hint > 0) {
            results.reserve(reserve_hint);
        }

        int rc;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            VariantInfo info;
            read_row(stmt, info);
            results.push_back(std::move(info));
        }

        if (rc != SQLITE_DONE) {
            throw std::runtime_error("Query execution failed: " + std::string(sqlite3_errmsg(db_)));
        }

        return results;
    }

   private:
    sqlite3* db_;
    size_t variant_count_;
    std::once_flag variant_count_once_;

    // Prepared statements
    sqlite3_stmt* stmt_by_region_ = nullptr;
    sqlite3_stmt* stmt_count_region_ = nullptr;
    bool region_uses_index_ = false;
    std::once_flag region_plan_once_;

    // Thread safety
    mutable mutex_type mutex_;
};

// BgiReader implementation

BgiReader::BgiReader(const std::string& bgi_path)
    : pimpl_(std::unique_ptr<Impl>(new Impl(bgi_path))) {}

BgiReader::~BgiReader() = default;

BgiReader::BgiReader(BgiReader&&) noexcept = default;

BgiReader& BgiReader::operator=(BgiReader&&) noexcept = default;

std::vector<VariantInfo> BgiReader::query_region(const std::string& chromosome, uint32_t start_pos,
                                                 uint32_t end_pos) {
    return pimpl_->query_region(chromosome, start_pos, end_pos);
}

std::vector<VariantInfo> BgiReader::get_all_variants() {
    return pimpl_->get_all_variants();
}

size_t BgiReader::count_region(const std::string& chromosome, uint32_t start_pos,
                               uint32_t end_pos) {
    return pimpl_->count_region(chromosome, start_pos, end_pos);
}

bool BgiReader::region_query_uses_index() {
    return pimpl_->region_query_uses_index();
}

bool BgiReader::for_each_in_region(const std::string& chromosome, uint32_t start_pos,
                                   uint32_t end_pos,
                                   const std::function<bool(VariantInfo&)>& fn) {
    return pimpl_->for_each_in_region(chromosome, start_pos, end_pos, fn);
}

bool BgiReader::for_each_variant_in_storage_order(const std::function<bool(VariantInfo&)>& fn) {
    return pimpl_->for_each_variant_in_storage_order(fn);
}

size_t BgiReader::get_variant_count() {
    return pimpl_->get_variant_count();
}

std::vector<VariantInfo> BgiReader::find_variants_by_filter(
    const std::string& chromosome, const std::vector<uint32_t>& positions,
    const std::vector<std::string>& alleles1, const std::vector<std::string>& alleles2,
    size_t batch_size) {
    return pimpl_->find_variants_by_filter(chromosome, positions, alleles1, alleles2, batch_size);
}

}  // namespace index
}  // namespace bgen
}  // namespace io
}  // namespace lazybgen