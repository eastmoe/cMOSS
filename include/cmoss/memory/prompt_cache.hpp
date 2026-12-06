#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cmoss {

std::string sha256_hex(std::string_view data);

struct CachedEmbedding {
    int64_t seq_len = 0;
    int64_t hidden_size = 0;
    std::vector<float> data;

    size_t bytes() const { return data.size() * sizeof(float); }
};

class PromptEmbeddingCache {
public:
    explicit PromptEmbeddingCache(
        size_t max_entries = 64,
        size_t max_bytes = 512ULL * 1024 * 1024)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    static std::string make_key(std::string_view encoder_id, std::string_view templated_prompt) {
        std::string key;
        key.reserve(encoder_id.size() + 1 + 64);
        key.append(encoder_id);
        key.push_back(':');
        key.append(sha256_hex(templated_prompt));
        return key;
    }

    bool get(const std::string& key, CachedEmbedding& out);
    void put(const std::string& key, CachedEmbedding value);
    void clear();

    size_t size() const;
    size_t bytes_used() const;
    uint64_t hits() const;
    uint64_t misses() const;

private:
    struct Entry {
        std::string key;
        CachedEmbedding value;
    };

    void evict_if_needed();

    size_t max_entries_;
    size_t max_bytes_;
    size_t bytes_used_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    mutable std::mutex mutex_;
    std::list<Entry> lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
};

} // namespace cmoss
