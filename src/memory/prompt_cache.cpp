#include "cmoss/memory/prompt_cache.hpp"

#include <array>
#include <cstring>

namespace cmoss {

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

} // namespace

std::string sha256_hex(std::string_view data) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    const size_t rem = data.size() % 64;
    const size_t pad_zeros = (rem < 56) ? (55 - rem) : (119 - rem);
    std::vector<uint8_t> buf;
    buf.reserve(data.size() + 1 + pad_zeros + 8);
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(data.data()),
               reinterpret_cast<const uint8_t*>(data.data()) + data.size());
    buf.push_back(0x80);
    buf.insert(buf.end(), pad_zeros, 0x00);
    for (int shift = 56; shift >= 0; shift -= 8) {
        buf.push_back(static_cast<uint8_t>((bit_len >> shift) & 0xFFu));
    }

    for (size_t off = 0; off < buf.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const size_t j = off + static_cast<size_t>(i) * 4;
            w[i] = (static_cast<uint32_t>(buf[j]) << 24) |
                   (static_cast<uint32_t>(buf[j + 1]) << 16) |
                   (static_cast<uint32_t>(buf[j + 2]) << 8) |
                   static_cast<uint32_t>(buf[j + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int nib = 0; nib < 8; ++nib) {
            out[static_cast<size_t>(i * 8 + nib)] = kHex[(h[i] >> ((7 - nib) * 4)) & 0xFu];
        }
    }
    return out;
}

bool PromptEmbeddingCache::get(const std::string& key, CachedEmbedding& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->value;
    ++hits_;
    return true;
}

void PromptEmbeddingCache::put(const std::string& key, CachedEmbedding value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (max_entries_ == 0 || max_bytes_ == 0 || value.bytes() > max_bytes_) {
        return;
    }
    if (const auto it = index_.find(key); it != index_.end()) {
        bytes_used_ -= it->second->value.bytes();
        lru_.erase(it->second);
        index_.erase(it);
    }

    bytes_used_ += value.bytes();
    lru_.push_front(Entry{key, std::move(value)});
    index_[lru_.front().key] = lru_.begin();
    evict_if_needed();
}

void PromptEmbeddingCache::evict_if_needed() {
    while ((lru_.size() > max_entries_ || bytes_used_ > max_bytes_) && !lru_.empty()) {
        const auto& back = lru_.back();
        bytes_used_ -= back.value.bytes();
        index_.erase(back.key);
        lru_.pop_back();
    }
}

void PromptEmbeddingCache::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    lru_.clear();
    index_.clear();
    bytes_used_ = 0;
}

size_t PromptEmbeddingCache::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lru_.size();
}

size_t PromptEmbeddingCache::bytes_used() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return bytes_used_;
}

uint64_t PromptEmbeddingCache::hits() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return hits_;
}

uint64_t PromptEmbeddingCache::misses() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return misses_;
}

} // namespace cmoss
