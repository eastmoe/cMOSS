#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/format/safetensors.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cmoss {

class Qwen35Tokenizer {
public:
    Qwen35Tokenizer() = default;

    static constexpr const char* kMetadataKey = "qwen35_9b_tokenizer_json";
    static Result<Qwen35Tokenizer> load_from_json_string(std::string_view json_str);
    static Result<Qwen35Tokenizer> load_from_safetensors(
        const SafetensorsReader& reader,
        const std::string& meta_key = kMetadataKey);

    std::string apply_moss_template(std::string_view text) const;

    Result<std::vector<int32_t>> encode_raw(std::string_view text) const;
    Result<std::vector<int32_t>> encode_moss(std::string_view text) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    size_t vocab_size() const { return id_to_token_.size(); }
    size_t added_token_count() const { return added_tokens_.size(); }
    int32_t pad_token_id() const { return pad_token_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }

private:
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
        bool lstrip = false;
        bool rstrip = false;
        bool single_word = false;
        bool normalized = false;
    };

    struct MergeInfo {
        uint32_t rank = 0;
        uint32_t merged_id = 0;
    };

    Status encode_plain_segment(std::string_view segment, std::vector<int32_t>& output) const;
    void encode_pretoken(std::string_view pretoken, std::vector<int32_t>& output) const;

    bool use_nfc_ = true;
    bool ignore_merges_ = false;
    std::string regex_pattern_;

    std::array<std::string, 256> byte_symbols_;
    std::array<int32_t, 256> byte_to_token_id_{};
    std::array<int, 324> symbol_to_byte_{};

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<int32_t, std::string> id_to_token_;
    std::unordered_map<uint64_t, MergeInfo> merges_;

    std::vector<AddedToken> added_tokens_;
    std::unordered_map<int32_t, std::string> added_id_to_content_;

    int32_t pad_token_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
};

} // namespace cmoss
