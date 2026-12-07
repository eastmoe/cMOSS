#include "cmoss/models/qwen35_tokenizer.hpp"
#include "cmoss/server/resource_ids.hpp"

#include <windows.h>
#include <compressapi.h>

#include <icu.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <memory>
#include <queue>

namespace cmoss {

namespace {

Result<std::string> load_builtin_tokenizer_json() {
    const HMODULE module = GetModuleHandleW(nullptr);
    const HRSRC resource = FindResourceW(module, MAKEINTRESOURCEW(IDR_QWEN35_TOKENIZER), MAKEINTRESOURCEW(10));
    if (!resource) return Status::Error(ErrorCode::InternalError, "Missing built-in Qwen3.5 tokenizer resource");
    const DWORD compressed_size = SizeofResource(module, resource);
    const HGLOBAL loaded = LoadResource(module, resource);
    const void* compressed = loaded ? LockResource(loaded) : nullptr;
    if (!compressed || !compressed_size) {
        return Status::Error(ErrorCode::InternalError, "Could not read the built-in Qwen3.5 tokenizer resource");
    }

    DECOMPRESSOR_HANDLE decompressor = nullptr;
    if (!CreateDecompressor(COMPRESS_ALGORITHM_XPRESS_HUFF, nullptr, &decompressor)) {
        return Status::Error(ErrorCode::InternalError, "Could not initialize Qwen3.5 tokenizer decompression");
    }
    // Original byte size of the pinned upstream tokenizer.json.
    std::string json(12807982, '\0');
    SIZE_T decompressed_size = 0;
    const BOOL ok = Decompress(decompressor, compressed, compressed_size, json.data(), json.size(), &decompressed_size);
    CloseDecompressor(decompressor);
    if (!ok || decompressed_size != json.size()) {
        return Status::Error(ErrorCode::InternalError, "Could not decompress the built-in Qwen3.5 tokenizer");
    }
    return json;
}

constexpr const char* kDefaultQwen35Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{White_Space}\p{L}\p{M}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

std::string translate_regex_for_icu(std::string_view pattern) {
    std::string out;
    out.reserve(pattern.size() + 64);
    for (size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '\\' && i + 1 < pattern.size()) {
            const char next = pattern[i + 1];
            if (next == 's') {
                out += "\\p{White_Space}";
                ++i;
                continue;
            }
            if (next == 'S') {
                out += "\\P{White_Space}";
                ++i;
                continue;
            }
        }
        out.push_back(pattern[i]);
    }
    return out;
}

bool has_non_ascii(std::string_view s) {
    for (unsigned char c : s) {
        if (c >= 0x80) return true;
    }
    return false;
}

bool is_python_whitespace(UChar32 cp) {
    if (cp < 0) return false;
    if (u_isUWhiteSpace(cp)) return true;
    // Python str.strip() also treats ASCII 0x1C..0x1F (FS, GS, RS, US) as whitespace.
    return cp == 0x1C || cp == 0x1D || cp == 0x1E || cp == 0x1F;
}

std::string trim_python_whitespace(std::string_view text) {
    if (text.empty()) return {};
    const int32_t len = static_cast<int32_t>(text.size());
    int32_t start = 0;
    while (start < len) {
        int32_t prev = start;
        UChar32 cp = 0;
        U8_NEXT(text.data(), start, len, cp);
        if (!is_python_whitespace(cp)) {
            start = prev;
            break;
        }
    }
    int32_t end = len;
    while (end > start) {
        int32_t cur = end;
        UChar32 cp = 0;
        U8_PREV(text.data(), start, cur, cp);
        if (!is_python_whitespace(cp)) {
            break;
        }
        end = cur;
    }
    return std::string(text.substr(static_cast<size_t>(start), static_cast<size_t>(end - start)));
}

Result<std::string> normalize_nfc_utf8(std::string_view input) {
    if (input.empty() || !has_non_ascii(input)) {
        return std::string(input);
    }

    UErrorCode status = U_ZERO_ERROR;
    const UNormalizer2* nfc = unorm2_getNFCInstance(&status);
    if (U_FAILURE(status) || !nfc) {
        return Status::Error(ErrorCode::InternalError, "ICU unorm2_getNFCInstance failed");
    }

    int32_t u16_len = 0;
    u_strFromUTF8(nullptr, 0, &u16_len, input.data(), static_cast<int32_t>(input.size()), &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        return Status::Error(ErrorCode::ParseError, "Invalid UTF-8 input during NFC preflight");
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> src_u16(static_cast<size_t>(u16_len) + 1);
    u_strFromUTF8(src_u16.data(), u16_len + 1, &u16_len, input.data(), static_cast<int32_t>(input.size()), &status);
    if (U_FAILURE(status)) {
        return Status::Error(ErrorCode::ParseError, "Invalid UTF-8 input during UTF-16 conversion");
    }

    int32_t norm_len = unorm2_normalize(nfc, src_u16.data(), u16_len, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU unorm2_normalize preflight failed");
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> norm_u16(static_cast<size_t>(norm_len) + 1);
    norm_len = unorm2_normalize(nfc, src_u16.data(), u16_len, norm_u16.data(), norm_len + 1, &status);
    if (U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU unorm2_normalize failed");
    }

    int32_t utf8_len = 0;
    u_strToUTF8(nullptr, 0, &utf8_len, norm_u16.data(), norm_len, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU u_strToUTF8 preflight failed");
    }
    status = U_ZERO_ERROR;
    std::string out(static_cast<size_t>(utf8_len), '\0');
    u_strToUTF8(out.data(), utf8_len + 1, &utf8_len, norm_u16.data(), norm_len, &status);
    if (U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU u_strToUTF8 failed");
    }
    return out;
}

uint64_t pack_pair(uint32_t left, uint32_t right) {
    return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
}

} // namespace

Result<Qwen35Tokenizer> Qwen35Tokenizer::load_from_safetensors(
    const SafetensorsReader& reader,
    const std::string& meta_key) {
    const std::string* json_str = reader.get_metadata(meta_key);
    if (json_str) return load_from_json_string(*json_str);
    if (meta_key == kMetadataKey) {
        auto builtin = load_builtin_tokenizer_json();
        if (!builtin.ok()) return builtin.status();
        return load_from_json_string(builtin.value());
    }
    return Status::Error(
        ErrorCode::InvalidArgument,
        "Metadata key '" + meta_key + "' not found in " + reader.path());
}

Result<Qwen35Tokenizer> Qwen35Tokenizer::load_from_json_string(std::string_view json_str) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(json_str.begin(), json_str.end());
    } catch (const std::exception& e) {
        return Status::Error(ErrorCode::ParseError, std::string("Tokenizer JSON parse failed: ") + e.what());
    }

    if (!j.is_object() || !j.contains("model") || !j["model"].is_object()) {
        return Status::Error(ErrorCode::ParseError, "Tokenizer JSON missing 'model' object");
    }

    Qwen35Tokenizer tok;
    tok.symbol_to_byte_.fill(-1);
    int extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int symbol = printable ? byte : extra++;
        tok.symbol_to_byte_[static_cast<size_t>(symbol)] = byte;
        if (symbol < 128) {
            tok.byte_symbols_[static_cast<size_t>(byte)] = std::string(1, static_cast<char>(symbol));
        } else {
            tok.byte_symbols_[static_cast<size_t>(byte)] = {
                static_cast<char>(0xC0 | (symbol >> 6)),
                static_cast<char>(0x80 | (symbol & 0x3F))
            };
        }
    }

    // Normalizer
    tok.use_nfc_ = false;
    if (j.contains("normalizer") && j["normalizer"].is_object()) {
        const auto& norm = j["normalizer"];
        if (norm.contains("type") && norm["type"].is_string() && norm["type"].get<std::string>() == "NFC") {
            tok.use_nfc_ = true;
        }
    }

    // Pre-tokenizer regex
    tok.regex_pattern_ = kDefaultQwen35Pattern;
    if (j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object()) {
        const auto& pt = j["pre_tokenizer"];
        if (pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto& sub : pt["pretokenizers"]) {
                if (sub.is_object() && sub.value("type", "") == "Split" &&
                    sub.contains("pattern") && sub["pattern"].is_object() &&
                    sub["pattern"].contains("Regex") && sub["pattern"]["Regex"].is_string()) {
                    tok.regex_pattern_ = translate_regex_for_icu(sub["pattern"]["Regex"].get<std::string>());
                    break;
                }
            }
        } else if (pt.value("type", "") == "Split" &&
                   pt.contains("pattern") && pt["pattern"].is_object() &&
                   pt["pattern"].contains("Regex") && pt["pattern"]["Regex"].is_string()) {
            tok.regex_pattern_ = translate_regex_for_icu(pt["pattern"]["Regex"].get<std::string>());
        }
    }

    // Verify ICU regex compiles cleanly at load time.
    {
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<URegularExpression, decltype(&uregex_close)> test_re(
            uregex_openC(tok.regex_pattern_.c_str(), 0, nullptr, &status), uregex_close);
        if (U_FAILURE(status) || !test_re) {
            return Status::Error(ErrorCode::ParseError, "Failed to compile ICU pre-tokenizer regex");
        }
    }

    const auto& model = j["model"];
    if (model.contains("ignore_merges") && model["ignore_merges"].is_boolean()) {
        tok.ignore_merges_ = model["ignore_merges"].get<bool>();
    }

    if (!model.contains("vocab") || !model["vocab"].is_object()) {
        return Status::Error(ErrorCode::ParseError, "Tokenizer model missing 'vocab' object");
    }
    const auto& vocab_obj = model["vocab"];
    tok.vocab_.reserve(vocab_obj.size() + 64);
    tok.id_to_token_.reserve(vocab_obj.size() + 64);

    for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
        if (!it.value().is_number_integer()) {
            return Status::Error(ErrorCode::ParseError, "Non-integer token ID in vocab for: " + it.key());
        }
        const int32_t id = it.value().get<int32_t>();
        tok.vocab_.emplace(it.key(), id);
        tok.id_to_token_.emplace(id, it.key());
    }

    for (int byte = 0; byte < 256; ++byte) {
        const auto it = tok.vocab_.find(tok.byte_symbols_[static_cast<size_t>(byte)]);
        if (it == tok.vocab_.end()) {
            return Status::Error(ErrorCode::ParseError, "Missing byte-level token in vocab for byte " + std::to_string(byte));
        }
        tok.byte_to_token_id_[static_cast<size_t>(byte)] = it->second;
    }

    if (model.contains("merges") && model["merges"].is_array()) {
        const auto& merges_arr = model["merges"];
        tok.merges_.reserve(merges_arr.size());
        for (size_t rank = 0; rank < merges_arr.size(); ++rank) {
            std::string left_str;
            std::string right_str;
            const auto& entry = merges_arr[rank];
            if (entry.is_string()) {
                const std::string& line = entry.get_ref<const std::string&>();
                const size_t sp = line.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) {
                    return Status::Error(ErrorCode::ParseError, "Malformed BPE merge entry at rank " + std::to_string(rank));
                }
                left_str = line.substr(0, sp);
                right_str = line.substr(sp + 1);
            } else if (entry.is_array() && entry.size() == 2 && entry[0].is_string() && entry[1].is_string()) {
                left_str = entry[0].get<std::string>();
                right_str = entry[1].get<std::string>();
            } else {
                return Status::Error(ErrorCode::ParseError, "Unsupported BPE merge format at rank " + std::to_string(rank));
            }

            const auto lit = tok.vocab_.find(left_str);
            const auto rit = tok.vocab_.find(right_str);
            const auto mit = tok.vocab_.find(left_str + right_str);
            if (lit == tok.vocab_.end() || rit == tok.vocab_.end() || mit == tok.vocab_.end()) {
                continue;
            }
            const uint64_t key = pack_pair(static_cast<uint32_t>(lit->second), static_cast<uint32_t>(rit->second));
            tok.merges_.try_emplace(key, MergeInfo{static_cast<uint32_t>(rank), static_cast<uint32_t>(mit->second)});
        }
    }

    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& at : j["added_tokens"]) {
            if (!at.is_object() || !at.contains("content") || !at.contains("id")) continue;
            AddedToken item;
            item.content = at["content"].get<std::string>();
            item.id = at["id"].get<int32_t>();
            item.special = at.value("special", false);
            item.lstrip = at.value("lstrip", false);
            item.rstrip = at.value("rstrip", false);
            item.single_word = at.value("single_word", false);
            item.normalized = at.value("normalized", false);
            if (!item.content.empty()) {
                tok.added_id_to_content_.emplace(item.id, item.content);
                if (item.content == "<|endoftext|>") tok.pad_token_id_ = item.id;
                if (item.content == "<|im_start|>") tok.im_start_id_ = item.id;
                if (item.content == "<|im_end|>") tok.im_end_id_ = item.id;
                tok.added_tokens_.push_back(std::move(item));
            }
        }
        // Sort longest-first so overlapping tokens match deterministically.
        std::sort(tok.added_tokens_.begin(), tok.added_tokens_.end(),
                  [](const AddedToken& a, const AddedToken& b) {
                      return a.content.size() > b.content.size();
                  });
    }

    return tok;
}

std::string Qwen35Tokenizer::apply_moss_template(std::string_view text) const {
    constexpr std::string_view kImStart = "<|im_start|>";
    if (text.size() >= kImStart.size() && text.compare(0, kImStart.size(), kImStart) == 0) {
        return std::string(text);
    }
    const std::string trimmed = trim_python_whitespace(text);
    std::string out;
    out.reserve(trimmed.size() + 64);
    out += "<|im_start|>user\n";
    out += trimmed;
    out += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    return out;
}

void Qwen35Tokenizer::encode_pretoken(std::string_view pretoken, std::vector<int32_t>& output) const {
    if (pretoken.empty()) return;

    if (ignore_merges_) {
        std::string encoded;
        encoded.reserve(pretoken.size() * 2);
        for (unsigned char b : pretoken) {
            encoded += byte_symbols_[b];
        }
        if (const auto it = vocab_.find(encoded); it != vocab_.end()) {
            output.push_back(it->second);
            return;
        }
    }

    struct Symbol {
        uint32_t id;
        size_t prev;
        size_t next;
        bool alive;
    };
    constexpr size_t kNone = SIZE_MAX;

    const size_t n = pretoken.size();
    std::vector<Symbol> symbols;
    symbols.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char b = static_cast<unsigned char>(pretoken[i]);
        symbols.push_back(Symbol{
            static_cast<uint32_t>(byte_to_token_id_[b]),
            i > 0 ? i - 1 : kNone,
            i + 1 < n ? i + 1 : kNone,
            true
        });
    }

    if (n == 1) {
        output.push_back(static_cast<int32_t>(symbols[0].id));
        return;
    }

    struct Candidate {
        uint32_t rank;
        size_t left;
        size_t right;
        uint32_t left_id;
        uint32_t right_id;
        uint32_t merged_id;

        bool operator<(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };

    std::priority_queue<Candidate> pq;
    const auto offer = [&](size_t left_idx, size_t right_idx) {
        if (left_idx == kNone || right_idx == kNone) return;
        const uint32_t lid = symbols[left_idx].id;
        const uint32_t rid = symbols[right_idx].id;
        const auto it = merges_.find(pack_pair(lid, rid));
        if (it != merges_.end()) {
            pq.push(Candidate{
                it->second.rank,
                left_idx,
                right_idx,
                lid,
                rid,
                it->second.merged_id
            });
        }
    };

    for (size_t i = 1; i < n; ++i) {
        offer(i - 1, i);
    }

    while (!pq.empty()) {
        const Candidate c = pq.top();
        pq.pop();

        Symbol& left = symbols[c.left];
        Symbol& right = symbols[c.right];
        if (!left.alive || !right.alive) continue;
        if (left.next != c.right) continue;
        if (left.id != c.left_id || right.id != c.right_id) continue;

        left.id = c.merged_id;
        left.next = right.next;
        right.alive = false;
        if (left.next != kNone) {
            symbols[left.next].prev = c.left;
        }
        offer(left.prev, c.left);
        offer(c.left, left.next);
    }

    for (size_t i = 0; i != kNone; i = symbols[i].next) {
        output.push_back(static_cast<int32_t>(symbols[i].id));
    }
}

Status Qwen35Tokenizer::encode_plain_segment(std::string_view segment, std::vector<int32_t>& output) const {
    if (segment.empty()) return Status::Ok();

    std::string normalized_storage;
    std::string_view text = segment;
    if (use_nfc_ && has_non_ascii(segment)) {
        auto norm_res = normalize_nfc_utf8(segment);
        if (!norm_res.ok()) return norm_res.status();
        normalized_storage = std::move(norm_res).value();
        text = normalized_storage;
    }

    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<URegularExpression, decltype(&uregex_close)> regex(
        uregex_openC(regex_pattern_.c_str(), 0, nullptr, &status), uregex_close);
    if (U_FAILURE(status) || !regex) {
        return Status::Error(ErrorCode::InternalError, "ICU uregex_openC failed");
    }

    std::unique_ptr<UText, decltype(&utext_close)> ut(
        utext_openUTF8(nullptr, text.data(), static_cast<int64_t>(text.size()), &status), utext_close);
    if (U_FAILURE(status) || !ut) {
        return Status::Error(ErrorCode::ParseError, "ICU utext_openUTF8 failed");
    }

    uregex_setUText(regex.get(), ut.get(), &status);
    if (U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU uregex_setUText failed");
    }

    size_t offset = 0;
    while (uregex_findNext(regex.get(), &status)) {
        const size_t start = static_cast<size_t>(uregex_start64(regex.get(), 0, &status));
        const size_t end = static_cast<size_t>(uregex_end64(regex.get(), 0, &status));
        if (U_FAILURE(status) || start != offset || end <= start || end > text.size()) {
            return Status::Error(ErrorCode::ParseError, "Pre-tokenizer regex boundary mismatch");
        }
        encode_pretoken(text.substr(start, end - start), output);
        offset = end;
    }
    if (U_FAILURE(status)) {
        return Status::Error(ErrorCode::InternalError, "ICU uregex_findNext failed");
    }
    if (offset != text.size()) {
        return Status::Error(ErrorCode::ParseError, "Pre-tokenizer regex did not cover entire segment");
    }
    return Status::Ok();
}

Result<std::vector<int32_t>> Qwen35Tokenizer::encode_raw(std::string_view text) const {
    std::vector<int32_t> output;
    if (text.empty()) return output;

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string_view::npos;
        const AddedToken* best_tok = nullptr;

        for (const auto& at : added_tokens_) {
            if (at.normalized) continue;
            const size_t found = text.find(at.content, pos);
            if (found != std::string_view::npos) {
                if (found < best_pos ||
                    (found == best_pos && best_tok && at.content.size() > best_tok->content.size())) {
                    best_pos = found;
                    best_tok = &at;
                    if (best_pos == pos) {
                        // added_tokens_ is sorted longest-first, so first match at pos is optimal.
                        break;
                    }
                }
            }
        }

        if (!best_tok) {
            CMOSS_RETURN_IF_ERROR(encode_plain_segment(text.substr(pos), output));
            break;
        }

        if (best_pos > pos) {
            CMOSS_RETURN_IF_ERROR(encode_plain_segment(text.substr(pos, best_pos - pos), output));
        }
        output.push_back(best_tok->id);
        pos = best_pos + best_tok->content.size();
    }

    return output;
}

Result<std::vector<int32_t>> Qwen35Tokenizer::encode_moss(std::string_view text) const {
    return encode_raw(apply_moss_template(text));
}

std::string Qwen35Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (const auto ait = added_id_to_content_.find(id); ait != added_id_to_content_.end()) {
            out += ait->second;
            continue;
        }
        const auto vit = id_to_token_.find(id);
        if (vit == id_to_token_.end()) continue;
        const std::string& tok_str = vit->second;
        for (int32_t i = 0; i < static_cast<int32_t>(tok_str.size());) {
            UChar32 cp = 0;
            U8_NEXT(tok_str.data(), i, static_cast<int32_t>(tok_str.size()), cp);
            if (cp >= 0 && static_cast<size_t>(cp) < symbol_to_byte_.size() && symbol_to_byte_[static_cast<size_t>(cp)] >= 0) {
                out.push_back(static_cast<char>(symbol_to_byte_[static_cast<size_t>(cp)]));
            }
        }
    }
    return out;
}

} // namespace cmoss
