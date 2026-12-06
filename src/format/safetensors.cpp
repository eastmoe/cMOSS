#include "cmoss/format/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <sstream>

namespace cmoss {

namespace {
constexpr uint64_t kMaxSafetensorsHeaderBytes = 256ULL * 1024 * 1024;
}

Result<SafetensorsReader> SafetensorsReader::open(const std::string& utf8_path) {
    auto mmap_res = MmapFile::open(utf8_path);
    if (!mmap_res.ok()) return mmap_res.status();

    SafetensorsReader reader;
    reader.mmap_ = std::move(mmap_res).value();
    reader.path_ = utf8_path;
    reader.file_size_ = reader.mmap_.size();

    if (reader.mmap_.size() < 8) {
        return Status::Error(ErrorCode::ParseError, "Safetensors file too small (< 8 bytes): " + utf8_path);
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, reader.mmap_.data(), sizeof(uint64_t));

    if (header_len == 0 || header_len > kMaxSafetensorsHeaderBytes) {
        std::ostringstream oss;
        oss << "Invalid safetensors header_len=" << header_len << " in " << utf8_path;
        return Status::Error(ErrorCode::ParseError, oss.str());
    }
    if (header_len > reader.mmap_.size() - 8ULL) {
        std::ostringstream oss;
        oss << "Truncated safetensors header: header_len=" << header_len
            << ", file_size=" << reader.mmap_.size();
        return Status::Error(ErrorCode::ParseError, oss.str());
    }

    reader.header_size_ = header_len;
    reader.data_base_offset_ = 8ULL + header_len;

    const char* header_ptr = reinterpret_cast<const char*>(reader.mmap_.data() + 8ULL);
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(header_ptr, header_ptr + header_len);
    } catch (const std::exception& e) {
        return Status::Error(ErrorCode::ParseError, std::string("Safetensors JSON parse failed: ") + e.what());
    }
    if (!j.is_object()) {
        return Status::Error(ErrorCode::ParseError, "Safetensors header JSON is not an object");
    }

    reader.tensors_.reserve(j.size());
    reader.name_to_index_.reserve(j.size());

    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") {
            if (!it.value().is_object()) {
                return Status::Error(ErrorCode::ParseError, "__metadata__ is not a JSON object");
            }
            for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                if (mit.value().is_string()) {
                    reader.metadata_.emplace(mit.key(), mit.value().get<std::string>());
                } else {
                    reader.metadata_.emplace(mit.key(), mit.value().dump());
                }
            }
            continue;
        }

        const auto& obj = it.value();
        if (!obj.is_object() || !obj.contains("dtype") || !obj.contains("shape") || !obj.contains("data_offsets")) {
            return Status::Error(ErrorCode::ParseError, "Malformed tensor entry: " + it.key());
        }
        if (!obj["dtype"].is_string() || !obj["shape"].is_array() || !obj["data_offsets"].is_array() || obj["data_offsets"].size() != 2) {
            return Status::Error(ErrorCode::ParseError, "Invalid tensor fields for: " + it.key());
        }

        TensorDesc desc;
        desc.name = it.key();
        desc.raw_dtype = obj["dtype"].get<std::string>();
        desc.dtype = dtype_from_safetensors(desc.raw_dtype);

        for (const auto& dim : obj["shape"]) {
            if (!dim.is_number_integer()) {
                return Status::Error(ErrorCode::ParseError, "Non-integer shape dim for: " + desc.name);
            }
            const int64_t d = dim.get<int64_t>();
            if (d < 0) {
                return Status::Error(ErrorCode::ParseError, "Negative shape dim for: " + desc.name);
            }
            desc.shape.push_back(d);
        }

        const auto& offsets = obj["data_offsets"];
        if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) {
            return Status::Error(ErrorCode::ParseError, "Invalid data_offsets for: " + desc.name);
        }
        const uint64_t begin = offsets[0].get<uint64_t>();
        const uint64_t end = offsets[1].get<uint64_t>();
        if (end < begin) {
            return Status::Error(ErrorCode::ParseError, "data_offsets end < begin for: " + desc.name);
        }
        if (end > reader.mmap_.size() - reader.data_base_offset_) {
            return Status::Error(ErrorCode::ParseError, "data_offsets out of file bounds for: " + desc.name);
        }

        desc.byte_offset = begin;
        desc.byte_size = end - begin;

        if (desc.dtype != DType::Unknown) {
            const uint64_t expected_bytes = dtype_nbytes(desc.dtype, desc.numel());
            if (desc.byte_size != expected_bytes) {
                std::ostringstream oss;
                oss << "Tensor byte_size mismatch for '" << desc.name << "': header="
                    << desc.byte_size << ", expected=" << expected_bytes;
                return Status::Error(ErrorCode::ParseError, oss.str());
            }
        }

        const size_t idx = reader.tensors_.size();
        reader.name_to_index_.emplace(desc.name, idx);
        reader.tensors_.push_back(std::move(desc));
    }

    return reader;
}

uint64_t SafetensorsReader::total_tensor_bytes() const {
    uint64_t total = 0;
    for (const auto& t : tensors_) {
        total += t.byte_size;
    }
    return total;
}

const TensorDesc* SafetensorsReader::find(std::string_view name) const {
    const auto it = name_to_index_.find(std::string(name));
    if (it == name_to_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* SafetensorsReader::tensor_data(const TensorDesc& desc) const {
    const auto* data = cached_bytes_ ? cached_bytes_.get() : mmap_.data();
    return data + data_base_offset_ + desc.byte_offset;
}

bool SafetensorsReader::cache_in_pageable_ram() {
    if (cached_bytes_) return true;
    auto bytes = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[static_cast<size_t>(file_size_)]);
    if (!bytes) return false;
    std::memcpy(bytes.get(), mmap_.data(), static_cast<size_t>(file_size_));
    mmap_ = MmapFile{};
    cached_bytes_ = std::move(bytes);
    return true;
}

Result<std::string_view> SafetensorsReader::tensor_as_string(std::string_view name) const {
    const TensorDesc* desc = find(name);
    if (!desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Tensor not found: " + std::string(name));
    }
    if (desc->dtype != DType::U8 && desc->dtype != DType::I8) {
        return Status::Error(ErrorCode::InvalidArgument, "Tensor is not U8/I8 byte buffer: " + desc->name);
    }
    const char* ptr = reinterpret_cast<const char*>(tensor_data(*desc));
    return std::string_view(ptr, static_cast<size_t>(desc->byte_size));
}

const std::string* SafetensorsReader::get_metadata(std::string_view key) const {
    const auto it = metadata_.find(std::string(key));
    if (it == metadata_.end()) return nullptr;
    return &it->second;
}

std::unordered_map<DType, size_t> SafetensorsReader::dtype_counts() const {
    std::unordered_map<DType, size_t> counts;
    for (const auto& t : tensors_) {
        counts[t.dtype]++;
    }
    return counts;
}

Result<std::unordered_map<std::string, ComfyQuantMeta>> SafetensorsReader::extract_comfy_quant_map() const {
    std::unordered_map<std::string, ComfyQuantMeta> result;
    constexpr std::string_view kSuffix = ".comfy_quant";
    for (const auto& t : tensors_) {
        if (t.name.size() > kSuffix.size() &&
            t.name.compare(t.name.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            if (t.dtype != DType::U8) {
                return Status::Error(ErrorCode::ParseError, "Expected U8 dtype for " + t.name);
            }
            const char* ptr = reinterpret_cast<const char*>(tensor_data(t));
            auto parsed = parse_comfy_quant_json(std::string_view(ptr, static_cast<size_t>(t.byte_size)));
            if (!parsed.ok()) return parsed.status();
            std::string layer_prefix = t.name.substr(0, t.name.size() - kSuffix.size());
            result.emplace(std::move(layer_prefix), std::move(parsed).value());
        }
    }
    return result;
}

Result<KohakuFp16FixMeta> SafetensorsReader::detect_kohaku_fp16_fix() const {
    const std::string* val = get_metadata("kohakumoss_fp16_fix");
    if (!val) return KohakuFp16FixMeta{};
    return parse_kohaku_fp16_fix_json(*val);
}

} // namespace cmoss
