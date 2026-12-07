#include "cmoss/format/gguf.hpp"
#include "cmoss/core/types.hpp"

#include <cstring>
#include <limits>
#include <sstream>

namespace cmoss {

const char* ggml_type_name(GgmlType type) {
    switch (type) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S: return "IQ1_S";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ2_S: return "IQ2_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";
        case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";
        case GgmlType::F64: return "F64";
        case GgmlType::IQ1_M: return "IQ1_M";
        case GgmlType::BF16: return "BF16";
        case GgmlType::TQ1_0: return "TQ1_0";
        case GgmlType::TQ2_0: return "TQ2_0";
        case GgmlType::MXFP4: return "MXFP4";
    }
    return "UNKNOWN";
}

uint64_t ggml_block_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:
        case GgmlType::BF16:
            return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
        case GgmlType::MXFP4:
            return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:
        case GgmlType::TQ1_0:
        case GgmlType::TQ2_0:
            return 256;
    }
    return 0;
}

uint64_t ggml_type_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32: return 4;
        case GgmlType::F16: return 2;
        case GgmlType::Q4_0: return 2 + 16;
        case GgmlType::Q4_1: return 4 + 16;
        case GgmlType::Q5_0: return 2 + 4 + 16;
        case GgmlType::Q5_1: return 4 + 4 + 16;
        case GgmlType::Q8_0: return 2 + 32;
        case GgmlType::Q8_1: return 4 + 4 + 32;
        case GgmlType::Q2_K: return 16 + 64 + 4;
        case GgmlType::Q3_K: return 32 + 64 + 12 + 2;
        case GgmlType::Q4_K: return 4 + 12 + 128;
        case GgmlType::Q5_K: return 4 + 12 + 32 + 128;
        case GgmlType::Q6_K: return 128 + 64 + 16 + 2;
        case GgmlType::Q8_K: return 4 + 256 + 32;
        case GgmlType::IQ2_XXS: return 2 + 64;
        case GgmlType::IQ2_XS: return 2 + 64 + 8;
        case GgmlType::IQ3_XXS: return 2 + 96;
        case GgmlType::IQ1_S: return 2 + 32 + 16;
        case GgmlType::IQ4_NL: return 2 + 16;
        case GgmlType::IQ3_S: return 2 + 64 + 8 + 32 + 4;
        case GgmlType::IQ2_S: return 2 + 64 + 8 + 8;
        case GgmlType::IQ4_XS: return 2 + 2 + 128 + 4;
        case GgmlType::I8: return 1;
        case GgmlType::I16: return 2;
        case GgmlType::I32: return 4;
        case GgmlType::I64: return 8;
        case GgmlType::F64: return 8;
        case GgmlType::IQ1_M: return 32 + 16 + 8;
        case GgmlType::BF16: return 2;
        case GgmlType::TQ1_0: return 54;
        case GgmlType::TQ2_0: return 66;
        case GgmlType::MXFP4: return 1 + 16;
    }
    return 0;
}

Result<uint64_t> ggml_tensor_nbytes(GgmlType type, const std::vector<uint64_t>& dims) {
    const uint64_t bs = ggml_block_size(type);
    const uint64_t ts = ggml_type_size(type);
    if (bs == 0 || ts == 0) {
        return Status::Error(ErrorCode::ParseError, "Unsupported GGML tensor type: " + std::to_string(static_cast<uint32_t>(type)));
    }
    if (dims.empty()) {
        return 0ULL;
    }
    if (dims[0] % bs != 0) {
        std::ostringstream oss;
        oss << "Tensor ne0=" << dims[0] << " is not divisible by block_size=" << bs
            << " for type " << ggml_type_name(type);
        return Status::Error(ErrorCode::ParseError, oss.str());
    }
    uint64_t nbytes = ts;
    for (size_t i = 0; i < dims.size(); ++i) {
        const uint64_t blocks = i == 0 ? dims[i] / bs : dims[i];
        if (blocks == 0 || dims[i] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
            nbytes > std::numeric_limits<uint64_t>::max() / blocks) {
            return Status::Error(ErrorCode::ParseError, "Invalid GGUF tensor dimensions");
        }
        nbytes *= blocks;
    }
    return nbytes;
}

std::string GgufTensorInfo::shape_str() const {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << dims[i];
    }
    oss << ']';
    return oss.str();
}

namespace {

class Cursor {
public:
    Cursor(const uint8_t* data, uint64_t size) : data_(data), size_(size), pos_(0) {}

    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return size_ - pos_; }

    Status read_bytes(void* dst, size_t n) {
        if (n > remaining()) {
            return Status::Error(ErrorCode::ParseError, "Unexpected EOF while reading GGUF");
        }
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return Status::Ok();
    }

    template <typename T>
    Result<T> read_pod() {
        T val{};
        CMOSS_RETURN_IF_ERROR(read_bytes(&val, sizeof(T)));
        return val;
    }

    Result<std::string> read_string() {
        auto len_res = read_pod<uint64_t>();
        if (!len_res.ok()) return len_res.status();
        const uint64_t len = len_res.value();
        if (len > remaining() || len > (1ULL << 28)) {
            return Status::Error(ErrorCode::ParseError, "Invalid GGUF string length");
        }
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0) {
            CMOSS_RETURN_IF_ERROR(read_bytes(s.data(), static_cast<size_t>(len)));
        }
        return s;
    }

    Result<GgufValue> read_value(GgufValueType vtype, int depth = 0) {
        if (depth > 8) {
            return Status::Error(ErrorCode::ParseError, "GGUF nested array depth exceeded");
        }
        GgufValue out;
        switch (vtype) {
            case GgufValueType::UINT8: {
                auto r = read_pod<uint8_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::INT8: {
                auto r = read_pod<int8_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::UINT16: {
                auto r = read_pod<uint16_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::INT16: {
                auto r = read_pod<int16_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::UINT32: {
                auto r = read_pod<uint32_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::INT32: {
                auto r = read_pod<int32_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::FLOAT32: {
                auto r = read_pod<float>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::BOOL: {
                auto r = read_pod<uint8_t>(); if (!r.ok()) return r.status();
                out.data = (r.value() != 0); return out;
            }
            case GgufValueType::STRING: {
                auto r = read_string(); if (!r.ok()) return r.status();
                out.data = std::move(r).value(); return out;
            }
            case GgufValueType::UINT64: {
                auto r = read_pod<uint64_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::INT64: {
                auto r = read_pod<int64_t>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::FLOAT64: {
                auto r = read_pod<double>(); if (!r.ok()) return r.status();
                out.data = r.value(); return out;
            }
            case GgufValueType::ARRAY: {
                auto et = read_pod<uint32_t>(); if (!et.ok()) return et.status();
                auto cnt = read_pod<uint64_t>(); if (!cnt.ok()) return cnt.status();
                if (cnt.value() > remaining()) {
                    return Status::Error(ErrorCode::ParseError, "GGUF array length exceeds remaining file");
                }
                GgufArray arr;
                arr.elem_type = static_cast<GgufValueType>(et.value());
                arr.elements.reserve(static_cast<size_t>(cnt.value()));
                for (uint64_t i = 0; i < cnt.value(); ++i) {
                    auto elem = read_value(arr.elem_type, depth + 1);
                    if (!elem.ok()) return elem.status();
                    arr.elements.push_back(std::move(elem).value());
                }
                out.data = std::move(arr);
                return out;
            }
        }
        return Status::Error(ErrorCode::ParseError, "Unknown GGUF value type: " + std::to_string(static_cast<uint32_t>(vtype)));
    }

private:
    const uint8_t* data_;
    uint64_t size_;
    uint64_t pos_;
};

} // namespace

Result<GgufReader> GgufReader::open(const std::string& utf8_path) {
    auto mmap_res = MmapFile::open(utf8_path);
    if (!mmap_res.ok()) return mmap_res.status();

    GgufReader reader;
    reader.mmap_ = std::move(mmap_res).value();

    Cursor cur(reader.mmap_.data(), reader.mmap_.size());
    char magic[4]{};
    CMOSS_RETURN_IF_ERROR(cur.read_bytes(magic, 4));
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        return Status::Error(ErrorCode::ParseError, "Invalid GGUF magic header in " + utf8_path);
    }

    auto ver_res = cur.read_pod<uint32_t>();
    if (!ver_res.ok()) return ver_res.status();
    reader.version_ = ver_res.value();
    if (reader.version_ != 2 && reader.version_ != 3) {
        return Status::Error(ErrorCode::ParseError, "Unsupported GGUF version: " + std::to_string(reader.version_));
    }

    auto tc_res = cur.read_pod<uint64_t>();
    if (!tc_res.ok()) return tc_res.status();
    const uint64_t tensor_count = tc_res.value();

    auto kvc_res = cur.read_pod<uint64_t>();
    if (!kvc_res.ok()) return kvc_res.status();
    const uint64_t kv_count = kvc_res.value();

    if (kv_count > cur.remaining() || tensor_count > cur.remaining()) {
        return Status::Error(ErrorCode::ParseError, "GGUF header counts exceed file size");
    }

    reader.metadata_.reserve(static_cast<size_t>(kv_count));
    for (uint64_t i = 0; i < kv_count; ++i) {
        auto key_res = cur.read_string();
        if (!key_res.ok()) return key_res.status();
        auto vt_res = cur.read_pod<uint32_t>();
        if (!vt_res.ok()) return vt_res.status();
        auto val_res = cur.read_value(static_cast<GgufValueType>(vt_res.value()));
        if (!val_res.ok()) return val_res.status();
        reader.metadata_.emplace(std::move(key_res).value(), std::move(val_res).value());
    }

    if (const auto* align_val = reader.find_metadata("general.alignment")) {
        if (const auto* u32 = align_val->as_u32()) {
            reader.alignment_ = *u32;
        } else if (const auto* u64 = align_val->as_u64()) {
            reader.alignment_ = static_cast<uint32_t>(*u64);
        }
        if (reader.alignment_ == 0 || (reader.alignment_ & (reader.alignment_ - 1)) != 0) {
            return Status::Error(ErrorCode::ParseError, "Invalid general.alignment in GGUF");
        }
    }

    reader.tensors_.reserve(static_cast<size_t>(tensor_count));
    reader.name_to_index_.reserve(static_cast<size_t>(tensor_count));

    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo info;
        auto name_res = cur.read_string();
        if (!name_res.ok()) return name_res.status();
        info.name = std::move(name_res).value();

        auto ndim_res = cur.read_pod<uint32_t>();
        if (!ndim_res.ok()) return ndim_res.status();
        const uint32_t ndim = ndim_res.value();
        if (ndim > 16) {
            return Status::Error(ErrorCode::ParseError, "Invalid GGUF tensor ndim > 16 for " + info.name);
        }
        info.dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            auto dim_res = cur.read_pod<uint64_t>();
            if (!dim_res.ok()) return dim_res.status();
            info.dims[d] = dim_res.value();
        }

        auto type_res = cur.read_pod<uint32_t>();
        if (!type_res.ok()) return type_res.status();
        info.type = static_cast<GgmlType>(type_res.value());

        auto off_res = cur.read_pod<uint64_t>();
        if (!off_res.ok()) return off_res.status();
        info.offset = off_res.value();

        auto nb_res = ggml_tensor_nbytes(info.type, info.dims);
        if (!nb_res.ok()) return nb_res.status();
        info.byte_size = nb_res.value();

        reader.name_to_index_.emplace(info.name, reader.tensors_.size());
        reader.tensors_.push_back(std::move(info));
    }

    reader.data_offset_ = align_up_u64(cur.pos(), reader.alignment_);
    if (reader.data_offset_ > reader.mmap_.size()) {
        return Status::Error(ErrorCode::ParseError, "GGUF data_offset exceeds file size");
    }

    for (const auto& t : reader.tensors_) {
        if (t.offset > reader.mmap_.size() - reader.data_offset_ ||
            t.byte_size > (reader.mmap_.size() - reader.data_offset_ - t.offset)) {
            return Status::Error(ErrorCode::ParseError, "GGUF tensor data out of file bounds: " + t.name);
        }
    }

    return reader;
}

uint64_t GgufReader::total_tensor_bytes() const {
    uint64_t total = 0;
    for (const auto& t : tensors_) {
        total += t.byte_size;
    }
    return total;
}

const GgufValue* GgufReader::find_metadata(std::string_view key) const {
    const auto it = metadata_.find(std::string(key));
    if (it == metadata_.end()) return nullptr;
    return &it->second;
}

Result<std::string> GgufReader::get_string(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_string()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-string GGUF key: " + std::string(key));
    }
    return *v->as_string();
}

Result<uint32_t> GgufReader::get_u32(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_u32()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-u32 GGUF key: " + std::string(key));
    }
    return *v->as_u32();
}

Result<int32_t> GgufReader::get_i32(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_i32()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-i32 GGUF key: " + std::string(key));
    }
    return *v->as_i32();
}

Result<uint64_t> GgufReader::get_u64(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_u64()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-u64 GGUF key: " + std::string(key));
    }
    return *v->as_u64();
}

Result<float> GgufReader::get_f32(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_f32()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-f32 GGUF key: " + std::string(key));
    }
    return *v->as_f32();
}

Result<bool> GgufReader::get_bool(std::string_view key) const {
    const auto* v = find_metadata(key);
    if (!v || !v->as_bool()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing or non-bool GGUF key: " + std::string(key));
    }
    return *v->as_bool();
}

const GgufTensorInfo* GgufReader::find_tensor(std::string_view name) const {
    const auto it = name_to_index_.find(std::string(name));
    if (it == name_to_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* GgufReader::tensor_data(const GgufTensorInfo& info) const {
    return mmap_.data() + data_offset_ + info.offset;
}

std::unordered_map<GgmlType, size_t> GgufReader::type_counts() const {
    std::unordered_map<GgmlType, size_t> counts;
    for (const auto& t : tensors_) {
        counts[t.type]++;
    }
    return counts;
}

} // namespace cmoss
