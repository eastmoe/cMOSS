#include "cmoss/models/moss_dit.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/core/profiler.hpp"
#include "cmoss/ops/dit_ops.hpp"
#include "cmoss/ops/qwen35_ops.hpp"
#include "cmoss/ops/vae_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>

namespace cmoss {

namespace {

constexpr int64_t kMaxLinearChunk = 8192;
constexpr int kLayersPerCancelCheckpoint = 4;
constexpr float kTeaCacheThreshold = 0.10f;
constexpr int kTeaCacheMaxConsecutiveHits = 2;

using TeaCacheL1Partials = std::array<float, 2 * cuda_ops::kTeaCacheL1Blocks>;

float tea_cache_relative_l1(const TeaCacheL1Partials& partials) {
    float diff = 0.0f;
    float mag = 0.0f;
    for (size_t i = 0; i < partials.size(); i += 2) {
        diff += partials[i];
        mag += partials[i + 1];
    }
    return mag > 1e-12f ? diff / mag : std::numeric_limits<float>::infinity();
}

Status check_dit_cancel(const std::atomic<bool>* cancel_flag) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        return Status::Error(ErrorCode::Cancelled, "DiT inference cancelled");
    }
    return Status::Ok();
}

Status wait_for_dit_checkpoint(const std::atomic<bool>* cancel_flag, cudaStream_t stream) {
    // Bound queued GPU work before reusing the arena on cancellation.
    CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    return check_dit_cancel(cancel_flag);
}

struct DiTTensor {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    std::vector<int64_t> shape;
    DType dtype = DType::Unknown;
    std::optional<GgmlType> gguf_type;
};

bool is_float_weight(DType dtype) {
    return dtype == DType::F16 || dtype == DType::BF16 || dtype == DType::F32;
}

Status upload_chunked(
    const uint8_t* host_src,
    size_t total_bytes,
    void* gpu_dst,
    PinnedStagingPool& staging,
    cudaStream_t stream) {
    if (total_bytes == 0) return Status::Ok();
    const size_t cap = staging.capacity_bytes();
    size_t off = 0;
    while (off < total_bytes) {
        const size_t chunk = std::min(total_bytes - off, cap);
        staging.reset();
        auto stg = staging.acquire(chunk, 256);
        if (!stg.ok()) return stg.status();
        std::memcpy(stg.value(), host_src + off, chunk);
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(
            static_cast<uint8_t*>(gpu_dst) + off,
            stg.value(),
            chunk,
            cudaMemcpyHostToDevice,
            stream));
        CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
        off += chunk;
    }
    return Status::Ok();
}

void build_timestep_embedding_256(float sigma, std::vector<float>& out_256) {
    // Matches ComfyUI timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0)
    out_256.resize(256);
    const double t = 1000.0 * static_cast<double>(sigma);
    const double log_10000 = std::log(10000.0);
    for (int i = 0; i < 128; ++i) {
        const double freq = std::exp(-log_10000 * static_cast<double>(i) / 128.0);
        const double arg = t * freq;
        out_256[static_cast<size_t>(i)] = static_cast<float>(std::cos(arg));
        out_256[static_cast<size_t>(128 + i)] = static_cast<float>(std::sin(arg));
    }
}

void build_moss_4d_pos_ids(
    int64_t H_lat,
    int64_t W_lat,
    int64_t text_len,
    std::vector<float>& pos_ids,
    const std::vector<ReferenceLatent>* refs_no_kv = nullptr,
    EditFormat format = EditFormat::MossImageEdit) {
    const int64_t img_len = H_lat * W_lat;
    int64_t ref_len = 0;
    if (refs_no_kv) {
        for (const auto& r : *refs_no_kv) {
            ref_len += r.H_lat * r.W_lat;
        }
    }
    const int64_t S = img_len + text_len + ref_len;
    pos_ids.assign(static_cast<size_t>(S) * 4, 0.0f);

    const float h_center = static_cast<float>(H_lat - 1) * 0.5f;
    const float w_center = static_cast<float>(W_lat - 1) * 0.5f;
    const float f_img = static_cast<float>(text_len);

    for (int64_t ih = 0; ih < H_lat; ++ih) {
        for (int64_t iw = 0; iw < W_lat; ++iw) {
            const int64_t idx = ih * W_lat + iw;
            pos_ids[static_cast<size_t>(idx) * 4 + 0] = 0.0f;
            pos_ids[static_cast<size_t>(idx) * 4 + 1] = f_img;
            pos_ids[static_cast<size_t>(idx) * 4 + 2] = static_cast<float>(ih) - h_center;
            pos_ids[static_cast<size_t>(idx) * 4 + 3] = static_cast<float>(iw) - w_center;
        }
    }
    for (int64_t t = 0; t < text_len; ++t) {
        const int64_t idx = img_len + t;
        pos_ids[static_cast<size_t>(idx) * 4 + 0] = 0.0f;
        pos_ids[static_cast<size_t>(idx) * 4 + 1] = static_cast<float>(t);
        pos_ids[static_cast<size_t>(idx) * 4 + 2] = 0.0f;
        pos_ids[static_cast<size_t>(idx) * 4 + 3] = 0.0f;
    }
    if (refs_no_kv && ref_len > 0) {
        int64_t off = img_len + text_len;
        const float f_ref = (format == EditFormat::MossImageEdit) ? 0.0f : static_cast<float>(text_len);
        for (size_t ri = 0; ri < refs_no_kv->size(); ++ri) {
            const auto& r = (*refs_no_kv)[ri];
            const float rh_center = static_cast<float>(r.H_lat - 1) * 0.5f;
            const float rw_center = static_cast<float>(r.W_lat - 1) * 0.5f;
            const float r_axis = static_cast<float>(ri + 1);
            for (int64_t rh = 0; rh < r.H_lat; ++rh) {
                for (int64_t rw = 0; rw < r.W_lat; ++rw) {
                    const int64_t idx = off + rh * r.W_lat + rw;
                    pos_ids[static_cast<size_t>(idx) * 4 + 0] = r_axis;
                    pos_ids[static_cast<size_t>(idx) * 4 + 1] = f_ref;
                    pos_ids[static_cast<size_t>(idx) * 4 + 2] = static_cast<float>(rh) - rh_center;
                    pos_ids[static_cast<size_t>(idx) * 4 + 3] = static_cast<float>(rw) - rw_center;
                }
            }
            off += r.H_lat * r.W_lat;
        }
    }
}

void build_moss_ref_only_pos_ids(
    const std::vector<ReferenceLatent>& refs,
    EditFormat format,
    int64_t text_len_for_rope,
    std::vector<float>& pos_ids) {
    int64_t ref_len = 0;
    for (const auto& r : refs) {
        ref_len += r.H_lat * r.W_lat;
    }
    pos_ids.assign(static_cast<size_t>(ref_len) * 4, 0.0f);
    int64_t off = 0;
    const float f_ref = (format == EditFormat::MossImageEdit) ? 0.0f : static_cast<float>(text_len_for_rope);
    for (size_t ri = 0; ri < refs.size(); ++ri) {
        const auto& r = refs[ri];
        const float rh_center = static_cast<float>(r.H_lat - 1) * 0.5f;
        const float rw_center = static_cast<float>(r.W_lat - 1) * 0.5f;
        const float r_axis = static_cast<float>(ri + 1);
        for (int64_t rh = 0; rh < r.H_lat; ++rh) {
            for (int64_t rw = 0; rw < r.W_lat; ++rw) {
                const int64_t idx = off + rh * r.W_lat + rw;
                pos_ids[static_cast<size_t>(idx) * 4 + 0] = r_axis;
                pos_ids[static_cast<size_t>(idx) * 4 + 1] = f_ref;
                pos_ids[static_cast<size_t>(idx) * 4 + 2] = static_cast<float>(rh) - rh_center;
                pos_ids[static_cast<size_t>(idx) * 4 + 3] = static_cast<float>(rw) - rw_center;
            }
        }
        off += r.H_lat * r.W_lat;
    }
}

} // namespace

MossDiT::~MossDiT() {
    graphs_.clear();
    if (graph_stream_) (void)cudaStreamDestroy(graph_stream_);
}

void MossDiT::set_graph_arena(const VramArena* arena) {
    graphs_.clear();
    graph_replays_ = 0;
    graph_arena_ = arena;
}

Status MossDiT::load(
    const SafetensorsReader& reader,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag) {
    auto cq_map = reader.extract_comfy_quant_map();
    if (!cq_map.ok()) return cq_map.status();
    auto find = [&](const std::string& name) -> std::optional<DiTTensor> {
        const auto* tensor = reader.find(name);
        if (!tensor) return std::nullopt;
        return DiTTensor{reader.tensor_data(*tensor), tensor->byte_size, tensor->shape, tensor->dtype, std::nullopt};
    };
    return load_weights(find, cq_map.value(), arena, staging, stream, cancel_flag);
}

Status MossDiT::load(
    const GgufReader& reader,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag) {
    auto find = [&](const std::string& name) -> std::optional<DiTTensor> {
        const auto* tensor = reader.find_tensor(name);
        if (!tensor) return std::nullopt;
        DiTTensor result;
        result.data = reader.tensor_data(*tensor);
        result.bytes = tensor->byte_size;
        // GGML lists the innermost dimension first. Tensor bytes are already row major.
        result.shape.assign(tensor->dims.rbegin(), tensor->dims.rend());
        switch (tensor->type) {
            case GgmlType::F32: result.dtype = DType::F32; break;
            case GgmlType::F16: result.dtype = DType::F16; break;
            case GgmlType::BF16: result.dtype = DType::BF16; break;
            default: result.gguf_type = tensor->type; break;
        }
        return result;
    };
    return load_weights(find, {}, arena, staging, stream, cancel_flag);
}

template <typename Lookup>
Status MossDiT::load_weights(
    const Lookup& find_tensor,
    const std::unordered_map<std::string, ComfyQuantMeta>& cq_map,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag) {
    ScopedNvtxRange range("DiT model upload");
    CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
    ScopedTimer timer;
    auto dispatcher = SMDispatcher::current();
    if (!dispatcher.ok()) return dispatcher.status();
    flash_attention_ = options_.attention == DiTAttention::FlashMma
        ? dispatcher.value().ops().flash_attn : nullptr;
    set_graph_arena(&arena);
    if (options_.cuda_graph && !graph_stream_) {
        CMOSS_CHECK_CUDA(cudaStreamCreateWithFlags(&graph_stream_, cudaStreamNonBlocking));
    }
    auto gemm_res = GemmContext::create();
    if (!gemm_res.ok()) return gemm_res.status();
    gemm_ = std::move(gemm_res).value();

    // SAM MOSS keeps both tensors and quantization metadata under this prefix.
    const std::string wrapped_prefix = "model.diffusion_model.";
    const std::string anchor = "video_embedder.weight";
    std::string checkpoint_prefix;
    if (!find_tensor(anchor) && find_tensor(wrapped_prefix + anchor)) {
        checkpoint_prefix = wrapped_prefix;
    }
    auto find = [&](const std::string& name) { return find_tensor(checkpoint_prefix + name); };

    fused_qkv_ = find("layers.0.proj.qkv.weight").has_value();
    has_int8_weights_ = false;
    max_unpacked_elems_ = max_weight_rows_ = 0;
    loaded_vram_bytes_ = 0;
    loaded_tensor_count_ = 0;
    lora_merged_count_ = 0;
    lora_bypass_count_ = 0;
    max_lora_out_ = max_lora_rank_ = 0;

    auto upload = [&](const DiTTensor& tensor) -> Result<void*> {
        auto dst = arena.allocate_persistent(tensor.bytes, 256);
        if (!dst.ok()) return dst.status();
        CMOSS_RETURN_IF_ERROR(upload_chunked(tensor.data, tensor.bytes, dst.value(), staging, stream));
        loaded_vram_bytes_ += tensor.bytes;
        ++loaded_tensor_count_;
        return dst.value();
    };

    auto upload_vector = [&](const DiTTensor& tensor, const std::string& name, int64_t len, FloatVector& out) -> Status {
        if (tensor.shape != std::vector<int64_t>{len} || !is_float_weight(tensor.dtype)) {
            return Status::Error(ErrorCode::ParseError, "Invalid DiT vector: " + name);
        }
        auto dst = upload(tensor);
        if (!dst.ok()) return dst.status();
        out = {dst.value(), tensor.dtype};
        return Status::Ok();
    };
    auto load_vector = [&](const std::string& name, int64_t len, FloatVector& out) -> Status {
        auto tensor = find(name);
        if (!tensor) return Status::Error(ErrorCode::InvalidArgument, "Missing tensor in MOSS-Image DiT: " + name);
        return upload_vector(*tensor, name, len, out);
    };

    auto upload_gguf = [&](const DiTTensor& tensor, const std::string& name, LinearWeight& lw) -> Status {
        const GgmlType type = *tensor.gguf_type;
        switch (type) {
            case GgmlType::Q4_0:
            case GgmlType::Q8_0:
            case GgmlType::Q4_K:
            case GgmlType::Q6_K:
                break;
            default:
                return Status::Error(ErrorCode::ParseError, "Unsupported GGUF DiT weight type " +
                    std::string(ggml_type_name(type)) + " for " + name);
        }
        auto dst = upload(tensor);
        if (!dst.ok()) return dst.status();
        lw.weight_gguf = static_cast<const uint8_t*>(dst.value());
        lw.gguf_type = type;
        max_unpacked_elems_ = std::max(max_unpacked_elems_, static_cast<size_t>(lw.out_features * lw.in_features));
        return Status::Ok();
    };

    auto load_linear = [&](const std::string& prefix, int64_t out_f, int64_t in_f, bool has_bias, LinearWeight& lw) -> Status {
        lw = LinearWeight{};
        lw.out_features = out_f;
        lw.in_features = in_f;

        const std::string w_name = prefix + ".weight";
        const auto w_desc = find(w_name);
        if (!w_desc) {
            return Status::Error(ErrorCode::InvalidArgument, "Missing DiT linear weight: " + w_name);
        }
        if (w_desc->shape != std::vector<int64_t>{out_f, in_f}) {
            return Status::Error(ErrorCode::ParseError, "Shape mismatch for " + w_name);
        }

        lw.dtype = w_desc->dtype;
        if (w_desc->gguf_type) {
            CMOSS_RETURN_IF_ERROR(upload_gguf(*w_desc, w_name, lw));
        } else if (w_desc->dtype == DType::I8) {
            const auto cq_it = cq_map.find(checkpoint_prefix + prefix);
            if (cq_it == cq_map.end() || cq_it->second.format != "int8_tensorwise") {
                return Status::Error(ErrorCode::ParseError, "Missing int8_tensorwise comfy_quant for " + prefix);
            }
            lw.is_int8 = true;
            lw.convrot = cq_it->second.convrot;
            lw.convrot_groupsize = cq_it->second.convrot_groupsize > 0 ? cq_it->second.convrot_groupsize : 256;
            if (lw.convrot && lw.convrot_groupsize != 256) {
                return Status::Error(ErrorCode::ParseError, "Unsupported ConvRot group size for " + prefix);
            }
            has_int8_weights_ = true;
            max_unpacked_elems_ = std::max(max_unpacked_elems_, static_cast<size_t>(out_f * in_f));

            auto w_dst = upload(*w_desc);
            if (!w_dst.ok()) return w_dst.status();
            lw.weight_i8 = static_cast<const int8_t*>(w_dst.value());

            const std::string sc_name = prefix + ".weight_scale";
            const auto sc_desc = find(sc_name);
            if (!sc_desc || sc_desc->dtype != DType::F32 || sc_desc->bytes != out_f * sizeof(float)) {
                return Status::Error(ErrorCode::ParseError, "Invalid weight_scale for " + prefix);
            }
            auto sc_dst = upload(*sc_desc);
            if (!sc_dst.ok()) return sc_dst.status();
            lw.weight_scale = static_cast<const float*>(sc_dst.value());
        } else {
            if (!is_float_weight(w_desc->dtype)) {
                return Status::Error(ErrorCode::ParseError, "Unsupported DiT weight dtype for " + w_name);
            }
            auto dst = upload(*w_desc);
            if (!dst.ok()) return dst.status();
            if (w_desc->dtype == DType::F16) {
                lw.weight_f16_mut = dst.value();
            } else {
                lw.weight_non_native = dst.value();
                max_unpacked_elems_ = std::max(max_unpacked_elems_, static_cast<size_t>(out_f * in_f));
                max_weight_rows_ = std::max(max_weight_rows_, static_cast<size_t>(out_f));
            }
        }

        if (has_bias) {
            const std::string b_name = prefix + ".bias";
            if (const auto bias = find(b_name)) {
                CMOSS_RETURN_IF_ERROR(upload_vector(*bias, b_name, out_f, lw.bias));
            }
        }
        return Status::Ok();
    };

    const int64_t D = cfg_.dim;          // 3072
    const int64_t F = cfg_.ffn_dim;      // 8192
    const int64_t HD = cfg_.head_dim;    // 128

    CMOSS_RETURN_IF_ERROR(load_linear("video_embedder", D, cfg_.latent_channels, true, video_embedder_));
    CMOSS_RETURN_IF_ERROR(load_linear("text_embedder.proj", D, cfg_.text_dim, true, text_proj_));
    for (int i = 0; i < 2; ++i) {
        const std::string p = "text_embedder.blocks." + std::to_string(i) + ".";
        auto& tb = text_blocks_[i];
        CMOSS_RETURN_IF_ERROR(load_vector(p + "norm1.weight", D, tb.norm1));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "norm2.weight", D, tb.norm2));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "q_norm.weight", HD, tb.q_norm));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "k_norm.weight", HD, tb.k_norm));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "qkv", 3 * D, D, true, tb.qkv));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "proj", D, D, true, tb.proj));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "ffn_gate", F, D, true, tb.ffn_gate));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "ffn_up", F, D, true, tb.ffn_up));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "ffn_down", D, F, true, tb.ffn_down));
    }

    CMOSS_RETURN_IF_ERROR(load_linear("time_embedding.0", D, 256, true, time_in_));
    CMOSS_RETURN_IF_ERROR(load_linear("time_embedding.2", D, D, true, time_out_));
    CMOSS_RETURN_IF_ERROR(load_linear("shared_block_modulation", 6 * D, D, true, shared_mod_));
    CMOSS_RETURN_IF_ERROR(load_linear("video_head_modulation", 2 * D, D, true, head_mod_));
    CMOSS_RETURN_IF_ERROR(load_vector("final_norm_video.weight", D, final_norm_video_));
    CMOSS_RETURN_IF_ERROR(load_linear("final_linear_video", cfg_.latent_channels, D, false, final_linear_video_));

    blocks_.clear();
    blocks_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
        const std::string p = "layers." + std::to_string(i) + ".";
        BlockWeights& bw = blocks_[static_cast<size_t>(i)];
        CMOSS_RETURN_IF_ERROR(load_vector(p + "norm1.weight", D, bw.norm1));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "norm2.weight", D, bw.norm2));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "q_norm.weight", HD, bw.q_norm));
        CMOSS_RETURN_IF_ERROR(load_vector(p + "k_norm.weight", HD, bw.k_norm));
        if (fused_qkv_) {
            CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.qkv", 3 * D, D, false, bw.qkv));
        } else {
            CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.q", D, D, false, bw.q));
            CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.k", D, D, false, bw.k));
            CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.v", D, D, false, bw.v));
        }
        CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.o", D, D, false, bw.o));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.ffn_up_gate", 2 * F, D, false, bw.ffn_up_gate));
        CMOSS_RETURN_IF_ERROR(load_linear(p + "proj.ffn_down", D, F, false, bw.ffn_down));
    }

    CMOSS_LOG_INFO("MossDiT loaded ", loaded_tensor_count_, " tensors (",
                   loaded_vram_bytes_ / (1024.0 * 1024.0 * 1024.0), " GiB VRAM, fused_qkv=",
                   fused_qkv_, ", int8=", has_int8_weights_, ") in ", timer.elapsed_ms(), " ms");
    return Status::Ok();
}

Status MossDiT::apply_lora(
    const LoraWeights& lora,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag) {
    if (blocks_.empty()) {
        return Status::Error(ErrorCode::InternalError, "MossDiT must be loaded before applying LoRA");
    }
    graphs_.clear();

    for (const auto& mod : lora.modules()) {
        CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
        if (mod.layer_idx < 0 || mod.layer_idx >= cfg_.num_layers) continue;
        BlockWeights& bw = blocks_[static_cast<size_t>(mod.layer_idx)];

        LinearWeight* target_lw = nullptr;
        int64_t row_offset = 0;

        switch (mod.target) {
            case LoraModule::Target::Q:
                if (fused_qkv_) { target_lw = &bw.qkv; row_offset = 0; }
                else { target_lw = &bw.q; }
                break;
            case LoraModule::Target::K:
                if (fused_qkv_) { target_lw = &bw.qkv; row_offset = cfg_.dim; }
                else { target_lw = &bw.k; }
                break;
            case LoraModule::Target::V:
                if (fused_qkv_) { target_lw = &bw.qkv; row_offset = 2 * cfg_.dim; }
                else { target_lw = &bw.v; }
                break;
            case LoraModule::Target::QKV:
                if (fused_qkv_) { target_lw = &bw.qkv; row_offset = 0; }
                break;
            case LoraModule::Target::O:
                target_lw = &bw.o;
                break;
            case LoraModule::Target::FfnUpGate:
                target_lw = &bw.ffn_up_gate;
                break;
            case LoraModule::Target::FfnDown:
                target_lw = &bw.ffn_down;
                break;
        }
        if (!target_lw) continue;

        if (mod.in_dim != target_lw->in_features || row_offset + mod.out_dim > target_lw->out_features) {
            return Status::Error(ErrorCode::ParseError, "LoRA shape incompatible with DiT layer " + std::to_string(mod.layer_idx));
        }

        if (mod.effective_scale() == 0.0f) continue;
        const size_t down_bytes = mod.down_f32.size() * sizeof(float);
        const size_t up_bytes = mod.up_f32.size() * sizeof(float);

        if (target_lw->dtype == DType::F16 && !options_.lora_fp32_bypass) {
            // Compute the adapter product in FP32; only the final merged weight is rounded.
            VramArena::ScopedScratch sc(arena);
            auto d_down = arena.allocate_scratch(down_bytes, 256);
            auto d_up = arena.allocate_scratch(up_bytes, 256);
            auto d_delta = arena.allocate_scratch(static_cast<size_t>(mod.out_dim * mod.in_dim) * sizeof(float), 256);
            if (!d_down.ok() || !d_up.ok() || !d_delta.ok()) return Status::Error(ErrorCode::OutOfMemory, "LoRA merge scratch OOM");

            CMOSS_RETURN_IF_ERROR(upload_chunked(reinterpret_cast<const uint8_t*>(mod.down_f32.data()), down_bytes, d_down.value(), staging, stream));
            CMOSS_RETURN_IF_ERROR(upload_chunked(reinterpret_cast<const uint8_t*>(mod.up_f32.data()), up_bytes, d_up.value(), staging, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f32(
                static_cast<const float*>(d_up.value()), static_cast<const float*>(d_down.value()), false,
                static_cast<float*>(d_delta.value()),
                mod.out_dim, mod.in_dim, mod.rank, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::merge_lora_to_f16_weight(
                target_lw->weight_f16_mut,
                row_offset,
                static_cast<const float*>(d_delta.value()),
                mod.effective_scale(),
                mod.out_dim,
                mod.in_dim,
                stream));
            CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
            ++lora_merged_count_;
        } else {
            // Low-rank bypass for weights that are unpacked at inference time.
            auto d_down = arena.allocate_persistent(down_bytes, 256);
            auto d_up = arena.allocate_persistent(up_bytes, 256);
            if (!d_down.ok() || !d_up.ok()) return Status::Error(ErrorCode::OutOfMemory, "LoRA bypass persistent OOM");

            CMOSS_RETURN_IF_ERROR(upload_chunked(reinterpret_cast<const uint8_t*>(mod.down_f32.data()), down_bytes, d_down.value(), staging, stream));
            CMOSS_RETURN_IF_ERROR(upload_chunked(reinterpret_cast<const uint8_t*>(mod.up_f32.data()), up_bytes, d_up.value(), staging, stream));

            BypassAdapter ad;
            ad.down = static_cast<const float*>(d_down.value());
            ad.up = static_cast<const float*>(d_up.value());
            ad.rank = mod.rank;
            ad.in_dim = mod.in_dim;
            ad.out_dim = mod.out_dim;
            ad.col_offset = row_offset;
            ad.scale = mod.effective_scale();
            target_lw->bypass_loras.push_back(ad);
            loaded_vram_bytes_ += down_bytes + up_bytes;
            ++lora_bypass_count_;
            max_lora_rank_ = std::max(max_lora_rank_, static_cast<size_t>(mod.rank));
            max_lora_out_ = std::max(max_lora_out_, static_cast<size_t>(mod.out_dim));
        }
    }

    CMOSS_LOG_INFO("Applied LoRA: merged=", lora_merged_count_, " offline, bypass=", lora_bypass_count_);
    return Status::Ok();
}

Status MossDiT::run_linear(
    const LinearWeight& w,
    const float* x_f32,
    float* y_f32,
    int64_t M,
    ScratchContext& sc,
    cudaStream_t stream,
    bool input_situ) const {
    const void* weight = w.weight_f16_mut;
    const float* col_scales = w.weight_scale;
    if (w.is_int8) {
        ScopedNvtxRange range("DiT INT8 weight unpack");
        CMOSS_RETURN_IF_ERROR(cuda_ops::dequant_i8_to_f16_raw(
            w.weight_i8, sc.unpacked_f16, static_cast<size_t>(w.out_features * w.in_features), stream));
        weight = sc.unpacked_f16;
    } else if (w.weight_gguf) {
        ScopedNvtxRange range("DiT GGUF weight unpack");
        CMOSS_RETURN_IF_ERROR(cuda_ops::dequant_gguf_to_f16(w.weight_gguf, sc.unpacked_f16,
            static_cast<size_t>(w.out_features * w.in_features), w.gguf_type, stream));
        weight = sc.unpacked_f16;
    } else if (w.weight_non_native) {
        ScopedNvtxRange range("DiT BF16 or FP32 weight conversion");
        if (w.dtype == DType::BF16) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::bf16_to_f16_row_scaled(
                w.weight_non_native, sc.unpacked_f16, sc.weight_row_scales, w.out_features, w.in_features, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(
                static_cast<const float*>(w.weight_non_native), sc.unpacked_f16, sc.weight_row_scales,
                w.out_features, w.in_features, stream));
        }
        weight = sc.unpacked_f16;
        col_scales = sc.weight_row_scales;
    }
    for (int64_t row_off = 0; row_off < M; row_off += sc.linear_chunk) {
        const int64_t cur_M = std::min(sc.linear_chunk, M - row_off);
        const float* x_chunk = x_f32 + row_off * w.in_features * (input_situ ? 2 : 1);
        float* y_chunk = y_f32 + row_off * w.out_features;

        {
            ScopedNvtxRange range(input_situ ? "DiT fused SiTU" :
                (w.convrot ? "DiT activation ConvRot" : "DiT activation FP16 conversion"));
            if (input_situ) {
                CMOSS_RETURN_IF_ERROR(cuda_ops::dit_situ_to_f16(
                    x_chunk, sc.act_f16, cur_M, w.in_features, w.convrot, stream));
            } else if (w.convrot) {
                CMOSS_RETURN_IF_ERROR(cuda_ops::convrot_fwht256_f32_to_f16_scaled(
                    x_chunk, sc.act_f16, sc.row_scales, cur_M, w.in_features, stream));
            } else {
                CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(
                    x_chunk, sc.act_f16, sc.row_scales, cur_M, w.in_features, stream));
            }
        }
        {
            ScopedNvtxRange range(w.is_int8 ? "DiT INT8 to FP16 Tensor Core GEMM" : "DiT FP16 Tensor Core GEMM");
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                sc.act_f16, weight, y_chunk, cur_M, w.out_features, w.in_features,
                stream));
        }
        if (!input_situ || col_scales || w.bias.data) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_linear_epilogue_f32(
                y_chunk, input_situ ? nullptr : sc.row_scales, col_scales, w.bias.data,
                static_cast<int>(cur_M), static_cast<int>(w.out_features), stream, w.bias.dtype));
        }

        for (const auto& ad : w.bypass_loras) {
            ScopedNvtxRange range("DiT LoRA FP32 bypass");
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(
                x_chunk, ad.down, sc.lora_tmp_f32, cur_M, ad.rank, ad.in_dim, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(
                sc.lora_tmp_f32, ad.up, sc.lora_delta_f32, cur_M, ad.out_dim, ad.rank, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::add_scaled_strided_cols_f32(
                y_chunk, w.out_features, ad.col_offset, sc.lora_delta_f32, cur_M, ad.out_dim, ad.scale, stream));
        }
    }

    return Status::Ok();
}

Status MossDiT::build_ref_kv_cache(
    const std::vector<ReferenceLatent>& refs,
    EditFormat format,
    int64_t text_len_for_rope,
    VramArena& arena,
    MossRefKvCache& out_cache,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag) const {
    out_cache = MossRefKvCache{};
    CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
    if (blocks_.empty()) {
        return Status::Error(ErrorCode::InternalError, "MossDiT is not loaded");
    }
    if (refs.empty()) {
        return Status::Ok();
    }

    int64_t ref_len = 0;
    int64_t max_ref_pixels = 0;
    for (const auto& r : refs) {
        if (r.H_lat <= 0 || r.W_lat <= 0 ||
            r.nchw.size() != static_cast<size_t>(cfg_.latent_channels * r.H_lat * r.W_lat)) {
            return Status::Error(ErrorCode::InvalidArgument, "Invalid reference latent dimensions");
        }
        const int64_t hw = r.H_lat * r.W_lat;
        ref_len += hw;
        max_ref_pixels = std::max(max_ref_pixels, hw);
    }

    ScopedNvtxRange range("DiT build_ref_kv_cache");
    ScopedTimer timer;

    const int64_t D = cfg_.dim;
    const int64_t F = cfg_.ffn_dim;
    const int64_t C = cfg_.latent_channels;
    const int64_t HD = cfg_.head_dim;

    out_cache.ref_len = ref_len;
    out_cache.format = format;
    out_cache.text_len_for_rope = text_len_for_rope;

    const size_t kv_elem_count = static_cast<size_t>(ref_len * D);
    const size_t kv_bytes_per_tensor = kv_elem_count * sizeof(uint16_t);
    const size_t total_kv_bytes = static_cast<size_t>(cfg_.num_layers) * 2 * (kv_bytes_per_tensor + 256);
    const bool store_on_gpu = arena.free_bytes() > total_kv_bytes + (1536ULL << 20);
    out_cache.on_gpu = store_on_gpu;

    if (store_on_gpu) {
        out_cache.k_gpu.resize(static_cast<size_t>(cfg_.num_layers), nullptr);
        out_cache.v_gpu.resize(static_cast<size_t>(cfg_.num_layers), nullptr);
        for (int i = 0; i < cfg_.num_layers; ++i) {
            auto kg = arena.allocate_persistent(kv_bytes_per_tensor, 256);
            auto vg = arena.allocate_persistent(kv_bytes_per_tensor, 256);
            if (!kg.ok() || !vg.ok()) {
                return Status::Error(ErrorCode::OutOfMemory, "Reference KV cache persistent allocation OOM");
            }
            out_cache.k_gpu[static_cast<size_t>(i)] = kg.value();
            out_cache.v_gpu[static_cast<size_t>(i)] = vg.value();
        }
    } else {
        out_cache.k_host.resize(static_cast<size_t>(cfg_.num_layers));
        out_cache.v_host.resize(static_cast<size_t>(cfg_.num_layers));
        for (int i = 0; i < cfg_.num_layers; ++i) {
            CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
            out_cache.k_host[static_cast<size_t>(i)].resize(kv_elem_count);
            out_cache.v_host[static_cast<size_t>(i)].resize(kv_elem_count);
        }
    }

    VramArena::ScopedScratch arena_scope(arena);
    auto alloc_f32 = [&](size_t numel) -> Result<float*> {
        auto r = arena.allocate_scratch(numel * sizeof(float), 256);
        if (!r.ok()) return r.status();
        return static_cast<float*>(r.value());
    };
    auto alloc_void = [&](size_t bytes) -> Result<void*> {
        auto r = arena.allocate_scratch(bytes, 256);
        if (!r.ok()) return r.status();
        return r.value();
    };

    ScratchContext sc;
    if (max_unpacked_elems_) {
        auto r = alloc_void(max_unpacked_elems_ * 2ULL); if (!r.ok()) return r.status();
        sc.unpacked_f16 = r.value();
    }
    if (max_weight_rows_) {
        auto r = alloc_f32(max_weight_rows_); if (!r.ok()) return r.status();
        sc.weight_row_scales = r.value();
    }
    void* kv_tmp_f16 = nullptr;
    if (!store_on_gpu) {
        auto r = alloc_void(kv_bytes_per_tensor); if (!r.ok()) return r.status();
        kv_tmp_f16 = r.value();
    }

    auto x_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!x_r.ok()) return x_r.status();
    auto y_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!y_r.ok()) return y_r.status();
    auto q_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!q_r.ok()) return q_r.status();
    auto k_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!k_r.ok()) return k_r.status();
    auto v_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!v_r.ok()) return v_r.status();
    auto attn_out_r = alloc_f32(static_cast<size_t>(ref_len * D)); if (!attn_out_r.ok()) return attn_out_r.status();
    auto pos_ids_r = alloc_f32(static_cast<size_t>(ref_len * 4)); if (!pos_ids_r.ok()) return pos_ids_r.status();

    float* rope = nullptr;
    if (options_.cache_rope) {
        auto r = alloc_f32(static_cast<size_t>(ref_len * 128));
        if (!r.ok()) return r.status();
        rope = r.value();
    }
    auto t_emb_r = alloc_f32(256); if (!t_emb_r.ok()) return t_emb_r.status();
    auto vec_r = alloc_f32(static_cast<size_t>(D)); if (!vec_r.ok()) return vec_r.status();
    auto mod_r = alloc_f32(static_cast<size_t>(6 * D)); if (!mod_r.ok()) return mod_r.status();
    auto lat_nchw_r = alloc_f32(static_cast<size_t>(C * max_ref_pixels)); if (!lat_nchw_r.ok()) return lat_nchw_r.status();
    auto lat_nhwc_r = alloc_f32(static_cast<size_t>(max_ref_pixels * C)); if (!lat_nhwc_r.ok()) return lat_nhwc_r.status();

    void* flash_packed = nullptr;
    float* flash_maxima = nullptr;
    const bool use_flash_attention = flash_attention_ && ref_len >= 512;
    if (use_flash_attention) {
        auto packed = alloc_void(static_cast<size_t>(3 * ref_len * D) * sizeof(uint16_t));
        if (!packed.ok()) return packed.status();
        auto maxima = alloc_f32(static_cast<size_t>(3 * cfg_.num_heads));
        if (!maxima.ok()) return maxima.status();
        flash_packed = packed.value();
        flash_maxima = maxima.value();
    }
    const int64_t B_q = ref_len > 16384 ? 256 : 512;
    float* legacy_scales = nullptr;
    void* legacy_k = nullptr;
    void* legacy_v = nullptr;
    void* legacy_q = nullptr;
    float* legacy_scores = nullptr;
    void* legacy_probs = nullptr;
    float* legacy_out = nullptr;
    if (!use_flash_attention && ref_len >= 1024) {
        auto scales = alloc_f32(3);
        auto k_buf = alloc_void(static_cast<size_t>(ref_len * HD) * sizeof(uint16_t));
        auto v_buf = alloc_void(static_cast<size_t>(ref_len * HD) * sizeof(uint16_t));
        auto q_buf = alloc_void(static_cast<size_t>(B_q * HD) * sizeof(uint16_t));
        auto scores = alloc_f32(static_cast<size_t>(B_q * ref_len));
        auto probs = alloc_void(static_cast<size_t>(B_q * ref_len) * sizeof(uint16_t));
        auto out = alloc_f32(static_cast<size_t>(B_q * HD));
        if (!scales.ok() || !k_buf.ok() || !v_buf.ok() || !q_buf.ok() || !scores.ok() || !probs.ok() || !out.ok()) {
            return Status::Error(ErrorCode::OutOfMemory, "Reference KV cache attention OOM");
        }
        legacy_scales = scales.value();
        legacy_k = k_buf.value();
        legacy_v = v_buf.value();
        legacy_q = q_buf.value();
        legacy_scores = scores.value();
        legacy_probs = probs.value();
        legacy_out = out.value();
    }

    float* proj_buf = nullptr;
    float* ffn_act = nullptr;
    const auto chunk_mark = arena.scratch_mark();
    int64_t chunk_S = std::min(ref_len, kMaxLinearChunk);
    for (;;) {
        auto act = alloc_void(static_cast<size_t>(chunk_S) * 16384ULL * sizeof(uint16_t));
        auto scales = alloc_f32(static_cast<size_t>(chunk_S));
        bool lora_ok = true;
        if (lora_bypass_count_ > 0) {
            auto tmp = alloc_f32(static_cast<size_t>(chunk_S) * max_lora_rank_);
            auto delta = alloc_f32(static_cast<size_t>(chunk_S) * max_lora_out_);
            if (!tmp.ok() || !delta.ok()) lora_ok = false;
            else {
                sc.lora_tmp_f32 = tmp.value();
                sc.lora_delta_f32 = delta.value();
            }
        }
        auto projection = alloc_f32(static_cast<size_t>(chunk_S * std::max(3 * D, 2 * F)));
        Status act_status = Status::Ok();
        if (!(options_.fuse_situ && lora_bypass_count_ == 0)) {
            auto activation = alloc_f32(static_cast<size_t>(chunk_S * F));
            if (!activation.ok()) act_status = activation.status();
            else ffn_act = activation.value();
        }
        if (act.ok() && scales.ok() && lora_ok && projection.ok() && act_status.ok()) {
            sc.act_f16 = act.value();
            sc.row_scales = scales.value();
            proj_buf = projection.value();
            sc.linear_chunk = chunk_S;
            break;
        }
        if (chunk_S <= 256) {
            return Status::Error(ErrorCode::OutOfMemory, "Reference KV cache linear scratch OOM");
        }
        arena.reset_scratch(chunk_mark);
        chunk_S = std::max<int64_t>(256, chunk_S / 2);
    }

    float* x = x_r.value();
    float* y = y_r.value();
    float* qkv = proj_buf;
    float* q = q_r.value();
    float* k = k_r.value();
    float* v = v_r.value();
    float* attn_out = attn_out_r.value();
    float* ffn_buf = proj_buf;
    float* pos_ids = pos_ids_r.value();
    float* t_emb = t_emb_r.value();
    float* vec = vec_r.value();
    float* mod = mod_r.value();

    std::vector<float> h_pos_ids;
    build_moss_ref_only_pos_ids(refs, format, text_len_for_rope, h_pos_ids);
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(pos_ids, h_pos_ids.data(), h_pos_ids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    std::vector<float> h_t_emb;
    build_timestep_embedding_256(0.0f, h_t_emb);
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(t_emb, h_t_emb.data(), h_t_emb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    if (rope) {
        CMOSS_RETURN_IF_ERROR(cuda_ops::dit_build_rope_4d_f32(pos_ids, rope, ref_len, cfg_.rope_theta, stream));
    }

    CMOSS_RETURN_IF_ERROR(run_linear(time_in_, t_emb, vec, 1, sc, stream));
    CMOSS_RETURN_IF_ERROR(cuda_ops::silu_inplace_f32(vec, static_cast<size_t>(D), stream));
    CMOSS_RETURN_IF_ERROR(run_linear(time_out_, vec, y, 1, sc, stream));
    CMOSS_RETURN_IF_ERROR(run_linear(shared_mod_, y, mod, 1, sc, stream));

    const float* shift1 = mod + 0 * D;
    const float* scale1 = mod + 1 * D;
    const float* gate1  = mod + 2 * D;
    const float* shift2 = mod + 3 * D;
    const float* scale2 = mod + 4 * D;
    const float* gate2  = mod + 5 * D;

    int64_t tok_off = 0;
    for (const auto& r : refs) {
        const int64_t hw = r.H_lat * r.W_lat;
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(
            lat_nchw_r.value(), r.nchw.data(),
            static_cast<size_t>(C * hw) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::nchw_to_nhwc_f32(lat_nchw_r.value(), lat_nhwc_r.value(), C, r.H_lat, r.W_lat, stream));
        CMOSS_RETURN_IF_ERROR(run_linear(video_embedder_, lat_nhwc_r.value(), x + tok_off * D, hw, sc, stream));
        tok_off += hw;
    }

    for (int i = 0; i < cfg_.num_layers; ++i) {
        if (cancel_flag && i % kLayersPerCancelCheckpoint == 0) {
            CMOSS_RETURN_IF_ERROR(wait_for_dit_checkpoint(cancel_flag, stream));
        }
        const BlockWeights& bw = blocks_[static_cast<size_t>(i)];

        for (int64_t off = 0; off < ref_len; off += chunk_S) {
            const int64_t cur = std::min(chunk_S, ref_len - off);
            CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                x + off * D, bw.norm1.data, shift1, scale1, y + off * D, cur, D, cfg_.rms_norm_eps, stream, bw.norm1.dtype));
            if (fused_qkv_) {
                CMOSS_RETURN_IF_ERROR(run_linear(bw.qkv, y + off * D, qkv, cur, sc, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::dit_qk_norm_rope_4d_f32(
                    qkv, nullptr, nullptr, nullptr, q + off * D, k + off * D, v + off * D,
                    bw.q_norm.data, bw.k_norm.data, pos_ids + off * 4, cur, cfg_.num_heads, cfg_.head_dim,
                    cfg_.rope_theta, cfg_.rms_norm_eps, stream, rope ? rope + off * 128 : nullptr, bw.q_norm.dtype, bw.k_norm.dtype));
            } else {
                CMOSS_RETURN_IF_ERROR(run_linear(bw.q, y + off * D, qkv, cur, sc, stream));
                CMOSS_RETURN_IF_ERROR(run_linear(bw.k, y + off * D, qkv + cur * D, cur, sc, stream));
                CMOSS_RETURN_IF_ERROR(run_linear(bw.v, y + off * D, qkv + 2 * cur * D, cur, sc, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::dit_qk_norm_rope_4d_f32(
                    nullptr, qkv, qkv + cur * D, qkv + 2 * cur * D, q + off * D, k + off * D, v + off * D,
                    bw.q_norm.data, bw.k_norm.data, pos_ids + off * 4, cur, cfg_.num_heads, cfg_.head_dim,
                    cfg_.rope_theta, cfg_.rms_norm_eps, stream, rope ? rope + off * 128 : nullptr, bw.q_norm.dtype, bw.k_norm.dtype));
            }
        }

        if (store_on_gpu) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(
                k, const_cast<void*>(out_cache.k_gpu[static_cast<size_t>(i)]), kv_elem_count, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(
                v, const_cast<void*>(out_cache.v_gpu[static_cast<size_t>(i)]), kv_elem_count, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(k, kv_tmp_f16, kv_elem_count, stream));
            CMOSS_CHECK_CUDA(cudaMemcpyAsync(
                out_cache.k_host[static_cast<size_t>(i)].data(), kv_tmp_f16, kv_bytes_per_tensor, cudaMemcpyDeviceToHost, stream));
            CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(v, kv_tmp_f16, kv_elem_count, stream));
            CMOSS_CHECK_CUDA(cudaMemcpyAsync(
                out_cache.v_host[static_cast<size_t>(i)].data(), kv_tmp_f16, kv_bytes_per_tensor, cudaMemcpyDeviceToHost, stream));
            CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
        }

        if (use_flash_attention) {
            CMOSS_RETURN_IF_ERROR(flash_attention_(
                q, k, v, attn_out, flash_packed, flash_maxima,
                static_cast<int>(ref_len), static_cast<int>(ref_len), cfg_.num_heads, stream));
        } else if (ref_len < 1024) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_bidirectional_flash_attn_f32(
                q, k, v, attn_out, ref_len, ref_len, cfg_.num_heads, cfg_.head_dim, stream));
        } else {
            float* d_q_max = legacy_scales + 0;
            float* d_k_max = legacy_scales + 1;
            float* d_v_max = legacy_scales + 2;
            const float base_scale = 1.0f / std::sqrt(static_cast<float>(HD));

            for (int h = 0; h < cfg_.num_heads; ++h) {
                const int64_t h_off = static_cast<int64_t>(h) * HD;
                CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(q, d_q_max, ref_len, D, h_off, HD, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(k, d_k_max, ref_len, D, h_off, HD, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(v, d_v_max, ref_len, D, h_off, HD, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(k, legacy_k, d_k_max, ref_len, D, h_off, HD, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(v, legacy_v, d_v_max, ref_len, D, h_off, HD, stream));

                for (int64_t q_off = 0; q_off < ref_len; q_off += B_q) {
                    const int64_t cur_q = std::min(B_q, ref_len - q_off);
                    CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(
                        q + q_off * D, legacy_q, d_q_max, cur_q, D, h_off, HD, stream));
                    CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                        legacy_q, legacy_k, legacy_scores, cur_q, ref_len, HD, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_scale_to_f16(
                        legacy_scores, legacy_probs, cur_q, ref_len, base_scale, d_q_max, d_k_max, stream));
                    CMOSS_RETURN_IF_ERROR(gemm_.matmul_f16_to_f32(
                        legacy_probs, false, legacy_v, false, legacy_out, cur_q, HD, ref_len, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::scatter_head_f32_scaled(
                        legacy_out, attn_out + q_off * D, d_v_max, cur_q, D, h_off, HD, stream));
                }
            }
        }

        CMOSS_RETURN_IF_ERROR(run_linear(bw.o, attn_out, y, ref_len, sc, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::gated_residual_add_f32(x, y, gate1, nullptr, ref_len, D, stream));

        for (int64_t off = 0; off < ref_len; off += chunk_S) {
            const int64_t cur = std::min(chunk_S, ref_len - off);
            CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                x + off * D, bw.norm2.data, shift2, scale2, y + off * D, cur, D, cfg_.rms_norm_eps, stream, bw.norm2.dtype));
            CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_up_gate, y + off * D, ffn_buf, cur, sc, stream));
            if (options_.fuse_situ && bw.ffn_down.bypass_loras.empty()) {
                CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_down, ffn_buf, y + off * D, cur, sc, stream, true));
            } else {
                CMOSS_RETURN_IF_ERROR(cuda_ops::dit_situ_f32(ffn_buf, nullptr, ffn_act, cur, F, true, stream));
                CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_down, ffn_act, y + off * D, cur, sc, stream));
            }
            CMOSS_RETURN_IF_ERROR(cuda_ops::gated_residual_add_f32(x + off * D, y + off * D, gate2, nullptr, cur, D, stream));
        }
    }

    CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
    CMOSS_LOG_INFO("Built MossRefKvCache: ref_len=", ref_len, ", on_gpu=", store_on_gpu,
                   ", ", (total_kv_bytes / (1024.0 * 1024.0)), " MiB in ", timer.elapsed_ms(), " ms");
    return Status::Ok();
}

Status MossDiT::forward(
    const float* latent_nchw,
    int64_t H_lat,
    int64_t W_lat,
    float sigma,
    const float* context_f32,
    int64_t text_len,
    const std::vector<int>& skip_layers,
    VramArena& arena,
    float* out_velocity_nchw,
    bool io_on_device,
    cudaStream_t stream,
    const MossRefKvCache* ref_kv,
    const std::vector<ReferenceLatent>* ref_latents_no_kv,
    const std::atomic<bool>* cancel_flag,
    MossTeaCache* tea_cache,
    bool force_refresh) const {
    ScopedNvtxRange range("DiT forward");
    if (io_on_device) tea_cache = nullptr;
    CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
    if (blocks_.empty()) {
        return Status::Error(ErrorCode::InternalError, "MossDiT is not loaded");
    }
    if (H_lat <= 0 || W_lat <= 0 || text_len <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid DiT input dimensions");
    }
    const bool has_ref_kv = (ref_kv != nullptr && ref_kv->valid());
    const bool has_ref_no_kv = (!has_ref_kv && ref_latents_no_kv != nullptr && !ref_latents_no_kv->empty());
    int64_t ref_len_no_kv = 0;
    int64_t max_ref_no_kv_pixels = 0;
    if (has_ref_no_kv) {
        for (const auto& r : *ref_latents_no_kv) {
            if (r.H_lat <= 0 || r.W_lat <= 0 ||
                r.nchw.size() != static_cast<size_t>(cfg_.latent_channels * r.H_lat * r.W_lat)) {
                return Status::Error(ErrorCode::InvalidArgument, "Invalid reference latent dimensions");
            }
            const int64_t hw = r.H_lat * r.W_lat;
            ref_len_no_kv += hw;
            max_ref_no_kv_pixels = std::max(max_ref_no_kv_pixels, hw);
        }
    }

    const int64_t img_len = H_lat * W_lat;
    const int64_t S_main = img_len + text_len;
    const int64_t S = S_main + ref_len_no_kv;
    const int64_t ref_kv_len = has_ref_kv ? ref_kv->ref_len : 0;
    const int64_t S_kv = ref_kv_len + S;
    const int64_t D = cfg_.dim;     // 3072
    const int64_t F = cfg_.ffn_dim; // 8192
    const int64_t C = cfg_.latent_channels; // 128

    std::unordered_set<int> skip_set(skip_layers.begin(), skip_layers.end());
    const size_t image_elements = static_cast<size_t>(img_len * D);

    const auto scratch_mark = arena.scratch_mark();
    VramArena::ScopedScratch arena_scope(arena);
    auto alloc_f32 = [&](size_t numel) -> Result<float*> {
        auto r = arena.allocate_scratch(numel * sizeof(float), 256);
        if (!r.ok()) return r.status();
        return static_cast<float*>(r.value());
    };
    auto alloc_void = [&](size_t bytes) -> Result<void*> {
        auto r = arena.allocate_scratch(bytes, 256);
        if (!r.ok()) return r.status();
        return r.value();
    };

    ScratchContext sc;
    if (max_unpacked_elems_) {
        auto r = alloc_void(max_unpacked_elems_ * 2ULL); if (!r.ok()) return r.status();
        sc.unpacked_f16 = r.value();
    }
    if (max_weight_rows_) {
        auto r = alloc_f32(max_weight_rows_); if (!r.ok()) return r.status();
        sc.weight_row_scales = r.value();
    }
    auto x_r = alloc_f32(static_cast<size_t>(S * D)); if (!x_r.ok()) return x_r.status();
    auto y_r = alloc_f32(static_cast<size_t>(S * D)); if (!y_r.ok()) return y_r.status();
    auto q_r = alloc_f32(static_cast<size_t>(S * D)); if (!q_r.ok()) return q_r.status();
    auto k_r = alloc_f32(static_cast<size_t>(S_kv * D)); if (!k_r.ok()) return k_r.status();
    auto v_r = alloc_f32(static_cast<size_t>(S_kv * D)); if (!v_r.ok()) return v_r.status();
    auto attn_out_r = alloc_f32(static_cast<size_t>(S * D)); if (!attn_out_r.ok()) return attn_out_r.status();
    auto ffn_gate_r = alloc_f32(static_cast<size_t>(text_len * F)); if (!ffn_gate_r.ok()) return ffn_gate_r.status();

    auto pos_ids_r = alloc_f32(static_cast<size_t>(S * 4)); if (!pos_ids_r.ok()) return pos_ids_r.status();
    float* rope = nullptr;
    if (options_.cache_rope) {
        auto r = alloc_f32(static_cast<size_t>(S * 128));
        if (!r.ok()) return r.status();
        rope = r.value();
    }
    auto t_emb_r = alloc_f32(256); if (!t_emb_r.ok()) return t_emb_r.status();
    auto vec_r = alloc_f32(static_cast<size_t>(D)); if (!vec_r.ok()) return vec_r.status();
    auto mod_r = alloc_f32(static_cast<size_t>(6 * D)); if (!mod_r.ok()) return mod_r.status();
    auto head_mod_r = alloc_f32(static_cast<size_t>(2 * D)); if (!head_mod_r.ok()) return head_mod_r.status();

    float* t_emb_t0 = nullptr;
    float* mod_t0 = nullptr;
    if (has_ref_no_kv) {
        auto te0 = alloc_f32(256); if (!te0.ok()) return te0.status();
        auto m0 = alloc_f32(static_cast<size_t>(6 * D)); if (!m0.ok()) return m0.status();
        t_emb_t0 = te0.value();
        mod_t0 = m0.value();
    }

    void* kv_host_tmp_f16 = nullptr;
    if (has_ref_kv && !ref_kv->on_gpu) {
        auto r = alloc_void(static_cast<size_t>(ref_kv_len * D) * sizeof(uint16_t));
        if (!r.ok()) return r.status();
        kv_host_tmp_f16 = r.value();
    }

    const int64_t max_img_pixels = std::max(img_len, max_ref_no_kv_pixels);
    auto lat_nchw_r = alloc_f32(static_cast<size_t>(C * max_img_pixels)); if (!lat_nchw_r.ok()) return lat_nchw_r.status();
    auto lat_nhwc_r = alloc_f32(static_cast<size_t>(max_img_pixels * C)); if (!lat_nhwc_r.ok()) return lat_nhwc_r.status();
    auto ctx_dev_r = alloc_f32(static_cast<size_t>(text_len * cfg_.text_dim)); if (!ctx_dev_r.ok()) return ctx_dev_r.status();
    float* residual_work = nullptr;
    if (tea_cache) {
        auto r = alloc_f32(image_elements);
        if (!r.ok()) return r.status();
        residual_work = r.value();
    }
    void* flash_packed = nullptr;
    float* flash_maxima = nullptr;
    if (flash_attention_ && S >= 512) {
        const auto flash_mark = arena.scratch_mark();
        auto packed = alloc_void(static_cast<size_t>((S + 2 * S_kv) * D) * sizeof(uint16_t));
        auto maxima = alloc_f32(static_cast<size_t>(3 * cfg_.num_heads));
        if (packed.ok() && maxima.ok()) {
            flash_packed = packed.value();
            flash_maxima = maxima.value();
        } else {
            arena.reset_scratch(flash_mark);
        }
    }
    const bool use_flash_attention = flash_packed != nullptr;
    const int64_t HD = cfg_.head_dim;
    const int64_t B_q = S_kv > 16384 ? 256 : 512;
    float* legacy_scales = nullptr;
    void* legacy_k = nullptr;
    void* legacy_v = nullptr;
    void* legacy_q = nullptr;
    float* legacy_scores = nullptr;
    void* legacy_probs = nullptr;
    float* legacy_out = nullptr;
    if (!use_flash_attention && S_kv >= 1024) {
        auto scales = alloc_f32(3);
        auto k_buf = alloc_void(static_cast<size_t>(S_kv * HD) * sizeof(uint16_t));
        auto v_buf = alloc_void(static_cast<size_t>(S_kv * HD) * sizeof(uint16_t));
        auto q_buf = alloc_void(static_cast<size_t>(B_q * HD) * sizeof(uint16_t));
        auto scores = alloc_f32(static_cast<size_t>(B_q * S_kv));
        auto probs = alloc_void(static_cast<size_t>(B_q * S_kv) * sizeof(uint16_t));
        auto out = alloc_f32(static_cast<size_t>(B_q * HD));
        if (!scales.ok() || !k_buf.ok() || !v_buf.ok() || !q_buf.ok() || !scores.ok() || !probs.ok() || !out.ok()) {
            return Status::Error(ErrorCode::OutOfMemory, "DiT chunked attention OOM");
        }
        legacy_scales = scales.value();
        legacy_k = k_buf.value();
        legacy_v = v_buf.value();
        legacy_q = q_buf.value();
        legacy_scores = scores.value();
        legacy_probs = probs.value();
        legacy_out = out.value();
    }

    float* proj_buf = nullptr;
    float* ffn_act = nullptr;
    auto allocate_chunk = [&](int64_t chunk) -> Status {
        auto act = alloc_void(static_cast<size_t>(chunk) * 16384ULL * sizeof(uint16_t));
        if (!act.ok()) return act.status();
        sc.act_f16 = act.value();
        auto scales = alloc_f32(static_cast<size_t>(chunk));
        if (!scales.ok()) return scales.status();
        sc.row_scales = scales.value();
        if (lora_bypass_count_ > 0) {
            auto tmp = alloc_f32(static_cast<size_t>(chunk) * max_lora_rank_);
            if (!tmp.ok()) return tmp.status();
            auto delta = alloc_f32(static_cast<size_t>(chunk) * max_lora_out_);
            if (!delta.ok()) return delta.status();
            sc.lora_tmp_f32 = tmp.value();
            sc.lora_delta_f32 = delta.value();
        }
        // The QKV projection is consumed before the FFN writes its projection on the same stream.
        const int64_t work_rows = std::max(chunk, text_len);
        auto projection = alloc_f32(static_cast<size_t>(work_rows * std::max(3 * D, 2 * F)));
        if (!projection.ok()) return projection.status();
        proj_buf = projection.value();
        const int64_t ffn_rows = options_.fuse_situ && lora_bypass_count_ == 0 ? text_len : work_rows;
        auto activation = alloc_f32(static_cast<size_t>(ffn_rows * F));
        if (!activation.ok()) return activation.status();
        ffn_act = activation.value();
        sc.linear_chunk = chunk;
        return Status::Ok();
    };

    // Try smaller tiles before enqueuing GPU work. Rewind each rejected layout.
    constexpr int64_t min_chunk = 256;
    const auto chunk_mark = arena.scratch_mark();
    int64_t chunk_S = std::min(S, kMaxLinearChunk);
    for (;;) {
        auto status = allocate_chunk(chunk_S);
        if (status.ok()) break;
        if (status.code() != ErrorCode::OutOfMemory || chunk_S <= min_chunk) return status;
        arena.reset_scratch(chunk_mark);
        chunk_S = std::max(min_chunk, chunk_S / 2);
    }

    const bool graph_eligible = !io_on_device && !stream && graph_stream_ && &arena == graph_arena_ &&
                                !has_ref_kv && !has_ref_no_kv;
    GraphEntry* graph = nullptr;
    bool warm = false;
    if (graph_eligible) {
        stream = graph_stream_;
        GraphKey key{H_lat, W_lat, text_len, scratch_mark, arena.persistent_mark(), tea_cache != nullptr, skip_layers};
        std::sort(key.skip_layers.begin(), key.skip_layers.end());
        auto found = std::find_if(graphs_.begin(), graphs_.end(), [&](const GraphEntry& entry) { return entry.key == key; });
        if (found == graphs_.end()) {
            if (graphs_.size() == 4) graphs_.pop_back();
            graphs_.emplace_front(std::move(key));
            warm = true;
        } else {
            graphs_.splice(graphs_.begin(), graphs_, found);
        }
        graph = &graphs_.front();
    }

    float* x = x_r.value();
    float* y = y_r.value();
    float* qkv = proj_buf;
    float* q = q_r.value();
    float* k = k_r.value();
    float* v = v_r.value();
    float* k_main = k + ref_kv_len * D;
    float* v_main = v + ref_kv_len * D;
    float* attn_out = attn_out_r.value();
    float* ffn_buf = proj_buf;
    float* ffn_gate = ffn_gate_r.value();
    float* pos_ids = pos_ids_r.value();
    float* t_emb = t_emb_r.value();
    float* vec = vec_r.value();
    float* mod = mod_r.value();
    float* head_mod = head_mod_r.value();

    // Prepare host->device inputs
    std::vector<float> h_pos_ids;
    build_moss_4d_pos_ids(
        H_lat, W_lat, text_len, h_pos_ids,
        has_ref_no_kv ? ref_latents_no_kv : nullptr,
        EditFormat::AiToolkitNoKvCache);
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(pos_ids, h_pos_ids.data(), h_pos_ids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    std::vector<float> h_t_emb;
    build_timestep_embedding_256(sigma, h_t_emb);
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(t_emb, h_t_emb.data(), h_t_emb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    if (has_ref_no_kv) {
        std::vector<float> h_t_emb0;
        build_timestep_embedding_256(0.0f, h_t_emb0);
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(t_emb_t0, h_t_emb0.data(), h_t_emb0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    const float* lat_nchw_dev = latent_nchw;
    const float* ctx_dev = context_f32;
    if (!io_on_device) {
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(lat_nchw_r.value(), latent_nchw, static_cast<size_t>(C * img_len) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(ctx_dev_r.value(), context_f32, static_cast<size_t>(text_len * cfg_.text_dim) * sizeof(float), cudaMemcpyHostToDevice, stream));
        lat_nchw_dev = lat_nchw_r.value();
        ctx_dev = ctx_dev_r.value();
    }

    auto enqueue_time = [&]() -> Status {
        // Time embedding & shared modulations
        CMOSS_RETURN_IF_ERROR(run_linear(time_in_, t_emb, vec, 1, sc, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::silu_inplace_f32(vec, static_cast<size_t>(D), stream));
        CMOSS_RETURN_IF_ERROR(run_linear(time_out_, vec, y, 1, sc, stream));
        CMOSS_RETURN_IF_ERROR(run_linear(shared_mod_, y, mod, 1, sc, stream));
        CMOSS_RETURN_IF_ERROR(run_linear(head_mod_, y, head_mod, 1, sc, stream));

        if (has_ref_no_kv) {
            CMOSS_RETURN_IF_ERROR(run_linear(time_in_, t_emb_t0, vec, 1, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::silu_inplace_f32(vec, static_cast<size_t>(D), stream));
            CMOSS_RETURN_IF_ERROR(run_linear(time_out_, vec, y, 1, sc, stream));
            CMOSS_RETURN_IF_ERROR(run_linear(shared_mod_, y, mod_t0, 1, sc, stream));
        }
        return Status::Ok();
    };

    auto enqueue_image = [&]() -> Status {
        CMOSS_RETURN_IF_ERROR(cuda_ops::nchw_to_nhwc_f32(lat_nchw_dev, lat_nhwc_r.value(), C, H_lat, W_lat, stream));
        return run_linear(video_embedder_, lat_nhwc_r.value(), x, img_len, sc, stream);
    };

    auto enqueue_transformer = [&]() -> Status {
        if (rope) CMOSS_RETURN_IF_ERROR(cuda_ops::dit_build_rope_4d_f32(pos_ids, rope, S, cfg_.rope_theta, stream));
        const float* shift1 = mod + 0 * D;
        const float* scale1 = mod + 1 * D;
        const float* gate1  = mod + 2 * D;
        const float* shift2 = mod + 3 * D;
        const float* scale2 = mod + 4 * D;
        const float* gate2  = mod + 5 * D;

        // TextEmbedder: writes into x[img_len .. S_main - 1]
        float* txt = x + img_len * D;
        CMOSS_RETURN_IF_ERROR(run_linear(text_proj_, ctx_dev, txt, text_len, sc, stream));
        const float* txt_pos_ids = pos_ids + img_len * 4;
        for (int bi = 0; bi < 2; ++bi) {
            const auto& tb = text_blocks_[bi];
            CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                txt, tb.norm1.data, nullptr, nullptr, y, text_len, D, cfg_.rms_norm_eps, stream, tb.norm1.dtype));
            CMOSS_RETURN_IF_ERROR(run_linear(tb.qkv, y, qkv, text_len, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_qk_norm_rope_4d_f32(
                qkv, nullptr, nullptr, nullptr, q, k_main, v_main,
                tb.q_norm.data, tb.k_norm.data, txt_pos_ids, text_len, cfg_.num_heads, cfg_.head_dim,
                cfg_.rope_theta, cfg_.rms_norm_eps, stream, rope ? rope + img_len * 128 : nullptr, tb.q_norm.dtype, tb.k_norm.dtype));
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_bidirectional_flash_attn_f32(
                q, k_main, v_main, attn_out, text_len, text_len, cfg_.num_heads, cfg_.head_dim, stream));
            CMOSS_RETURN_IF_ERROR(run_linear(tb.proj, attn_out, y, text_len, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::add_scaled_f32(txt, y, 1.0f, static_cast<size_t>(text_len * D), stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                txt, tb.norm2.data, nullptr, nullptr, y, text_len, D, cfg_.rms_norm_eps, stream, tb.norm2.dtype));
            CMOSS_RETURN_IF_ERROR(run_linear(tb.ffn_up, y, ffn_buf, text_len, sc, stream));
            CMOSS_RETURN_IF_ERROR(run_linear(tb.ffn_gate, y, ffn_gate, text_len, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_situ_f32(ffn_buf, ffn_gate, ffn_act, text_len, F, false, stream));
            CMOSS_RETURN_IF_ERROR(run_linear(tb.ffn_down, ffn_act, y, text_len, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::add_scaled_f32(txt, y, 1.0f, static_cast<size_t>(text_len * D), stream));
        }

        if (!tea_cache) CMOSS_RETURN_IF_ERROR(enqueue_image());

        // Optional non-KV reference latents: write into x[S_main .. S - 1]
        if (has_ref_no_kv) {
            int64_t r_off = S_main;
            for (const auto& r : *ref_latents_no_kv) {
                const int64_t r_hw = r.H_lat * r.W_lat;
                CMOSS_CHECK_CUDA(cudaMemcpyAsync(
                    lat_nchw_r.value(), r.nchw.data(),
                    static_cast<size_t>(C * r_hw) * sizeof(float), cudaMemcpyHostToDevice, stream));
                CMOSS_RETURN_IF_ERROR(cuda_ops::nchw_to_nhwc_f32(lat_nchw_r.value(), lat_nhwc_r.value(), C, r.H_lat, r.W_lat, stream));
                CMOSS_RETURN_IF_ERROR(run_linear(video_embedder_, lat_nhwc_r.value(), x + r_off * D, r_hw, sc, stream));
                r_off += r_hw;
            }
        }

        // 42 Single-Stream Blocks
        for (int i = 0; i < cfg_.num_layers; ++i) {
            if (cancel_flag && !graph && i % kLayersPerCancelCheckpoint == 0) {
                CMOSS_RETURN_IF_ERROR(wait_for_dit_checkpoint(cancel_flag, stream));
            }
            if (skip_set.count(i)) continue;
            const BlockWeights& bw = blocks_[static_cast<size_t>(i)];

            auto run_norm1_chunk = [&](int64_t off, int64_t cur, const float* sh1, const float* sc1) -> Status {
                CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                    x + off * D, bw.norm1.data, sh1, sc1, y + off * D, cur, D, cfg_.rms_norm_eps, stream, bw.norm1.dtype));
                if (fused_qkv_) {
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.qkv, y + off * D, qkv, cur, sc, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::dit_qk_norm_rope_4d_f32(
                        qkv, nullptr, nullptr, nullptr, q + off * D, k_main + off * D, v_main + off * D,
                        bw.q_norm.data, bw.k_norm.data, pos_ids + off * 4, cur, cfg_.num_heads, cfg_.head_dim,
                        cfg_.rope_theta, cfg_.rms_norm_eps, stream, rope ? rope + off * 128 : nullptr, bw.q_norm.dtype, bw.k_norm.dtype));
                } else {
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.q, y + off * D, qkv, cur, sc, stream));
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.k, y + off * D, qkv + cur * D, cur, sc, stream));
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.v, y + off * D, qkv + 2 * cur * D, cur, sc, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::dit_qk_norm_rope_4d_f32(
                        nullptr, qkv, qkv + cur * D, qkv + 2 * cur * D, q + off * D, k_main + off * D, v_main + off * D,
                        bw.q_norm.data, bw.k_norm.data, pos_ids + off * 4, cur, cfg_.num_heads, cfg_.head_dim,
                        cfg_.rope_theta, cfg_.rms_norm_eps, stream, rope ? rope + off * 128 : nullptr, bw.q_norm.dtype, bw.k_norm.dtype));
                }
                return Status::Ok();
            };

            for (int64_t off = 0; off < S_main; off += chunk_S) {
                const int64_t cur = std::min(chunk_S, S_main - off);
                CMOSS_RETURN_IF_ERROR(run_norm1_chunk(off, cur, shift1, scale1));
            }
            if (has_ref_no_kv) {
                const float* ref_sh1 = mod_t0 + 0 * D;
                const float* ref_sc1 = mod_t0 + 1 * D;
                for (int64_t off = S_main; off < S; off += chunk_S) {
                    const int64_t cur = std::min(chunk_S, S - off);
                    CMOSS_RETURN_IF_ERROR(run_norm1_chunk(off, cur, ref_sh1, ref_sc1));
                }
            }

            if (has_ref_kv) {
                const size_t kv_elems = static_cast<size_t>(ref_kv_len * D);
                if (ref_kv->on_gpu) {
                    CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(ref_kv->k_gpu[static_cast<size_t>(i)], k, kv_elems, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(ref_kv->v_gpu[static_cast<size_t>(i)], v, kv_elems, stream));
                } else {
                    const size_t kv_bytes = kv_elems * sizeof(uint16_t);
                    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
                        kv_host_tmp_f16, ref_kv->k_host[static_cast<size_t>(i)].data(), kv_bytes, cudaMemcpyHostToDevice, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(kv_host_tmp_f16, k, kv_elems, stream));
                    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
                        kv_host_tmp_f16, ref_kv->v_host[static_cast<size_t>(i)].data(), kv_bytes, cudaMemcpyHostToDevice, stream));
                    CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(kv_host_tmp_f16, v, kv_elems, stream));
                }
            }

            {
                ScopedNvtxRange attention_range("DiT joint attention");
                if (use_flash_attention) {
                    CMOSS_RETURN_IF_ERROR(flash_attention_(
                        q, k, v, attn_out, flash_packed, flash_maxima,
                        static_cast<int>(S), static_cast<int>(S_kv), cfg_.num_heads, stream));
                } else if (S_kv < 1024) {
                    CMOSS_RETURN_IF_ERROR(cuda_ops::dit_bidirectional_flash_attn_f32(
                        q, k, v, attn_out, S, S_kv, cfg_.num_heads, cfg_.head_dim, stream));
                } else {
                    float* d_q_max = legacy_scales + 0;
                    float* d_k_max = legacy_scales + 1;
                    float* d_v_max = legacy_scales + 2;
                    const float base_scale = 1.0f / std::sqrt(static_cast<float>(HD));

                    for (int h = 0; h < cfg_.num_heads; ++h) {
                        const int64_t h_off = static_cast<int64_t>(h) * HD;
                        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(q, d_q_max, S, D, h_off, HD, stream));
                        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(k, d_k_max, S_kv, D, h_off, HD, stream));
                        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(v, d_v_max, S_kv, D, h_off, HD, stream));
                        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(k, legacy_k, d_k_max, S_kv, D, h_off, HD, stream));
                        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(v, legacy_v, d_v_max, S_kv, D, h_off, HD, stream));

                        for (int64_t q_off = 0; q_off < S; q_off += B_q) {
                            const int64_t cur_q = std::min(B_q, S - q_off);
                            CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(
                                q + q_off * D, legacy_q, d_q_max, cur_q, D, h_off, HD, stream));
                            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                                legacy_q, legacy_k, legacy_scores, cur_q, S_kv, HD,
                                stream));
                            CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_scale_to_f16(
                                legacy_scores, legacy_probs, cur_q, S_kv, base_scale, d_q_max, d_k_max, stream));
                            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f16_to_f32(
                                legacy_probs, false, legacy_v, false, legacy_out, cur_q, HD, S_kv,
                                stream));
                            CMOSS_RETURN_IF_ERROR(cuda_ops::scatter_head_f32_scaled(
                                legacy_out, attn_out + q_off * D, d_v_max, cur_q, D, h_off, HD, stream));
                        }
                    }
                }

            }
            CMOSS_RETURN_IF_ERROR(run_linear(bw.o, attn_out, y, S, sc, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::gated_residual_add_f32(x, y, gate1, nullptr, S_main, D, stream));
            if (has_ref_no_kv) {
                CMOSS_RETURN_IF_ERROR(cuda_ops::gated_residual_add_f32(
                    x + S_main * D, y + S_main * D, mod_t0 + 2 * D, nullptr, ref_len_no_kv, D, stream));
            }

            auto run_ffn_chunk = [&](int64_t off, int64_t cur, const float* sh2, const float* sc2, const float* gt2) -> Status {
                CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
                    x + off * D, bw.norm2.data, sh2, sc2, y + off * D, cur, D, cfg_.rms_norm_eps, stream, bw.norm2.dtype));
                CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_up_gate, y + off * D, ffn_buf, cur, sc, stream));
                if (options_.fuse_situ && bw.ffn_down.bypass_loras.empty()) {
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_down, ffn_buf, y + off * D, cur, sc, stream, true));
                } else {
                    CMOSS_RETURN_IF_ERROR(cuda_ops::dit_situ_f32(ffn_buf, nullptr, ffn_act, cur, F, true, stream));
                    CMOSS_RETURN_IF_ERROR(run_linear(bw.ffn_down, ffn_act, y + off * D, cur, sc, stream));
                }
                return cuda_ops::gated_residual_add_f32(x + off * D, y + off * D, gt2, nullptr, cur, D, stream);
            };

            for (int64_t off = 0; off < S_main; off += chunk_S) {
                const int64_t cur = std::min(chunk_S, S_main - off);
                CMOSS_RETURN_IF_ERROR(run_ffn_chunk(off, cur, shift2, scale2, gate2));
            }
            if (has_ref_no_kv) {
                const float* ref_sh2 = mod_t0 + 3 * D;
                const float* ref_sc2 = mod_t0 + 4 * D;
                const float* ref_gt2 = mod_t0 + 5 * D;
                for (int64_t off = S_main; off < S; off += chunk_S) {
                    const int64_t cur = std::min(chunk_S, S - off);
                    CMOSS_RETURN_IF_ERROR(run_ffn_chunk(off, cur, ref_sh2, ref_sc2, ref_gt2));
                }
            }
        }

        return Status::Ok();
    };

    auto enqueue_head = [&]() -> Status {
        CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
            x, final_norm_video_.data, head_mod, head_mod + D, y, img_len, D,
            cfg_.rms_norm_eps, stream, final_norm_video_.dtype));
        CMOSS_RETURN_IF_ERROR(run_linear(final_linear_video_, y, lat_nhwc_r.value(), img_len, sc, stream));

        return cuda_ops::nhwc_to_nchw_f32(
            lat_nhwc_r.value(), io_on_device ? out_velocity_nchw : lat_nchw_r.value(), C, H_lat, W_lat, stream);
    };

    // The cached path captures the expensive transformer alone. The current
    // modulation, image projection and output head still run on every step.
    auto enqueue_model = [&]() -> Status {
        if (!tea_cache) CMOSS_RETURN_IF_ERROR(enqueue_time());
        CMOSS_RETURN_IF_ERROR(enqueue_transformer());
        return tea_cache ? Status::Ok() : enqueue_head();
    };

    bool reuse = false;
    bool measure_residual = false;
    float input_distance = 0.0f;
    TeaCacheL1Partials partials;
    if (tea_cache) {
        CMOSS_RETURN_IF_ERROR(enqueue_time());
        CMOSS_RETURN_IF_ERROR(enqueue_image());
        size_t layer = 0;
        while (layer + 1 < blocks_.size() && skip_set.count(static_cast<int>(layer))) ++layer;
        const auto& norm = blocks_[layer].norm1;
        CMOSS_RETURN_IF_ERROR(cuda_ops::modulated_rmsnorm_f32(
            x, norm.data, mod, mod + D, y, img_len, D, cfg_.rms_norm_eps, stream, norm.dtype));

        ++tea_cache->evaluations;
        const size_t bytes = image_elements * sizeof(float);
        if (tea_cache->valid) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_tea_cache_l1_f32(y, tea_cache->previous_input, q, image_elements, stream));
            CMOSS_CHECK_CUDA(cudaMemcpyAsync(partials.data(), q, sizeof(partials), cudaMemcpyDeviceToHost, stream));
            CMOSS_RETURN_IF_ERROR(wait_for_dit_checkpoint(cancel_flag, stream));
            input_distance = tea_cache_relative_l1(partials);
            const float scale = std::max(0.1f, tea_cache->distance_scale);
            tea_cache->accumulated_distance += input_distance * scale;
            reuse = !force_refresh && tea_cache->distance_scale > 0.0f &&
                tea_cache->accumulated_distance < kTeaCacheThreshold &&
                tea_cache->consecutive_hits < kTeaCacheMaxConsecutiveHits;
            measure_residual = !reuse && tea_cache->consecutive_hits == 0 &&
                std::isfinite(input_distance) && input_distance > 1e-6f;
        } else {
            CMOSS_CHECK_CUDA(cudaMemcpyAsync(tea_cache->previous_input, y, bytes, cudaMemcpyDeviceToDevice, stream));
        }

        if (reuse) {
            ++tea_cache->hits;
            ++tea_cache->consecutive_hits;
            CMOSS_RETURN_IF_ERROR(cuda_ops::add_scaled_f32(x, tea_cache->residual, 1.0f, image_elements, stream));
        } else {
            tea_cache->accumulated_distance = 0.0f;
            tea_cache->consecutive_hits = 0;
            CMOSS_CHECK_CUDA(cudaMemcpyAsync(residual_work, x, bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }

    auto run_model = [&]() -> Status {
        const bool replay = graph && graph->exec;
        if (graph && !graph->exec && !warm && !graph->capture_failed) {
            ScopedNvtxRange capture_range("DiT graph capture");
            cudaError_t error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            Status enqueue_status;
            if (error == cudaSuccess) {
                enqueue_status = enqueue_model();
                cudaGraph_t captured = nullptr;
                error = cudaStreamEndCapture(stream, &captured);
                if (error == cudaSuccess && enqueue_status.ok()) {
                    error = cudaGraphInstantiate(&graph->exec, captured, 0);
                }
                if (captured) (void)cudaGraphDestroy(captured);
            }
            if (!graph->exec) {
                graph->capture_failed = true;
                (void)cudaGetLastError();
                CMOSS_LOG_WARN("DiT GPU graph capture fell back to eager: ",
                    enqueue_status.ok() ? cudaGetErrorString(error) : enqueue_status.to_string());
            }
        }
        if (graph && graph->exec) {
            ScopedNvtxRange launch_range("DiT graph launch");
            CMOSS_CHECK_CUDA(cudaGraphLaunch(graph->exec, stream));
            if (replay) ++graph_replays_;
        } else {
            CMOSS_RETURN_IF_ERROR(enqueue_model());
        }
        return Status::Ok();
    };

    if (!reuse) CMOSS_RETURN_IF_ERROR(run_model());
    if (tea_cache) {
        if (!reuse) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::dit_tea_cache_residual_f32(residual_work, x, image_elements, stream));
            if (measure_residual) {
                CMOSS_RETURN_IF_ERROR(cuda_ops::dit_tea_cache_l1_f32(
                    residual_work, tea_cache->residual, q, image_elements, stream));
                CMOSS_CHECK_CUDA(cudaMemcpyAsync(partials.data(), q, sizeof(partials), cudaMemcpyDeviceToHost, stream));
            } else {
                CMOSS_CHECK_CUDA(cudaMemcpyAsync(tea_cache->residual, residual_work, image_elements * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
            }
            tea_cache->valid = true;
        }
        CMOSS_RETURN_IF_ERROR(enqueue_head());
    }
    if (!io_on_device) {
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(
            out_velocity_nchw, lat_nchw_r.value(),
            static_cast<size_t>(C * img_len) * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
        CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
        CMOSS_RETURN_IF_ERROR(check_dit_cancel(cancel_flag));
    }

    if (measure_residual) {
        // Fit a zero-intercept linear rescaling from consecutive full evaluations.
        // Update online so the fit follows the model, LoRA and conditioning branch.
        const float ratio = tea_cache_relative_l1(partials) / input_distance;
        if (std::isfinite(ratio)) {
            const float scale = std::clamp(ratio, 0.1f, 8.0f);
            tea_cache->distance_scale = tea_cache->distance_scale > 0.0f
                ? 0.75f * tea_cache->distance_scale + 0.25f * scale : scale;
        }
    }

    return Status::Ok();
}

} // namespace cmoss
