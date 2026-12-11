#include "cmoss/models/qwen35_encoder.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/core/profiler.hpp"
#include "cmoss/ops/dit_ops.hpp"
#include "cmoss/ops/qwen35_ops.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>

namespace cmoss {

namespace {

Status upload_chunked_to_gpu(
    const uint8_t* host_src,
    size_t total_bytes,
    void* gpu_dst,
    PinnedStagingPool& staging,
    cudaStream_t stream) {
    if (total_bytes == 0) return Status::Ok();

    const size_t chunk_cap = staging.capacity_bytes();
    size_t offset = 0;
    while (offset < total_bytes) {
        const size_t chunk = std::min(total_bytes - offset, chunk_cap);
        staging.reset();
        auto stg_res = staging.acquire(chunk, 256);
        if (!stg_res.ok()) return stg_res.status();

        std::memcpy(stg_res.value(), host_src + offset, chunk);
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(
            static_cast<uint8_t*>(gpu_dst) + offset,
            stg_res.value(),
            chunk,
            cudaMemcpyHostToDevice,
            stream));
        // Synchronize before reusing the staging buffer on next chunk or next tensor.
        CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
        offset += chunk;
    }
    return Status::Ok();
}

Result<void*> upload_tensor(
    const SafetensorsReader& reader, const TensorDesc& desc, VramArena& arena,
    PinnedStagingPool& staging, size_t& loaded_bytes, size_t& loaded_count, cudaStream_t stream) {
    const size_t bytes = static_cast<size_t>(desc.byte_size);
    auto dst = arena.allocate_persistent(bytes, 256);
    if (!dst.ok()) return dst.status();
    CMOSS_RETURN_IF_ERROR(upload_chunked_to_gpu(reader.tensor_data(desc), bytes, dst.value(), staging, stream));
    loaded_bytes += bytes;
    ++loaded_count;
    return dst.value();
}

Result<ComfyQuantMeta> read_convrot_meta(const SafetensorsReader& reader, const std::string& prefix, int64_t width) {
    const std::string name = prefix + ".comfy_quant";
    auto bytes = reader.tensor_as_string(name);
    if (!bytes.ok()) return bytes.status();
    auto meta = parse_comfy_quant_json(bytes.value());
    if (!meta.ok()) return Status::Error(meta.status().code(), name + ": " + meta.status().message());
    if (!meta.value().convrot || meta.value().convrot_groupsize != 256 || width % 256 != 0) {
        return Status::Error(ErrorCode::ParseError, "Expected 256-element ConvRot groups for " + prefix);
    }
    return meta;
}

Result<const void*> upload_as_f16(
    const SafetensorsReader& reader,
    const std::string& name,
    const std::vector<int64_t>& expected_shape,
    VramArena& arena,
    PinnedStagingPool& staging,
    size_t& loaded_bytes,
    size_t& loaded_count,
    cudaStream_t stream) {
    const TensorDesc* desc = reader.find(name);
    if (!desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing tensor in Qwen3.5 checkpoint: " + name);
    }
    if (desc->shape != expected_shape) {
        std::ostringstream oss;
        oss << "Shape mismatch for '" << name << "': got " << desc->shape_str();
        return Status::Error(ErrorCode::ParseError, oss.str());
    }
    if (desc->dtype != DType::F16 && desc->dtype != DType::BF16) {
        return Status::Error(ErrorCode::ParseError, "Expected F16/BF16 for '" + name + "', got " + dtype_name(desc->dtype));
    }

    auto dst_res = upload_tensor(reader, *desc, arena, staging, loaded_bytes, loaded_count, stream);
    if (!dst_res.ok()) return dst_res.status();
    if (desc->dtype == DType::BF16) {
        void* dst = dst_res.value();
        CMOSS_RETURN_IF_ERROR(cuda_ops::bf16_to_f16_scaled(
            dst, dst, 1.0f, static_cast<size_t>(desc->numel()), stream));
        CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    return static_cast<const void*>(dst_res.value());
}

Result<const float*> upload_as_f32(
    const SafetensorsReader& reader,
    const std::string& name,
    const std::vector<int64_t>& expected_shape,
    VramArena& arena,
    PinnedStagingPool& staging,
    size_t& loaded_bytes,
    size_t& loaded_count,
    cudaStream_t stream) {
    const TensorDesc* desc = reader.find(name);
    if (!desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing tensor in Qwen3.5 checkpoint: " + name);
    }
    if (desc->shape != expected_shape) {
        std::ostringstream oss;
        oss << "Shape mismatch for '" << name << "': got " << desc->shape_str();
        return Status::Error(ErrorCode::ParseError, oss.str());
    }

    const size_t numel = static_cast<size_t>(desc->numel());
    const size_t dst_bytes = numel * sizeof(float);
    auto dst_res = arena.allocate_persistent(dst_bytes, 256);
    if (!dst_res.ok()) return dst_res.status();
    float* dst = static_cast<float*>(dst_res.value());

    if (desc->dtype == DType::F32) {
        CMOSS_RETURN_IF_ERROR(upload_chunked_to_gpu(reader.tensor_data(*desc), dst_bytes, dst, staging, stream));
    } else if (desc->dtype == DType::F16 || desc->dtype == DType::BF16) {
        VramArena::ScopedScratch scratch(arena);
        const size_t src_bytes = static_cast<size_t>(desc->byte_size);
        auto tmp_res = arena.allocate_scratch(src_bytes, 256);
        if (!tmp_res.ok()) return tmp_res.status();
        CMOSS_RETURN_IF_ERROR(upload_chunked_to_gpu(reader.tensor_data(*desc), src_bytes, tmp_res.value(), staging, stream));
        if (desc->dtype == DType::F16) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(tmp_res.value(), dst, numel, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::bf16_to_f32(tmp_res.value(), dst, numel, stream));
        }
        CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    } else {
        return Status::Error(ErrorCode::ParseError, "Unsupported dtype for F32 tensor '" + name + "'");
    }

    loaded_bytes += dst_bytes;
    ++loaded_count;
    return static_cast<const float*>(dst);
}

} // namespace

Status Qwen35Encoder::load(
    const SafetensorsReader& reader,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream,
    const std::string& model_revision,
    const std::atomic<bool>* cancel_flag) {
    ScopedTimer timer;
    auto gemm_res = GemmContext::create();
    if (!gemm_res.ok()) return gemm_res.status();
    gemm_ = std::move(gemm_res).value();

    encoder_id_ = model_revision.empty() ? reader.path() + ":" + std::to_string(reader.file_size()) : model_revision;
    loaded_vram_bytes_ = 0;
    loaded_tensor_count_ = 0;
    max_unpacked_weight_elems_ = 0;
    embed_tokens_host_ = nullptr;
    embed_scales_host_ = nullptr;

    // Keep embed_tokens on host mmap; gather only the L prompt rows per encode call.
    const std::string embedding_prefix = "model.language_model.embed_tokens";
    const TensorDesc* emb = reader.find(embedding_prefix + ".weight");
    if (!emb) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing model.language_model.embed_tokens.weight");
    }
    if (emb->shape != std::vector<int64_t>{cfg_.vocab_size, cfg_.hidden_size}) {
        return Status::Error(ErrorCode::ParseError, "Unexpected embed_tokens shape: " + emb->shape_str());
    }
    if (emb->dtype == DType::I8) {
        auto meta = read_convrot_meta(reader, embedding_prefix, cfg_.hidden_size);
        if (!meta.ok()) return meta.status();
        const auto* scale = reader.find(embedding_prefix + ".weight_scale");
        if (meta.value().format != "int8_tensorwise" || !scale || scale->dtype != DType::F32 ||
            scale->shape != std::vector<int64_t>{cfg_.vocab_size, 1}) {
            return Status::Error(ErrorCode::ParseError, "Invalid INT8 ConvRot embedding format or scales");
        }
        embed_scales_host_ = reader.tensor_data(*scale);
    } else if (emb->dtype != DType::F16 && emb->dtype != DType::BF16) {
        return Status::Error(ErrorCode::ParseError, "Unsupported embed_tokens.weight dtype");
    }
    embed_tokens_dtype_ = emb->dtype;

    {
        auto r = upload_as_f16(
            reader, "model.language_model.norm.weight", {cfg_.hidden_size},
            arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
        if (!r.ok()) return r.status();
        final_norm_ = r.value();
    }

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));

    const int64_t H = cfg_.hidden_size;
    const int64_t I = cfg_.intermediate_size;
    const int64_t conv_dim = cfg_.linear_num_key_heads * cfg_.linear_head_dim * 2 +
                             cfg_.linear_num_value_heads * cfg_.linear_head_dim; // 8192
    const int64_t value_dim = cfg_.linear_num_value_heads * cfg_.linear_head_dim; // 4096
    const int64_t q_inner = cfg_.num_attention_heads * cfg_.head_dim; // 4096
    const int64_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            return Status::Error(ErrorCode::Cancelled, "Text encoder loading cancelled");
        }
        const std::string p = "model.language_model.layers." + std::to_string(i) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(i)];
        lw.is_full_attention = ((i + 1) % 4 == 0);

        auto load16 = [&](const std::string& suffix, const std::vector<int64_t>& shape, const void*& out) -> Status {
            auto r = upload_as_f16(reader, p + suffix, shape, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::Ok();
        };
        auto load32 = [&](const std::string& suffix, const std::vector<int64_t>& shape, const float*& out) -> Status {
            auto r = upload_as_f32(reader, p + suffix, shape, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::Ok();
        };
        auto load_linear = [&](const std::string& suffix, int64_t n, int64_t k, LinearWeight& out) -> Status {
            const std::string prefix = p + suffix;
            const auto* weight = reader.find(prefix + ".weight");
            if (!weight || weight->dtype != DType::I8) {
                return load16(suffix + ".weight", {n, k}, out.data);
            }

            auto meta = read_convrot_meta(reader, prefix, k);
            if (!meta.ok()) return meta.status();
            const bool w4a8 = meta.value().format == "asym_w4a8_int8";
            if ((!w4a8 && meta.value().format != "int8_tensorwise") ||
                (w4a8 && meta.value().group_size != 16) ||
                weight->shape != std::vector<int64_t>{n, w4a8 ? k / 2 : k}) {
                return Status::Error(ErrorCode::ParseError, "Unsupported quantized weight layout for " + prefix);
            }
            auto load_aux = [&](const char* field, DType dtype, const std::vector<int64_t>& shape) -> Result<void*> {
                const std::string name = prefix + field;
                const auto* t = reader.find(name);
                if (!t || t->dtype != dtype || t->shape != shape) {
                    return Status::Error(ErrorCode::ParseError, "Missing or invalid quantization tensor " + name);
                }
                return upload_tensor(reader, *t, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
            };
            auto channel = w4a8 ? load_aux(".weight_s_channel", DType::F32, {n})
                                : load_aux(".weight_scale", DType::F32, {n, 1});
            if (!channel.ok()) return channel.status();
            out.channel_scale = static_cast<const float*>(channel.value());
            if (w4a8) {
                auto group = load_aux(".weight_s_rel", DType::F8_E4M3, {n, k / 16});
                if (!group.ok()) return group.status();
                auto codebook = load_aux(".weight_codebook", DType::F32, {16});
                if (!codebook.ok()) return codebook.status();
                out.group_scale = static_cast<const uint8_t*>(group.value());
                out.codebook = static_cast<const float*>(codebook.value());
            }
            auto data = upload_tensor(reader, *weight, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
            if (!data.ok()) return data.status();
            out.data = data.value();
            max_unpacked_weight_elems_ = std::max(max_unpacked_weight_elems_, static_cast<size_t>(n * k));
            return Status::Ok();
        };

        CMOSS_RETURN_IF_ERROR(load16("input_layernorm.weight", {H}, lw.input_layernorm));
        CMOSS_RETURN_IF_ERROR(load16("post_attention_layernorm.weight", {H}, lw.post_attention_layernorm));
        CMOSS_RETURN_IF_ERROR(load_linear("mlp.gate_proj", I, H, lw.mlp_gate));
        CMOSS_RETURN_IF_ERROR(load_linear("mlp.up_proj", I, H, lw.mlp_up));
        CMOSS_RETURN_IF_ERROR(load_linear("mlp.down_proj", H, I, lw.mlp_down));

        if (lw.is_full_attention) {
            CMOSS_RETURN_IF_ERROR(load_linear("self_attn.q_proj", q_inner * 2, H, lw.self_attn.q_proj));
            CMOSS_RETURN_IF_ERROR(load_linear("self_attn.k_proj", kv_dim, H, lw.self_attn.k_proj));
            CMOSS_RETURN_IF_ERROR(load_linear("self_attn.v_proj", kv_dim, H, lw.self_attn.v_proj));
            CMOSS_RETURN_IF_ERROR(load_linear("self_attn.o_proj", H, q_inner, lw.self_attn.o_proj));
            CMOSS_RETURN_IF_ERROR(load16("self_attn.q_norm.weight", {cfg_.head_dim}, lw.self_attn.q_norm));
            CMOSS_RETURN_IF_ERROR(load16("self_attn.k_norm.weight", {cfg_.head_dim}, lw.self_attn.k_norm));
        } else {
            CMOSS_RETURN_IF_ERROR(load_linear("linear_attn.in_proj_qkv", conv_dim, H, lw.linear_attn.in_proj_qkv));
            CMOSS_RETURN_IF_ERROR(load_linear("linear_attn.in_proj_z", value_dim, H, lw.linear_attn.in_proj_z));
            CMOSS_RETURN_IF_ERROR(load_linear("linear_attn.in_proj_a", cfg_.linear_num_value_heads, H, lw.linear_attn.in_proj_a));
            CMOSS_RETURN_IF_ERROR(load_linear("linear_attn.in_proj_b", cfg_.linear_num_value_heads, H, lw.linear_attn.in_proj_b));
            CMOSS_RETURN_IF_ERROR(load_linear("linear_attn.out_proj", H, value_dim, lw.linear_attn.out_proj));
            CMOSS_RETURN_IF_ERROR(load16("linear_attn.conv1d.weight", {conv_dim, 1, cfg_.conv_kernel_size}, lw.linear_attn.conv1d));
            CMOSS_RETURN_IF_ERROR(load16("linear_attn.dt_bias", {cfg_.linear_num_value_heads}, lw.linear_attn.dt_bias));
            CMOSS_RETURN_IF_ERROR(load32("linear_attn.A_log", {cfg_.linear_num_value_heads}, lw.linear_attn.a_log));
            CMOSS_RETURN_IF_ERROR(load32("linear_attn.norm.weight", {cfg_.linear_head_dim}, lw.linear_attn.norm));
        }
    }

    embed_tokens_host_ = reader.tensor_data(*emb);
    CMOSS_LOG_INFO("Qwen35Encoder loaded ", loaded_tensor_count_, " tensors (",
                   loaded_vram_bytes_ / (1024.0 * 1024.0 * 1024.0), " GiB VRAM) in ",
                   timer.elapsed_ms(), " ms (skipped lm_head/mtp/visual)");
    return Status::Ok();
}

Status Qwen35Encoder::encode_tokens(
    const std::vector<int32_t>& token_ids,
    VramArena& arena,
    PinnedStagingPool& staging,
    std::vector<float>& out_hidden_states,
    cudaStream_t stream) const {
    if (!embed_tokens_host_ || layers_.empty()) {
        return Status::Error(ErrorCode::InternalError, "Qwen35Encoder is not loaded");
    }
    if (token_ids.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "token_ids must not be empty");
    }
    for (int32_t id : token_ids) {
        if (id < 0 || id >= cfg_.vocab_size) {
            return Status::Error(ErrorCode::InvalidArgument, "Token ID out of range: " + std::to_string(id));
        }
    }

    const int64_t L = static_cast<int64_t>(token_ids.size());
    const int64_t H = cfg_.hidden_size;        // 4096
    const int64_t I = cfg_.intermediate_size;  // 12288
    const int64_t conv_dim = 8192;
    const int64_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024
    const int64_t n_v_heads = cfg_.linear_num_value_heads;    // 32

    VramArena::ScopedScratch scratch(arena);
    auto alloc_f32 = [&](int64_t numel) -> Result<float*> {
        auto r = arena.allocate_scratch(static_cast<size_t>(numel) * sizeof(float), 256);
        if (!r.ok()) return r.status();
        return static_cast<float*>(r.value());
    };
    auto alloc_f16 = [&](int64_t numel) -> Result<void*> {
        auto r = arena.allocate_scratch(static_cast<size_t>(numel) * 2ULL, 256);
        if (!r.ok()) return r.status();
        return r.value();
    };

    auto x_f32_r = alloc_f32(L * H); if (!x_f32_r.ok()) return x_f32_r.status();
    auto norm_f16_r = alloc_f16(L * H); if (!norm_f16_r.ok()) return norm_f16_r.status();
    auto row_scales_r = alloc_f32(L); if (!row_scales_r.ok()) return row_scales_r.status();
    auto row_scales2_r = alloc_f32(L); if (!row_scales2_r.ok()) return row_scales2_r.status();

    auto proj_qkv_r = alloc_f32(L * conv_dim); if (!proj_qkv_r.ok()) return proj_qkv_r.status();
    auto mixed_qkv_r = alloc_f32(L * conv_dim); if (!mixed_qkv_r.ok()) return mixed_qkv_r.status();
    auto z_gate_r = alloc_f32(L * H); if (!z_gate_r.ok()) return z_gate_r.status();
    auto q_normed_r = alloc_f32(L * H); if (!q_normed_r.ok()) return q_normed_r.status();
    auto k_buf_r = alloc_f32(L * kv_dim); if (!k_buf_r.ok()) return k_buf_r.status();
    auto k_normed_r = alloc_f32(L * kv_dim); if (!k_normed_r.ok()) return k_normed_r.status();
    auto v_buf_r = alloc_f32(L * kv_dim); if (!v_buf_r.ok()) return v_buf_r.status();

    auto a_r = alloc_f32(L * n_v_heads); if (!a_r.ok()) return a_r.status();
    auto b_r = alloc_f32(L * n_v_heads); if (!b_r.ok()) return b_r.status();
    auto g_r = alloc_f32(L * n_v_heads); if (!g_r.ok()) return g_r.status();
    auto beta_r = alloc_f32(L * n_v_heads); if (!beta_r.ok()) return beta_r.status();

    auto attn_tmp_r = alloc_f32(L * H); if (!attn_tmp_r.ok()) return attn_tmp_r.status();
    auto attn_tmp2_r = alloc_f32(L * H); if (!attn_tmp2_r.ok()) return attn_tmp2_r.status();
    auto proj_in_f16_r = alloc_f16(L * H); if (!proj_in_f16_r.ok()) return proj_in_f16_r.status();
    auto proj_out_r = alloc_f32(L * H); if (!proj_out_r.ok()) return proj_out_r.status();

    auto mlp_gate_r = alloc_f32(L * I); if (!mlp_gate_r.ok()) return mlp_gate_r.status();
    auto mlp_up_r = alloc_f32(L * I); if (!mlp_up_r.ok()) return mlp_up_r.status();
    auto mlp_act_f16_r = alloc_f16(L * I); if (!mlp_act_f16_r.ok()) return mlp_act_f16_r.status();

    float* x_f32 = x_f32_r.value();
    void* norm_f16 = norm_f16_r.value();
    float* row_scales = row_scales_r.value();
    float* row_scales2 = row_scales2_r.value();

    float* proj_qkv_f32 = proj_qkv_r.value();
    float* mixed_qkv_f32 = mixed_qkv_r.value();
    float* z_or_gate_f32 = z_gate_r.value();
    float* q_normed_f32 = q_normed_r.value();
    float* k_buf_f32 = k_buf_r.value();
    float* k_normed_f32 = k_normed_r.value();
    float* v_buf_f32 = v_buf_r.value();

    float* a_f32 = a_r.value();
    float* b_f32 = b_r.value();
    float* g_f32 = g_r.value();
    float* beta_f32 = beta_r.value();

    float* attn_tmp_f32 = attn_tmp_r.value();
    float* attn_tmp2_f32 = attn_tmp2_r.value();
    void* proj_in_f16 = proj_in_f16_r.value();
    float* proj_out_f32 = proj_out_r.value();

    float* mlp_gate_f32 = mlp_gate_r.value();
    float* mlp_up_f32 = mlp_up_r.value();
    void* mlp_act_f16 = mlp_act_f16_r.value();

    void* unpacked_weight = nullptr;
    void* quant_act_f16 = nullptr;
    float* quant_row_scales = nullptr;
    if (max_unpacked_weight_elems_ != 0) {
        auto weight = alloc_f16(max_unpacked_weight_elems_);
        if (!weight.ok()) return weight.status();
        unpacked_weight = weight.value();
        auto act = alloc_f16(L * std::max(H, I));
        if (!act.ok()) return act.status();
        quant_act_f16 = act.value();
        auto scales = alloc_f32(L);
        if (!scales.ok()) return scales.status();
        quant_row_scales = scales.value();
    }

    auto linear = [&](const void* x, const LinearWeight& w, float* y, int64_t n, int64_t k) -> Status {
        if (!w.channel_scale) {
            return gemm_.linear_f16_to_f32(x, w.data, y, L, n, k, stream);
        }

        CMOSS_RETURN_IF_ERROR(cuda_ops::qwen35_quantize_convrot_activation(
            x, quant_act_f16, quant_row_scales, L, k, stream));
        if (w.group_scale) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::qwen35_unpack_w4a8(
                static_cast<const uint8_t*>(w.data), w.group_scale, w.codebook, unpacked_weight, n * k, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::dequant_i8_to_f16_raw(
                static_cast<const int8_t*>(w.data), unpacked_weight, n * k, stream));
        }
        CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(quant_act_f16, unpacked_weight, y, L, n, k, stream));
        return cuda_ops::scale_rows_cols_f32(y, quant_row_scales, w.channel_scale, L, n, stream);
    };

    // Gather embedding rows from host mmap into pinned staging -> GPU
    const size_t row_bytes = static_cast<size_t>(H) * dtype_bits(embed_tokens_dtype_) / 8;
    const size_t token_bytes = static_cast<size_t>(L) * row_bytes;
    const size_t scale_bytes = embed_scales_host_ ? static_cast<size_t>(L) * sizeof(float) : 0;
    staging.reset();
    auto emb_stg = staging.acquire(token_bytes + scale_bytes, 256);
    if (!emb_stg.ok()) return emb_stg.status();
    auto* dst_host = static_cast<uint8_t*>(emb_stg.value());
    for (int64_t t = 0; t < L; ++t) {
        const uint64_t row_idx = static_cast<uint64_t>(token_ids[static_cast<size_t>(t)]);
        std::memcpy(dst_host + static_cast<size_t>(t) * row_bytes,
                    embed_tokens_host_ + row_idx * row_bytes,
                    row_bytes);
        if (embed_scales_host_) {
            std::memcpy(dst_host + token_bytes + static_cast<size_t>(t) * sizeof(float),
                        embed_scales_host_ + row_idx * sizeof(float), sizeof(float));
        }
    }
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(norm_f16, dst_host, token_bytes + scale_bytes, cudaMemcpyHostToDevice, stream));
    if (embed_scales_host_) {
        const auto* rows = static_cast<const int8_t*>(norm_f16);
        const auto* scales = reinterpret_cast<const float*>(rows + token_bytes);
        CMOSS_RETURN_IF_ERROR(cuda_ops::qwen35_dequantize_convrot_embeddings(rows, scales, x_f32, L, H, stream));
    } else if (embed_tokens_dtype_ == DType::BF16) {
        CMOSS_RETURN_IF_ERROR(cuda_ops::bf16_to_f32(norm_f16, x_f32, static_cast<size_t>(L * H), stream));
    } else {
        CMOSS_RETURN_IF_ERROR(cuda_ops::f16_to_f32(norm_f16, x_f32, static_cast<size_t>(L * H), stream));
    }

    for (int layer_idx = 0; layer_idx < cfg_.num_hidden_layers; ++layer_idx) {
        const LayerWeights& lw = layers_[static_cast<size_t>(layer_idx)];

        CMOSS_RETURN_IF_ERROR(cuda_ops::rmsnorm_f32_to_f16_scaled(
            x_f32, lw.input_layernorm, norm_f16, row_scales, L, H, cfg_.rms_norm_eps, true, stream));

        if (lw.is_full_attention) {
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.self_attn.q_proj, proj_qkv_f32, H * 2, H));
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.self_attn.k_proj, k_buf_f32, kv_dim, H));
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.self_attn.v_proj, v_buf_f32, kv_dim, H));

            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(proj_qkv_f32, row_scales, L, H * 2, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(k_buf_f32, row_scales, L, kv_dim, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(v_buf_f32, row_scales, L, kv_dim, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::qwen35_qk_norm_partial_rope_f32(
                proj_qkv_f32, k_buf_f32, q_normed_f32, z_or_gate_f32, k_normed_f32,
                lw.self_attn.q_norm, lw.self_attn.k_norm,
                L, cfg_.num_attention_heads, cfg_.num_kv_heads, cfg_.head_dim,
                cfg_.rotary_dim, cfg_.rope_theta, cfg_.rms_norm_eps, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::qwen35_causal_gqa_gated_attn_f32(
                q_normed_f32, k_normed_f32, v_buf_f32, z_or_gate_f32, attn_tmp_f32,
                L, cfg_.num_attention_heads, cfg_.num_kv_heads, cfg_.head_dim, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(attn_tmp_f32, proj_in_f16, row_scales2, L, H, stream));

            CMOSS_RETURN_IF_ERROR(linear(proj_in_f16, lw.self_attn.o_proj, proj_out_f32, H, H));
            CMOSS_RETURN_IF_ERROR(cuda_ops::residual_add_scaled_f32(x_f32, proj_out_f32, row_scales2, L, H, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.linear_attn.in_proj_qkv, proj_qkv_f32, conv_dim, H));
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.linear_attn.in_proj_z, z_or_gate_f32, H, H));
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.linear_attn.in_proj_a, a_f32, n_v_heads, H));
            CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.linear_attn.in_proj_b, b_f32, n_v_heads, H));

            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(proj_qkv_f32, row_scales, L, conv_dim, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(z_or_gate_f32, row_scales, L, H, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(a_f32, row_scales, L, n_v_heads, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::rescale_rows_f32(b_f32, row_scales, L, n_v_heads, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::deltanet_causal_conv1d_silu_f32(
                proj_qkv_f32, lw.linear_attn.conv1d, mixed_qkv_f32,
                L, static_cast<int>(conv_dim), cfg_.conv_kernel_size, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::deltanet_prep_gates_f32(
                a_f32, b_f32, lw.linear_attn.a_log, lw.linear_attn.dt_bias,
                g_f32, beta_f32, L, static_cast<int>(n_v_heads), stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::deltanet_recurrent_f32(
                mixed_qkv_f32, g_f32, beta_f32, attn_tmp_f32,
                L, cfg_.linear_num_key_heads, cfg_.linear_num_value_heads, cfg_.linear_head_dim, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::deltanet_rmsnorm_gated_f32(
                attn_tmp_f32, z_or_gate_f32, lw.linear_attn.norm, attn_tmp2_f32,
                L, cfg_.linear_num_value_heads, cfg_.linear_head_dim, cfg_.rms_norm_eps, stream));

            CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(attn_tmp2_f32, proj_in_f16, row_scales2, L, H, stream));

            CMOSS_RETURN_IF_ERROR(linear(proj_in_f16, lw.linear_attn.out_proj, proj_out_f32, H, H));
            CMOSS_RETURN_IF_ERROR(cuda_ops::residual_add_scaled_f32(x_f32, proj_out_f32, row_scales2, L, H, stream));
        }

        // MLP (SwiGLU)
        CMOSS_RETURN_IF_ERROR(cuda_ops::rmsnorm_f32_to_f16_scaled(
            x_f32, lw.post_attention_layernorm, norm_f16, row_scales, L, H, cfg_.rms_norm_eps, true, stream));
        CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.mlp_gate, mlp_gate_f32, I, H));
        CMOSS_RETURN_IF_ERROR(linear(norm_f16, lw.mlp_up, mlp_up_f32, I, H));
        CMOSS_RETURN_IF_ERROR(cuda_ops::swiglu_f32_to_f16_scaled(
            mlp_gate_f32, mlp_up_f32, row_scales, mlp_act_f16, row_scales2, L, I, stream));
        CMOSS_RETURN_IF_ERROR(linear(mlp_act_f16, lw.mlp_down, proj_out_f32, H, I));
        CMOSS_RETURN_IF_ERROR(cuda_ops::residual_add_scaled_f32(x_f32, proj_out_f32, row_scales2, L, H, stream));
    }

    // Final norm
    CMOSS_RETURN_IF_ERROR(cuda_ops::rmsnorm_f32_to_f32(
        x_f32, final_norm_, proj_out_f32, L, H, cfg_.rms_norm_eps, true, stream));

    out_hidden_states.resize(static_cast<size_t>(L * H));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        out_hidden_states.data(),
        proj_out_f32,
        out_hidden_states.size() * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream));
    CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    return Status::Ok();
}

Status Qwen35Encoder::encode_prompt_cached(
    const Qwen35Tokenizer& tokenizer,
    PromptEmbeddingCache& cache,
    const std::string& prompt,
    VramArena& arena,
    PinnedStagingPool& staging,
    CachedEmbedding& out_embedding,
    bool& out_cache_hit,
    cudaStream_t stream) const {
    const std::string templated = tokenizer.apply_moss_template(prompt);
    const std::string key = PromptEmbeddingCache::make_key(encoder_id_, templated);
    if (cache.get(key, out_embedding)) {
        out_cache_hit = true;
        return Status::Ok();
    }
    out_cache_hit = false;

    auto ids_res = tokenizer.encode_raw(templated);
    if (!ids_res.ok()) return ids_res.status();

    CachedEmbedding val;
    val.seq_len = static_cast<int64_t>(ids_res.value().size());
    val.hidden_size = cfg_.hidden_size;
    CMOSS_RETURN_IF_ERROR(encode_tokens(ids_res.value(), arena, staging, val.data, stream));

    cache.put(key, val);
    out_embedding = std::move(val);
    return Status::Ok();
}

} // namespace cmoss
