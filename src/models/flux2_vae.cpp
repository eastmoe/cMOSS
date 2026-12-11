#include "cmoss/models/flux2_vae.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/core/profiler.hpp"
#include "cmoss/ops/dit_ops.hpp"
#include "cmoss/ops/qwen35_ops.hpp"
#include "cmoss/ops/vae_ops.hpp"

#include "cmoss/core/gpu_fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cmoss {

namespace {

constexpr size_t kVaeConvStripMaxBytes = 128ULL * 1024 * 1024;
constexpr int64_t kVaeConv1x1ChunkPixels = 65536;
constexpr float kGroupNormEps = 1e-6f;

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

Status read_tensor_f32_host(
    const SafetensorsReader& reader,
    const std::string& name,
    const std::vector<int64_t>& expected_shape,
    std::vector<float>& out) {
    const TensorDesc* desc = reader.find(name);
    if (!desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing VAE tensor: " + name);
    }
    if (!expected_shape.empty() && desc->shape != expected_shape) {
        return Status::Error(ErrorCode::ParseError, "Shape mismatch for '" + name + "': got " + desc->shape_str());
    }
    const size_t n = static_cast<size_t>(desc->numel());
    out.resize(n);
    const uint8_t* raw = reader.tensor_data(*desc);
    if (desc->dtype == DType::F32) {
        std::memcpy(out.data(), raw, n * sizeof(float));
    } else if (desc->dtype == DType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) {
            __half h;
            std::memcpy(&h, &p[i], sizeof(uint16_t));
            out[i] = __half2float(h);
        }
    } else if (desc->dtype == DType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = static_cast<uint32_t>(p[i]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, sizeof(float));
            out[i] = v;
        }
    } else {
        return Status::Error(ErrorCode::ParseError, "Unsupported dtype for VAE tensor: " + name);
    }
    return Status::Ok();
}

Result<const float*> upload_f32_vec(
    const std::vector<float>& vec,
    VramArena& arena,
    PinnedStagingPool& staging,
    size_t& loaded_bytes,
    size_t& loaded_count,
    cudaStream_t stream) {
    const size_t bytes = vec.size() * sizeof(float);
    auto dst = arena.allocate_persistent(bytes, 256);
    if (!dst.ok()) return dst.status();
    CMOSS_RETURN_IF_ERROR(upload_chunked(reinterpret_cast<const uint8_t*>(vec.data()), bytes, dst.value(), staging, stream));
    loaded_bytes += bytes;
    ++loaded_count;
    return static_cast<const float*>(dst.value());
}

std::vector<float> permute_oihw_to_ohwi(
    const std::vector<float>& src,
    int64_t C_out,
    int64_t C_in,
    int64_t kH,
    int64_t kW) {
    std::vector<float> dst(src.size());
    for (int64_t co = 0; co < C_out; ++co) {
        for (int64_t ci = 0; ci < C_in; ++ci) {
            for (int64_t kh = 0; kh < kH; ++kh) {
                for (int64_t kw = 0; kw < kW; ++kw) {
                    const int64_t src_idx = ((co * C_in + ci) * kH + kh) * kW + kw;
                    const int64_t dst_idx = ((co * kH + kh) * kW + kw) * C_in + ci;
                    dst[static_cast<size_t>(dst_idx)] = src[static_cast<size_t>(src_idx)];
                }
            }
        }
    }
    return dst;
}

std::vector<std::pair<int64_t, int64_t>> make_tile_intervals(int64_t total, int64_t tile, int64_t overlap) {
    if (total <= tile) {
        return {{0, total}};
    }
    const int64_t eff_overlap = std::min(overlap, tile / 2);
    const int64_t stride = std::max<int64_t>(1, tile - eff_overlap);
    std::vector<std::pair<int64_t, int64_t>> out;
    int64_t pos = 0;
    while (pos < total) {
        int64_t end = pos + tile;
        if (end >= total) {
            int64_t start = std::max<int64_t>(0, total - tile);
            out.emplace_back(start, total);
            break;
        }
        out.emplace_back(pos, end);
        pos += stride;
    }
    return out;
}

} // namespace

Status Flux2VaeDecoder::load(
    const SafetensorsReader& reader,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream) {
    ScopedTimer timer;
    auto gemm_res = GemmContext::create();
    if (!gemm_res.ok()) return gemm_res.status();
    gemm_ = std::move(gemm_res).value();

    loaded_vram_bytes_ = 0;
    loaded_tensor_count_ = 0;
    conv_out_ = {};

    const bool diffusers = reader.find("decoder.up_blocks.0.resnets.0.norm1.weight") != nullptr;
    const TensorDesc* conv_in_desc = reader.find("decoder.conv_in.weight");
    if (!conv_in_desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing VAE tensor: decoder.conv_in.weight");
    }
    const int64_t mid_channels = conv_in_desc->shape.empty() ? 0 : conv_in_desc->shape.front();
    if (mid_channels != 384 && mid_channels != 512) {
        return Status::Error(ErrorCode::ParseError, "Unsupported FLUX.2 VAE decoder width: " + std::to_string(mid_channels));
    }
    const int64_t out_channels = mid_channels / 4;

    auto load_f32_tensor = [&](const std::string& name, const std::vector<int64_t>& shape, const float*& out_ptr) -> Status {
        std::vector<float> host;
        CMOSS_RETURN_IF_ERROR(read_tensor_f32_host(reader, name, shape, host));
        auto r = upload_f32_vec(host, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
        if (!r.ok()) return r.status();
        out_ptr = r.value();
        return Status::Ok();
    };

    auto load_norm = [&](const std::string& prefix, int64_t C, NormWeights& nw) -> Status {
        nw.channels = C;
        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".weight", {C}, nw.weight));
        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".bias", {C}, nw.bias));
        return Status::Ok();
    };

    auto load_conv = [&](const std::string& prefix, int64_t C_out, int64_t C_in, int k,
                         bool keep_f32, ConvWeights& cw, bool matrix_weight = false) -> Status {
        cw = ConvWeights{};
        cw.out_channels = C_out;
        cw.in_channels = C_in;
        cw.kernel_size = k;

        std::vector<float> w_oihw;
        std::vector<int64_t> weight_shape = {C_out, C_in};
        if (!matrix_weight) {
            weight_shape.insert(weight_shape.end(), {k, k});
        }
        CMOSS_RETURN_IF_ERROR(read_tensor_f32_host(reader, prefix + ".weight", weight_shape, w_oihw));
        std::vector<float> w_ohwi = (k == 1) ? std::move(w_oihw) : permute_oihw_to_ohwi(w_oihw, C_out, C_in, k, k);

        cw.sensitive = keep_f32;
        auto r = upload_f32_vec(w_ohwi, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
        if (!r.ok()) return r.status();
        cw.weight_f32 = r.value();

        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".bias", {C_out}, cw.bias_f32));
        return Status::Ok();
    };

    auto load_resnet = [&](const std::string& prefix, int64_t C_in, int64_t C_out, ResnetWeights& rb) -> Status {
        rb = ResnetWeights{};
        CMOSS_RETURN_IF_ERROR(load_norm(prefix + ".norm1", C_in, rb.norm1));
        CMOSS_RETURN_IF_ERROR(load_conv(prefix + ".conv1", C_out, C_in, 3, false, rb.conv1));
        CMOSS_RETURN_IF_ERROR(load_norm(prefix + ".norm2", C_out, rb.norm2));
        CMOSS_RETURN_IF_ERROR(load_conv(prefix + ".conv2", C_out, C_out, 3, false, rb.conv2));
        if (C_in != C_out) {
            rb.has_shortcut = true;
            const char* shortcut = diffusers ? ".conv_shortcut" : ".nin_shortcut";
            CMOSS_RETURN_IF_ERROR(load_conv(prefix + shortcut, C_out, C_in, 1, false, rb.nin_shortcut));
        }
        return Status::Ok();
    };

    CMOSS_RETURN_IF_ERROR(load_f32_tensor("bn.running_mean", {128}, bn_mean_));
    CMOSS_RETURN_IF_ERROR(load_f32_tensor("bn.running_var", {128}, bn_var_));

    const std::string pqc_prefix = reader.find("decoder.post_quant_conv.weight") ? "decoder.post_quant_conv" : "post_quant_conv";
    CMOSS_RETURN_IF_ERROR(load_conv(pqc_prefix, 32, 32, 1, true, post_quant_conv_));
    CMOSS_RETURN_IF_ERROR(load_conv("decoder.conv_in", mid_channels, 32, 3, false, conv_in_));

    const std::string attn_prefix = diffusers ? "decoder.mid_block.attentions.0." : "decoder.mid.attn_1.";
    auto load_attn_proj = [&](const char* name, const char* diffusers_name, ConvWeights& cw) -> Status {
        return load_conv(attn_prefix + (diffusers ? diffusers_name : name),
                         mid_channels, mid_channels, 1, false, cw, diffusers);
    };
    CMOSS_RETURN_IF_ERROR(load_resnet(diffusers ? "decoder.mid_block.resnets.0" : "decoder.mid.block_1",
                                     mid_channels, mid_channels, mid_block_1_));
    CMOSS_RETURN_IF_ERROR(load_norm(attn_prefix + (diffusers ? "group_norm" : "norm"),
                                   mid_channels, mid_attn_1_.norm));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("q", "to_q", mid_attn_1_.q));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("k", "to_k", mid_attn_1_.k));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("v", "to_v", mid_attn_1_.v));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("proj_out", "to_out.0", mid_attn_1_.proj_out));
    CMOSS_RETURN_IF_ERROR(load_resnet(diffusers ? "decoder.mid_block.resnets.1" : "decoder.mid.block_2",
                                     mid_channels, mid_channels, mid_block_2_));

    // Store the upsampling levels in decode order. Original checkpoints number them in reverse.
    const int64_t up_channels[4] = {mid_channels, mid_channels, 2 * out_channels, out_channels};
    int64_t in_channels = mid_channels;
    for (int lvl = 0; lvl < 4; ++lvl) {
        auto& level = up_[lvl];
        const std::string prefix = diffusers ? "decoder.up_blocks." + std::to_string(lvl)
                                            : "decoder.up." + std::to_string(3 - lvl);
        const std::string block_prefix = prefix + (diffusers ? ".resnets." : ".block.");
        const int64_t channels = up_channels[lvl];
        for (int block = 0; block < 3; ++block) {
            CMOSS_RETURN_IF_ERROR(load_resnet(block_prefix + std::to_string(block), in_channels,
                                             channels, level.blocks[block]));
            in_channels = channels;
        }
        level.has_upsample = lvl < 3;
        if (level.has_upsample) {
            const char* upsample = diffusers ? ".upsamplers.0.conv" : ".upsample.conv";
            CMOSS_RETURN_IF_ERROR(load_conv(prefix + upsample, channels, channels, 3, false, level.upsample_conv));
        }
    }

    CMOSS_RETURN_IF_ERROR(load_norm(diffusers ? "decoder.conv_norm_out" : "decoder.norm_out",
                                   out_channels, norm_out_));
    CMOSS_RETURN_IF_ERROR(load_conv("decoder.conv_out", 3, out_channels, 3, true, conv_out_));

    CMOSS_LOG_INFO("Flux2VaeDecoder loaded ", loaded_tensor_count_, " tensors (",
                   loaded_vram_bytes_ / (1024.0 * 1024.0), " MiB VRAM) in ", timer.elapsed_ms(), " ms");
    return Status::Ok();
}

Status Flux2VaeDecoder::run_conv3x3(
    const ConvWeights& conv,
    const float* x_nhwc,
    float* y_nhwc,
    const float* residual_nhwc,
    int64_t H_in,
    int64_t W_in,
    bool upsample_2x,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t H_out = upsample_2x ? 2 * H_in : H_in;
    const int64_t W_out = upsample_2x ? 2 * W_in : W_in;
    const int64_t C_in = conv.in_channels;
    const int64_t C_out = conv.out_channels;
    const int64_t K = 9 * C_in;
    const bool use_f32 = conv.sensitive || precision_ != VaePrecision::Mixed;
    const bool use_dual = !conv.sensitive && precision_ == VaePrecision::DualFloat16;
    const size_t elem_bytes = use_f32 ? sizeof(float) : sizeof(uint16_t);
    const int64_t bytes_per_row = std::max<int64_t>(1, W_out * K * static_cast<int64_t>(elem_bytes));
    const int64_t strip_h = std::clamp<int64_t>(static_cast<int64_t>(kVaeConvStripMaxBytes) / bytes_per_row, 1, H_out);

    VramArena::ScopedScratch sc(arena);
    const int64_t max_strip_pixels = strip_h * W_out;
    auto col_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels * K) * elem_bytes, 256);
    if (!col_r.ok()) return col_r.status();

    float* row_scales = nullptr;
    void* weight_f16 = nullptr;
    if (!use_f32) {
        auto rs_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels) * sizeof(float), 256);
        if (!rs_r.ok()) return rs_r.status();
        row_scales = static_cast<float*>(rs_r.value());
        auto w = arena.allocate_scratch(static_cast<size_t>(C_out * K) * sizeof(uint16_t), 256);
        if (!w.ok()) return w.status();
        weight_f16 = w.value();
        CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(conv.weight_f32, weight_f16, static_cast<size_t>(C_out * K), stream));
    }

    for (int64_t row_start = 0; row_start < H_out; row_start += strip_h) {
        const int64_t cur_h = std::min(strip_h, H_out - row_start);
        const int64_t M_strip = cur_h * W_out;
        float* y_strip = y_nhwc + row_start * W_out * C_out;
        const float* res_strip = residual_nhwc ? (residual_nhwc + row_start * W_out * C_out) : nullptr;

        if (use_f32) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_nhwc_f32(
                x_nhwc, static_cast<float*>(col_r.value()), H_in, W_in, C_in, row_start, cur_h, upsample_2x, stream));
            const float* col = static_cast<const float*>(col_r.value());
            if (use_dual) {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_dual_f16(
                    col, conv.weight_f32, y_strip, M_strip, C_out, K, arena, stream));
            } else {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(col, conv.weight_f32, y_strip, M_strip, C_out, K, stream));
            }
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, nullptr, conv.bias_f32, res_strip, M_strip, C_out, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_nhwc_to_f16_scaled(
                x_nhwc, col_r.value(), row_scales, H_in, W_in, C_in, row_start, cur_h, upsample_2x, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                col_r.value(), weight_f16, y_strip, M_strip, C_out, K, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, row_scales, conv.bias_f32, res_strip, M_strip, C_out, stream));
        }
    }
    return Status::Ok();
}

Status Flux2VaeDecoder::run_conv1x1(
    const ConvWeights& conv,
    const float* x_nhwc,
    float* y_nhwc,
    const float* residual_nhwc,
    int64_t num_pixels,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t C_in = conv.in_channels;
    const int64_t C_out = conv.out_channels;
    if (conv.sensitive || precision_ == VaePrecision::Float32) {
        CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(x_nhwc, conv.weight_f32, y_nhwc, num_pixels, C_out, C_in, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
            y_nhwc, nullptr, conv.bias_f32, residual_nhwc, num_pixels, C_out, stream));
        return Status::Ok();
    }

    const int64_t chunk_px = std::min(num_pixels, kVaeConv1x1ChunkPixels);
    VramArena::ScopedScratch sc(arena);
    if (precision_ == VaePrecision::DualFloat16) {
        for (int64_t off = 0; off < num_pixels; off += chunk_px) {
            const int64_t cur = std::min(chunk_px, num_pixels - off);
            CMOSS_RETURN_IF_ERROR(gemm_.linear_dual_f16(
                x_nhwc + off * C_in, conv.weight_f32, y_nhwc + off * C_out,
                cur, C_out, C_in, arena, stream));
        }
        return cuda_ops::vae_rescale_bias_residual_f32(
            y_nhwc, nullptr, conv.bias_f32, residual_nhwc, num_pixels, C_out, stream);
    }
    auto weight = arena.allocate_scratch(static_cast<size_t>(C_out * C_in) * sizeof(uint16_t), 256);
    if (!weight.ok()) return weight.status();
    CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(conv.weight_f32, weight.value(), static_cast<size_t>(C_out * C_in), stream));
    auto act_r = arena.allocate_scratch(static_cast<size_t>(chunk_px * C_in) * sizeof(uint16_t), 256);
    auto rs_r = arena.allocate_scratch(static_cast<size_t>(chunk_px) * sizeof(float), 256);
    if (!act_r.ok() || !rs_r.ok()) return Status::Error(ErrorCode::OutOfMemory, "VAE conv1x1 scratch OOM");
    float* row_scales = static_cast<float*>(rs_r.value());

    for (int64_t off = 0; off < num_pixels; off += chunk_px) {
        const int64_t cur = std::min(chunk_px, num_pixels - off);
        const float* x_c = x_nhwc + off * C_in;
        float* y_c = y_nhwc + off * C_out;
        const float* res_c = residual_nhwc ? (residual_nhwc + off * C_out) : nullptr;
        CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(x_c, act_r.value(), row_scales, cur, C_in, stream));
        CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
            act_r.value(), weight.value(), y_c, cur, C_out, C_in, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
            y_c, row_scales, conv.bias_f32, res_c, cur, C_out, stream));
    }
    return Status::Ok();
}

Status Flux2VaeDecoder::run_resnet(
    const ResnetWeights& rb,
    float* x_nhwc,
    float*& out_nhwc,
    int64_t H,
    int64_t W,
    double* stats_buf,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t HW = H * W;
    const int64_t C_in = rb.conv1.in_channels;
    const int64_t C_out = rb.conv1.out_channels;

    // Allocate residual destination out_nhwc in outer scope (if in_channels != out_channels) or reuse x_nhwc
    // Here we keep x_nhwc intact until shortcut + conv1 complete, then compute conv2 with residual directly into out_nhwc.
    VramArena::ScopedScratch sc(arena);
    auto h_r = arena.allocate_scratch(static_cast<size_t>(HW * C_out) * sizeof(float), 256);
    if (!h_r.ok()) return h_r.status();
    float* h = static_cast<float*>(h_r.value());

    {
        VramArena::ScopedScratch sc_gn1(arena);
        auto gn1_r = arena.allocate_scratch(static_cast<size_t>(HW * C_in) * sizeof(float), 256);
        if (!gn1_r.ok()) return gn1_r.status();
        float* gn1 = static_cast<float*>(gn1_r.value());
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
            x_nhwc, rb.norm1.weight, rb.norm1.bias, gn1, stats_buf, H, W, C_in, 32, kGroupNormEps, true, stream));
        CMOSS_RETURN_IF_ERROR(run_conv3x3(rb.conv1, gn1, h, nullptr, H, W, false, arena, stream));
    }

    if (rb.has_shortcut) {
        // out_nhwc was pre-allocated by caller with size HW * C_out
        CMOSS_RETURN_IF_ERROR(run_conv1x1(rb.nin_shortcut, x_nhwc, out_nhwc, nullptr, HW, arena, stream));
    } else {
        out_nhwc = x_nhwc;
    }

    auto gn2_r = arena.allocate_scratch(static_cast<size_t>(HW * C_out) * sizeof(float), 256);
    if (!gn2_r.ok()) return gn2_r.status();
    float* gn2 = static_cast<float*>(gn2_r.value());
    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        h, rb.norm2.weight, rb.norm2.bias, gn2, stats_buf, H, W, C_out, 32, kGroupNormEps, true, stream));
    CMOSS_RETURN_IF_ERROR(run_conv3x3(rb.conv2, gn2, h, out_nhwc, H, W, false, arena, stream));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        out_nhwc, h, static_cast<size_t>(HW * C_out) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return Status::Ok();
}

Status Flux2VaeDecoder::run_mid_attn(
    const AttnWeights& attn,
    float* x_nhwc,
    int64_t H,
    int64_t W,
    double* stats_buf,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t S = H * W;
    const int64_t C = attn.norm.channels;

    VramArena::ScopedScratch sc(arena);
    auto h_norm_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto q_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto k_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto v_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    if (!h_norm_r.ok() || !q_r.ok() || !k_r.ok() || !v_r.ok()) {
        return Status::Error(ErrorCode::OutOfMemory, "VAE mid_attn scratch OOM");
    }
    float* h_norm = static_cast<float*>(h_norm_r.value());
    float* q = static_cast<float*>(q_r.value());
    float* k = static_cast<float*>(k_r.value());
    float* v = static_cast<float*>(v_r.value());

    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        x_nhwc, attn.norm.weight, attn.norm.bias, h_norm, stats_buf, H, W, C, 32, kGroupNormEps, false, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.q, h_norm, q, nullptr, S, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.k, h_norm, k, nullptr, S, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.v, h_norm, v, nullptr, S, arena, stream));

    // Reuse h_norm as attention output [S, C]
    float* attn_out = h_norm;
    const int64_t B_q = std::min<int64_t>(512, S);
    auto scores_r = arena.allocate_scratch(static_cast<size_t>(B_q * S) * sizeof(float), 256);
    if (!scores_r.ok()) return scores_r.status();
    float* scores = static_cast<float*>(scores_r.value());
    const float base_scale = 1.0f / std::sqrt(static_cast<float>(C));

    if (precision_ != VaePrecision::Mixed) {
        for (int64_t off = 0; off < S; off += B_q) {
            const int64_t cur = std::min(B_q, S - off);
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(q + off * C, k, scores, cur, S, C, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_f32_inplace(scores, cur, S, base_scale, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f32(scores, v, false, attn_out + off * C, cur, C, S, stream));
        }
    } else {
        auto scales_r = arena.allocate_scratch(3 * sizeof(float), 256);
        auto k_f16_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(uint16_t), 256);
        auto v_f16_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(uint16_t), 256);
        auto q_f16_r = arena.allocate_scratch(static_cast<size_t>(B_q * C) * sizeof(uint16_t), 256);
        auto probs_r = arena.allocate_scratch(static_cast<size_t>(B_q * S) * sizeof(uint16_t), 256);
        auto out_c_r = arena.allocate_scratch(static_cast<size_t>(B_q * C) * sizeof(float), 256);
        if (!scales_r.ok() || !k_f16_r.ok() || !v_f16_r.ok() || !q_f16_r.ok() ||
            !probs_r.ok() || !out_c_r.ok()) {
            return Status::Error(ErrorCode::OutOfMemory, "VAE mid_attn chunked attention OOM");
        }

        float* d_q_max = static_cast<float*>(scales_r.value()) + 0;
        float* d_k_max = static_cast<float*>(scales_r.value()) + 1;
        float* d_v_max = static_cast<float*>(scales_r.value()) + 2;

        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(q, d_q_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(k, d_k_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(v, d_v_max, S, C, 0, C, stream));

        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(k, k_f16_r.value(), d_k_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(v, v_f16_r.value(), d_v_max, S, C, 0, C, stream));

        float* out_c = static_cast<float*>(out_c_r.value());

        for (int64_t q_off = 0; q_off < S; q_off += B_q) {
            const int64_t cur_q = std::min(B_q, S - q_off);
            CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(
                q + q_off * C, q_f16_r.value(), d_q_max, cur_q, C, 0, C, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                q_f16_r.value(), k_f16_r.value(), scores, cur_q, S, C, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_scale_to_f16(
                scores, probs_r.value(), cur_q, S, base_scale, d_q_max, d_k_max, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f16_to_f32(
                probs_r.value(), false, v_f16_r.value(), false, out_c, cur_q, C, S, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::scatter_head_f32_scaled(
                out_c, attn_out + q_off * C, d_v_max, cur_q, C, 0, C, stream));
        }
    }

    // proj_out + residual x -> write into q (no longer needed) to avoid aliasing x_nhwc, then copy to x_nhwc
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.proj_out, attn_out, q, x_nhwc, S, arena, stream));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        x_nhwc, q, static_cast<size_t>(S * C) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return Status::Ok();
}

Status Flux2VaeDecoder::decode_tile_raw_f32(
    const float* tile_latent_nchw_host,
    int64_t H_lat,
    int64_t W_lat,
    VramArena& arena,
    std::vector<float>& out_rgb_nhwc_f32,
    cudaStream_t stream) const {
    if (!conv_out_.bias_f32) {
        return Status::Error(ErrorCode::InternalError, "Flux2VaeDecoder is not loaded");
    }

    VramArena::ScopedScratch tile_scope(arena);
    auto stats_r = arena.allocate_scratch(64 * sizeof(double), 256);
    if (!stats_r.ok()) return stats_r.status();
    double* stats_buf = static_cast<double*>(stats_r.value());

    int64_t H = 2 * H_lat;
    int64_t W = 2 * W_lat;

    // 1. Upload latent + BN denorm + 2x2 unpatchify -> NHWC [H, W, 32] -> post_quant_conv
    auto z_r = arena.allocate_scratch(static_cast<size_t>(H * W * 32) * sizeof(float), 256);
    if (!z_r.ok()) return z_r.status();
    float* z_nhwc = static_cast<float*>(z_r.value());
    {
        VramArena::ScopedScratch sc_in(arena);
        const size_t lat_bytes = static_cast<size_t>(128 * H_lat * W_lat) * sizeof(float);
        auto d_lat_r = arena.allocate_scratch(lat_bytes, 256);
        auto d_unpatch_r = arena.allocate_scratch(static_cast<size_t>(H * W * 32) * sizeof(float), 256);
        if (!d_lat_r.ok() || !d_unpatch_r.ok()) return Status::Error(ErrorCode::OutOfMemory, "VAE input scratch OOM");
        CMOSS_CHECK_CUDA(cudaMemcpyAsync(d_lat_r.value(), tile_latent_nchw_host, lat_bytes, cudaMemcpyHostToDevice, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_bn_unpatchify_to_nhwc_f32(
            static_cast<const float*>(d_lat_r.value()), bn_mean_, bn_var_, bn_eps_,
            static_cast<float*>(d_unpatch_r.value()), H_lat, W_lat, stream));
        CMOSS_RETURN_IF_ERROR(run_conv1x1(
            post_quant_conv_, static_cast<const float*>(d_unpatch_r.value()), z_nhwc, nullptr,
            H * W, arena, stream));
    }

    // 2. Decoder input convolution
    auto cur_r = arena.allocate_scratch(static_cast<size_t>(H * W * conv_in_.out_channels) * sizeof(float), 256);
    if (!cur_r.ok()) return cur_r.status();
    float* cur = static_cast<float*>(cur_r.value());
    CMOSS_RETURN_IF_ERROR(run_conv3x3(conv_in_, z_nhwc, cur, nullptr, H, W, false, arena, stream));

    // 3. mid
    float* dummy_out = nullptr;
    CMOSS_RETURN_IF_ERROR(run_resnet(mid_block_1_, cur, dummy_out, H, W, stats_buf, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_mid_attn(mid_attn_1_, cur, H, W, stats_buf, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_resnet(mid_block_2_, cur, dummy_out, H, W, stats_buf, arena, stream));

    // 4. Upsampling levels
    for (const auto& ul : up_) {
        for (const auto& rb : ul.blocks) {
            if (rb.has_shortcut) {
                auto next_r = arena.allocate_scratch(static_cast<size_t>(H * W * rb.conv1.out_channels) * sizeof(float), 256);
                if (!next_r.ok()) return next_r.status();
                float* next_buf = static_cast<float*>(next_r.value());
                CMOSS_RETURN_IF_ERROR(run_resnet(rb, cur, next_buf, H, W, stats_buf, arena, stream));
                cur = next_buf;
            } else {
                CMOSS_RETURN_IF_ERROR(run_resnet(rb, cur, dummy_out, H, W, stats_buf, arena, stream));
            }
        }
        if (ul.has_upsample) {
            const int64_t H_next = 2 * H;
            const int64_t W_next = 2 * W;
            const int64_t C = ul.upsample_conv.out_channels;
            auto up_r = arena.allocate_scratch(static_cast<size_t>(H_next * W_next * C) * sizeof(float), 256);
            if (!up_r.ok()) return up_r.status();
            float* up_buf = static_cast<float*>(up_r.value());
            CMOSS_RETURN_IF_ERROR(run_conv3x3(ul.upsample_conv, cur, up_buf, nullptr, H, W, true, arena, stream));
            cur = up_buf;
            H = H_next;
            W = W_next;
        }
    }

    // 5. norm_out + silu + conv_out (FP32)
    const int64_t C = norm_out_.channels;
    auto gn_out_r = arena.allocate_scratch(static_cast<size_t>(H * W * C) * sizeof(float), 256);
    auto rgb_r = arena.allocate_scratch(static_cast<size_t>(H * W * 3) * sizeof(float), 256);
    if (!gn_out_r.ok() || !rgb_r.ok()) return Status::Error(ErrorCode::OutOfMemory, "VAE output scratch OOM");
    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        cur, norm_out_.weight, norm_out_.bias, static_cast<float*>(gn_out_r.value()),
        stats_buf, H, W, C, 32, kGroupNormEps, true, stream));
    CMOSS_RETURN_IF_ERROR(run_conv3x3(
        conv_out_, static_cast<const float*>(gn_out_r.value()), static_cast<float*>(rgb_r.value()),
        nullptr, H, W, false, arena, stream));

    out_rgb_nhwc_f32.resize(static_cast<size_t>(H * W * 3));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        out_rgb_nhwc_f32.data(), rgb_r.value(), out_rgb_nhwc_f32.size() * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));
    return Status::Ok();
}

Status Flux2VaeDecoder::decode_raw_f32(
    const float* latent_nchw_host,
    int64_t H_lat,
    int64_t W_lat,
    VramArena& arena,
    std::vector<float>& out_rgb_nhwc_f32,
    bool& out_used_tiled,
    const VaeDecodeOptions& opts,
    cudaStream_t stream) const {
    if (!latent_nchw_host || H_lat <= 0 || W_lat <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid VAE decode input");
    }

    const int64_t H_img = H_lat * 16;
    const int64_t W_img = W_lat * 16;
    const bool need_tile = opts.force_tiled ||
        (opts.auto_tile && (H_img * W_img > opts.auto_tile_pixel_threshold));

    if (!need_tile) {
        out_used_tiled = false;
        return decode_tile_raw_f32(latent_nchw_host, H_lat, W_lat, arena, out_rgb_nhwc_f32, stream);
    }

    out_used_tiled = true;
    const int64_t tile_lat = std::max<int64_t>(8, opts.tile_latent);
    const int64_t overlap_lat = std::clamp<int64_t>(opts.tile_overlap, 0, tile_lat / 2);
    const auto y_tiles = make_tile_intervals(H_lat, tile_lat, overlap_lat);
    const auto x_tiles = make_tile_intervals(W_lat, tile_lat, overlap_lat);
    const int64_t ov_px = overlap_lat * 16;

    std::vector<float> accum_rgb(static_cast<size_t>(H_img * W_img * 3), 0.0f);
    std::vector<float> accum_w(static_cast<size_t>(H_img * W_img), 0.0f);
    std::vector<float> tile_lat_buf;
    std::vector<float> tile_rgb_buf;

    for (const auto& [y0, y1] : y_tiles) {
        for (const auto& [x0, x1] : x_tiles) {
            const int64_t th_lat = y1 - y0;
            const int64_t tw_lat = x1 - x0;
            tile_lat_buf.resize(static_cast<size_t>(128 * th_lat * tw_lat));

            for (int64_t c = 0; c < 128; ++c) {
                for (int64_t r = 0; r < th_lat; ++r) {
                    const float* src_row = latent_nchw_host + (c * H_lat + (y0 + r)) * W_lat + x0;
                    float* dst_row = tile_lat_buf.data() + (c * th_lat + r) * tw_lat;
                    std::memcpy(dst_row, src_row, static_cast<size_t>(tw_lat) * sizeof(float));
                }
            }

            CMOSS_RETURN_IF_ERROR(decode_tile_raw_f32(tile_lat_buf.data(), th_lat, tw_lat, arena, tile_rgb_buf, stream));

            const int64_t th_px = th_lat * 16;
            const int64_t tw_px = tw_lat * 16;
            const int64_t oy0 = y0 * 16;
            const int64_t ox0 = x0 * 16;

            for (int64_t py = 0; py < th_px; ++py) {
                float wy = 1.0f;
                if (ov_px > 0) {
                    if (y0 > 0 && py < ov_px) {
                        wy = std::min(wy, (static_cast<float>(py) + 0.5f) / static_cast<float>(ov_px));
                    }
                    if (y1 < H_lat && py >= th_px - ov_px) {
                        wy = std::min(wy, (static_cast<float>(th_px - py) - 0.5f) / static_cast<float>(ov_px));
                    }
                }
                const int64_t gy = oy0 + py;
                for (int64_t px = 0; px < tw_px; ++px) {
                    float wx = 1.0f;
                    if (ov_px > 0) {
                        if (x0 > 0 && px < ov_px) {
                            wx = std::min(wx, (static_cast<float>(px) + 0.5f) / static_cast<float>(ov_px));
                        }
                        if (x1 < W_lat && px >= tw_px - ov_px) {
                            wx = std::min(wx, (static_cast<float>(tw_px - px) - 0.5f) / static_cast<float>(ov_px));
                        }
                    }
                    const float w = std::max(1e-4f, wy * wx);
                    const int64_t gx = ox0 + px;
                    const size_t g_idx = static_cast<size_t>(gy * W_img + gx);
                    const size_t t_idx = static_cast<size_t>(py * tw_px + px) * 3;
                    accum_w[g_idx] += w;
                    accum_rgb[g_idx * 3 + 0] += w * tile_rgb_buf[t_idx + 0];
                    accum_rgb[g_idx * 3 + 1] += w * tile_rgb_buf[t_idx + 1];
                    accum_rgb[g_idx * 3 + 2] += w * tile_rgb_buf[t_idx + 2];
                }
            }
        }
    }

    out_rgb_nhwc_f32.resize(static_cast<size_t>(H_img * W_img * 3));
    for (size_t i = 0; i < static_cast<size_t>(H_img * W_img); ++i) {
        const float inv_w = 1.0f / accum_w[i];
        out_rgb_nhwc_f32[i * 3 + 0] = accum_rgb[i * 3 + 0] * inv_w;
        out_rgb_nhwc_f32[i * 3 + 1] = accum_rgb[i * 3 + 1] * inv_w;
        out_rgb_nhwc_f32[i * 3 + 2] = accum_rgb[i * 3 + 2] * inv_w;
    }
    return Status::Ok();
}

Status Flux2VaeDecoder::decode_to_rgb8(
    const float* latent_nchw_host,
    int64_t H_lat,
    int64_t W_lat,
    VramArena& arena,
    std::vector<uint8_t>& out_rgb8,
    bool& out_used_tiled,
    const VaeDecodeOptions& opts,
    cudaStream_t stream) const {
    std::vector<float> raw_f32;
    CMOSS_RETURN_IF_ERROR(decode_raw_f32(latent_nchw_host, H_lat, W_lat, arena, raw_f32, out_used_tiled, opts, stream));
    out_rgb8.resize(raw_f32.size());
    for (size_t i = 0; i < raw_f32.size(); ++i) {
        const float v = std::clamp((raw_f32[i] + 1.0f) * 0.5f, 0.0f, 1.0f);
        out_rgb8[i] = static_cast<uint8_t>(std::lrintf(v * 255.0f));
    }
    return Status::Ok();
}

void Flux2VaeDecoder::project_latent_to_rgb8(
    const float* latent_nchw,
    int64_t H_lat,
    int64_t W_lat,
    std::vector<uint8_t>& out_rgb8,
    int64_t& out_h,
    int64_t& out_w) {
    static constexpr float kFactors[32][3] = {
        { 0.0058f,  0.0113f,  0.0073f},
        { 0.0495f,  0.0443f,  0.0836f},
        {-0.0099f,  0.0096f,  0.0644f},
        { 0.2144f,  0.3009f,  0.3652f},
        { 0.0166f, -0.0039f, -0.0054f},
        { 0.0157f,  0.0103f, -0.0160f},
        {-0.0398f,  0.0902f, -0.0235f},
        {-0.0052f,  0.0095f,  0.0109f},
        {-0.3527f, -0.2712f, -0.1666f},
        {-0.0301f, -0.0356f, -0.0180f},
        {-0.0107f,  0.0078f,  0.0013f},
        { 0.0746f,  0.0090f, -0.0941f},
        { 0.0156f,  0.0169f,  0.0070f},
        {-0.0034f, -0.0040f, -0.0114f},
        { 0.0032f,  0.0181f,  0.0080f},
        {-0.0939f, -0.0008f,  0.0186f},
        { 0.0018f,  0.0043f,  0.0104f},
        { 0.0284f,  0.0056f, -0.0127f},
        {-0.0024f, -0.0022f, -0.0030f},
        { 0.1207f, -0.0026f,  0.0065f},
        { 0.0128f,  0.0101f,  0.0142f},
        { 0.0137f, -0.0072f, -0.0007f},
        { 0.0095f,  0.0092f, -0.0059f},
        { 0.0000f, -0.0077f, -0.0049f},
        {-0.0465f, -0.0204f, -0.0312f},
        { 0.0095f,  0.0012f, -0.0066f},
        { 0.0290f, -0.0034f,  0.0025f},
        { 0.0220f,  0.0169f, -0.0048f},
        {-0.0332f, -0.0457f, -0.0468f},
        {-0.0085f,  0.0389f,  0.0609f},
        {-0.0076f,  0.0003f, -0.0043f},
        {-0.0111f, -0.0460f, -0.0614f},
    };
    static constexpr float kBias[3] = {-0.0329f, -0.0718f, -0.0851f};

    out_h = H_lat * 2;
    out_w = W_lat * 2;
    out_rgb8.resize(static_cast<size_t>(out_h * out_w * 3));
    const int64_t HW_lat = H_lat * W_lat;

    for (int64_t iy = 0; iy < H_lat; ++iy) {
        for (int64_t ix = 0; ix < W_lat; ++ix) {
            for (int pi = 0; pi < 2; ++pi) {
                for (int pj = 0; pj < 2; ++pj) {
                    float r = kBias[0];
                    float g = kBias[1];
                    float b = kBias[2];
                    for (int c = 0; c < 32; ++c) {
                        const int64_t ch = (c * 2 + pi) * 2 + pj;
                        const float v = latent_nchw[ch * HW_lat + iy * W_lat + ix];
                        r += v * kFactors[c][0];
                        g += v * kFactors[c][1];
                        b += v * kFactors[c][2];
                    }
                    const int64_t oy = iy * 2 + pi;
                    const int64_t ox = ix * 2 + pj;
                    const size_t idx = static_cast<size_t>(oy * out_w + ox) * 3;
                    out_rgb8[idx + 0] = static_cast<uint8_t>(std::lrintf(std::clamp((r + 1.0f) * 0.5f, 0.0f, 1.0f) * 255.0f));
                    out_rgb8[idx + 1] = static_cast<uint8_t>(std::lrintf(std::clamp((g + 1.0f) * 0.5f, 0.0f, 1.0f) * 255.0f));
                    out_rgb8[idx + 2] = static_cast<uint8_t>(std::lrintf(std::clamp((b + 1.0f) * 0.5f, 0.0f, 1.0f) * 255.0f));
                }
            }
        }
    }
}

Status Flux2VaeEncoder::load(
    const SafetensorsReader& reader,
    VramArena& arena,
    PinnedStagingPool& staging,
    cudaStream_t stream) {
    ScopedTimer timer;
    auto gemm_res = GemmContext::create();
    if (!gemm_res.ok()) return gemm_res.status();
    gemm_ = std::move(gemm_res).value();

    loaded_vram_bytes_ = 0;
    loaded_tensor_count_ = 0;
    quant_conv_ = {};

    const bool diffusers = reader.find("encoder.down_blocks.0.resnets.0.norm1.weight") != nullptr;
    const TensorDesc* conv_in_desc = reader.find("encoder.conv_in.weight");
    if (!conv_in_desc) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing VAE encoder tensor: encoder.conv_in.weight");
    }
    const int64_t base_channels = conv_in_desc->shape.empty() ? 0 : conv_in_desc->shape.front();
    if (base_channels != 96 && base_channels != 128) {
        return Status::Error(ErrorCode::ParseError, "Unsupported FLUX.2 VAE encoder width: " + std::to_string(base_channels));
    }

    auto load_f32_tensor = [&](const std::string& name, const std::vector<int64_t>& shape, const float*& out_ptr) -> Status {
        std::vector<float> host;
        CMOSS_RETURN_IF_ERROR(read_tensor_f32_host(reader, name, shape, host));
        auto r = upload_f32_vec(host, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
        if (!r.ok()) return r.status();
        out_ptr = r.value();
        return Status::Ok();
    };

    auto load_norm = [&](const std::string& prefix, int64_t C, NormWeights& nw) -> Status {
        nw.channels = C;
        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".weight", {C}, nw.weight));
        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".bias", {C}, nw.bias));
        return Status::Ok();
    };

    auto load_conv = [&](const std::string& prefix, int64_t C_out, int64_t C_in, int k,
                         bool keep_f32, ConvWeights& cw, bool matrix_weight = false) -> Status {
        cw = ConvWeights{};
        cw.out_channels = C_out;
        cw.in_channels = C_in;
        cw.kernel_size = k;

        std::vector<float> w_oihw;
        std::vector<int64_t> weight_shape = {C_out, C_in};
        if (!matrix_weight) {
            weight_shape.insert(weight_shape.end(), {k, k});
        }
        CMOSS_RETURN_IF_ERROR(read_tensor_f32_host(reader, prefix + ".weight", weight_shape, w_oihw));
        std::vector<float> w_ohwi = (k == 1) ? std::move(w_oihw) : permute_oihw_to_ohwi(w_oihw, C_out, C_in, k, k);

        cw.sensitive = keep_f32;
        auto r = upload_f32_vec(w_ohwi, arena, staging, loaded_vram_bytes_, loaded_tensor_count_, stream);
        if (!r.ok()) return r.status();
        cw.weight_f32 = r.value();

        CMOSS_RETURN_IF_ERROR(load_f32_tensor(prefix + ".bias", {C_out}, cw.bias_f32));
        return Status::Ok();
    };

    auto load_resnet = [&](const std::string& prefix, int64_t C_in, int64_t C_out, ResnetWeights& rb) -> Status {
        rb = ResnetWeights{};
        CMOSS_RETURN_IF_ERROR(load_norm(prefix + ".norm1", C_in, rb.norm1));
        CMOSS_RETURN_IF_ERROR(load_conv(prefix + ".conv1", C_out, C_in, 3, false, rb.conv1));
        CMOSS_RETURN_IF_ERROR(load_norm(prefix + ".norm2", C_out, rb.norm2));
        CMOSS_RETURN_IF_ERROR(load_conv(prefix + ".conv2", C_out, C_out, 3, false, rb.conv2));
        if (C_in != C_out) {
            rb.has_shortcut = true;
            const char* shortcut = diffusers ? ".conv_shortcut" : ".nin_shortcut";
            CMOSS_RETURN_IF_ERROR(load_conv(prefix + shortcut, C_out, C_in, 1, false, rb.nin_shortcut));
        }
        return Status::Ok();
    };

    CMOSS_RETURN_IF_ERROR(load_f32_tensor("bn.running_mean", {128}, bn_mean_));
    CMOSS_RETURN_IF_ERROR(load_f32_tensor("bn.running_var", {128}, bn_var_));
    CMOSS_RETURN_IF_ERROR(load_conv("encoder.conv_in", base_channels, 3, 3, true, conv_in_));

    const int64_t down_channels[4] = {base_channels, 2 * base_channels, 4 * base_channels, 4 * base_channels};
    int64_t in_channels = base_channels;
    for (int lvl = 0; lvl < 4; ++lvl) {
        auto& level = down_[lvl];
        const std::string prefix = diffusers ? "encoder.down_blocks." + std::to_string(lvl)
                                             : "encoder.down." + std::to_string(lvl);
        const std::string block_prefix = prefix + (diffusers ? ".resnets." : ".block.");
        const int64_t channels = down_channels[lvl];
        for (int block = 0; block < 2; ++block) {
            CMOSS_RETURN_IF_ERROR(load_resnet(block_prefix + std::to_string(block), in_channels,
                                             channels, level.blocks[block]));
            in_channels = channels;
        }
        level.has_downsample = lvl < 3;
        if (level.has_downsample) {
            const char* downsample = diffusers ? ".downsamplers.0.conv" : ".downsample.conv";
            CMOSS_RETURN_IF_ERROR(load_conv(prefix + downsample, channels, channels, 3, false, level.downsample_conv));
        }
    }

    const int64_t mid_channels = 4 * base_channels;
    const std::string attn_prefix = diffusers ? "encoder.mid_block.attentions.0." : "encoder.mid.attn_1.";
    auto load_attn_proj = [&](const char* name, const char* diffusers_name, ConvWeights& cw) -> Status {
        return load_conv(attn_prefix + (diffusers ? diffusers_name : name),
                         mid_channels, mid_channels, 1, false, cw, diffusers);
    };
    CMOSS_RETURN_IF_ERROR(load_resnet(diffusers ? "encoder.mid_block.resnets.0" : "encoder.mid.block_1",
                                     mid_channels, mid_channels, mid_block_1_));
    CMOSS_RETURN_IF_ERROR(load_norm(attn_prefix + (diffusers ? "group_norm" : "norm"),
                                   mid_channels, mid_attn_1_.norm));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("q", "to_q", mid_attn_1_.q));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("k", "to_k", mid_attn_1_.k));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("v", "to_v", mid_attn_1_.v));
    CMOSS_RETURN_IF_ERROR(load_attn_proj("proj_out", "to_out.0", mid_attn_1_.proj_out));
    CMOSS_RETURN_IF_ERROR(load_resnet(diffusers ? "encoder.mid_block.resnets.1" : "encoder.mid.block_2",
                                     mid_channels, mid_channels, mid_block_2_));

    CMOSS_RETURN_IF_ERROR(load_norm(diffusers ? "encoder.conv_norm_out" : "encoder.norm_out",
                                   mid_channels, norm_out_));
    CMOSS_RETURN_IF_ERROR(load_conv("encoder.conv_out", 64, mid_channels, 3, true, conv_out_));

    if (reader.find("encoder.quant_conv.weight")) {
        CMOSS_RETURN_IF_ERROR(load_conv("encoder.quant_conv", 64, 64, 1, true, quant_conv_));
    } else if (reader.find("quant_conv.weight")) {
        CMOSS_RETURN_IF_ERROR(load_conv("quant_conv", 64, 64, 1, true, quant_conv_));
    }

    CMOSS_LOG_INFO("Flux2VaeEncoder loaded ", loaded_tensor_count_, " tensors (",
                   loaded_vram_bytes_ / (1024.0 * 1024.0), " MiB VRAM) in ", timer.elapsed_ms(), " ms");
    return Status::Ok();
}

Status Flux2VaeEncoder::run_conv3x3(
    const ConvWeights& conv,
    const float* x_nhwc,
    float* y_nhwc,
    const float* residual_nhwc,
    int64_t H_in,
    int64_t W_in,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t C_in = conv.in_channels;
    const int64_t C_out = conv.out_channels;
    const int64_t K = 9 * C_in;
    const bool use_f32 = conv.sensitive || precision_ != VaePrecision::Mixed;
    const bool use_dual = !conv.sensitive && precision_ == VaePrecision::DualFloat16;
    const size_t elem_bytes = use_f32 ? sizeof(float) : sizeof(uint16_t);
    const int64_t bytes_per_row = std::max<int64_t>(1, W_in * K * static_cast<int64_t>(elem_bytes));
    const int64_t strip_h = std::clamp<int64_t>(static_cast<int64_t>(kVaeConvStripMaxBytes) / bytes_per_row, 1, H_in);

    VramArena::ScopedScratch sc(arena);
    const int64_t max_strip_pixels = strip_h * W_in;
    auto col_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels * K) * elem_bytes, 256);
    if (!col_r.ok()) return col_r.status();

    float* row_scales = nullptr;
    void* weight_f16 = nullptr;
    if (!use_f32) {
        auto rs_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels) * sizeof(float), 256);
        if (!rs_r.ok()) return rs_r.status();
        row_scales = static_cast<float*>(rs_r.value());
        auto w = arena.allocate_scratch(static_cast<size_t>(C_out * K) * sizeof(uint16_t), 256);
        if (!w.ok()) return w.status();
        weight_f16 = w.value();
        CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(conv.weight_f32, weight_f16, static_cast<size_t>(C_out * K), stream));
    }

    for (int64_t row_start = 0; row_start < H_in; row_start += strip_h) {
        const int64_t cur_h = std::min(strip_h, H_in - row_start);
        const int64_t M_strip = cur_h * W_in;
        float* y_strip = y_nhwc + row_start * W_in * C_out;
        const float* res_strip = residual_nhwc ? (residual_nhwc + row_start * W_in * C_out) : nullptr;

        if (use_f32) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_nhwc_f32(
                x_nhwc, static_cast<float*>(col_r.value()), H_in, W_in, C_in, row_start, cur_h, false, stream));
            const float* col = static_cast<const float*>(col_r.value());
            if (use_dual) {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_dual_f16(
                    col, conv.weight_f32, y_strip, M_strip, C_out, K, arena, stream));
            } else {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(col, conv.weight_f32, y_strip, M_strip, C_out, K, stream));
            }
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, nullptr, conv.bias_f32, res_strip, M_strip, C_out, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_nhwc_to_f16_scaled(
                x_nhwc, col_r.value(), row_scales, H_in, W_in, C_in, row_start, cur_h, false, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                col_r.value(), weight_f16, y_strip, M_strip, C_out, K, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, row_scales, conv.bias_f32, res_strip, M_strip, C_out, stream));
        }
    }
    return Status::Ok();
}

Status Flux2VaeEncoder::run_conv3x3_downsample(
    const ConvWeights& conv,
    const float* x_nhwc,
    float* y_nhwc,
    int64_t H_in,
    int64_t W_in,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t H_out = H_in / 2;
    const int64_t W_out = W_in / 2;
    const int64_t C_in = conv.in_channels;
    const int64_t C_out = conv.out_channels;
    const int64_t K = 9 * C_in;
    const bool use_f32 = conv.sensitive || precision_ != VaePrecision::Mixed;
    const bool use_dual = !conv.sensitive && precision_ == VaePrecision::DualFloat16;
    const size_t elem_bytes = use_f32 ? sizeof(float) : sizeof(uint16_t);
    const int64_t bytes_per_row = std::max<int64_t>(1, W_out * K * static_cast<int64_t>(elem_bytes));
    const int64_t strip_h = std::clamp<int64_t>(static_cast<int64_t>(kVaeConvStripMaxBytes) / bytes_per_row, 1, H_out);

    VramArena::ScopedScratch sc(arena);
    const int64_t max_strip_pixels = strip_h * W_out;
    auto col_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels * K) * elem_bytes, 256);
    if (!col_r.ok()) return col_r.status();

    float* row_scales = nullptr;
    void* weight_f16 = nullptr;
    if (!use_f32) {
        auto rs_r = arena.allocate_scratch(static_cast<size_t>(max_strip_pixels) * sizeof(float), 256);
        if (!rs_r.ok()) return rs_r.status();
        row_scales = static_cast<float*>(rs_r.value());
        auto w = arena.allocate_scratch(static_cast<size_t>(C_out * K) * sizeof(uint16_t), 256);
        if (!w.ok()) return w.status();
        weight_f16 = w.value();
        CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(conv.weight_f32, weight_f16, static_cast<size_t>(C_out * K), stream));
    }

    for (int64_t row_start = 0; row_start < H_out; row_start += strip_h) {
        const int64_t cur_h = std::min(strip_h, H_out - row_start);
        const int64_t M_strip = cur_h * W_out;
        float* y_strip = y_nhwc + row_start * W_out * C_out;

        if (use_f32) {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_downsample_nhwc_f32(
                x_nhwc, static_cast<float*>(col_r.value()), H_in, W_in, C_in, row_start, cur_h, stream));
            const float* col = static_cast<const float*>(col_r.value());
            if (use_dual) {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_dual_f16(
                    col, conv.weight_f32, y_strip, M_strip, C_out, K, arena, stream));
            } else {
                CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(col, conv.weight_f32, y_strip, M_strip, C_out, K, stream));
            }
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, nullptr, conv.bias_f32, nullptr, M_strip, C_out, stream));
        } else {
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_im2col_3x3_downsample_nhwc_to_f16_scaled(
                x_nhwc, col_r.value(), row_scales, H_in, W_in, C_in, row_start, cur_h, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                col_r.value(), weight_f16, y_strip, M_strip, C_out, K, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
                y_strip, row_scales, conv.bias_f32, nullptr, M_strip, C_out, stream));
        }
    }
    return Status::Ok();
}

Status Flux2VaeEncoder::run_conv1x1(
    const ConvWeights& conv,
    const float* x_nhwc,
    float* y_nhwc,
    const float* residual_nhwc,
    int64_t num_pixels,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t C_in = conv.in_channels;
    const int64_t C_out = conv.out_channels;
    if (conv.sensitive || precision_ == VaePrecision::Float32) {
        CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(x_nhwc, conv.weight_f32, y_nhwc, num_pixels, C_out, C_in, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
            y_nhwc, nullptr, conv.bias_f32, residual_nhwc, num_pixels, C_out, stream));
        return Status::Ok();
    }

    const int64_t chunk_px = std::min(num_pixels, kVaeConv1x1ChunkPixels);
    VramArena::ScopedScratch sc(arena);
    if (precision_ == VaePrecision::DualFloat16) {
        for (int64_t off = 0; off < num_pixels; off += chunk_px) {
            const int64_t cur = std::min(chunk_px, num_pixels - off);
            CMOSS_RETURN_IF_ERROR(gemm_.linear_dual_f16(
                x_nhwc + off * C_in, conv.weight_f32, y_nhwc + off * C_out,
                cur, C_out, C_in, arena, stream));
        }
        return cuda_ops::vae_rescale_bias_residual_f32(
            y_nhwc, nullptr, conv.bias_f32, residual_nhwc, num_pixels, C_out, stream);
    }
    auto weight = arena.allocate_scratch(static_cast<size_t>(C_out * C_in) * sizeof(uint16_t), 256);
    if (!weight.ok()) return weight.status();
    CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16(conv.weight_f32, weight.value(), static_cast<size_t>(C_out * C_in), stream));
    auto act_r = arena.allocate_scratch(static_cast<size_t>(chunk_px * C_in) * sizeof(uint16_t), 256);
    auto rs_r = arena.allocate_scratch(static_cast<size_t>(chunk_px) * sizeof(float), 256);
    if (!act_r.ok() || !rs_r.ok()) return Status::Error(ErrorCode::OutOfMemory, "VAE encoder conv1x1 scratch OOM");
    float* row_scales = static_cast<float*>(rs_r.value());

    for (int64_t off = 0; off < num_pixels; off += chunk_px) {
        const int64_t cur = std::min(chunk_px, num_pixels - off);
        const float* x_c = x_nhwc + off * C_in;
        float* y_c = y_nhwc + off * C_out;
        const float* res_c = residual_nhwc ? (residual_nhwc + off * C_out) : nullptr;
        CMOSS_RETURN_IF_ERROR(cuda_ops::f32_to_f16_row_scaled(x_c, act_r.value(), row_scales, cur, C_in, stream));
        CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
            act_r.value(), weight.value(), y_c, cur, C_out, C_in, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_rescale_bias_residual_f32(
            y_c, row_scales, conv.bias_f32, res_c, cur, C_out, stream));
    }
    return Status::Ok();
}

Status Flux2VaeEncoder::run_resnet(
    const ResnetWeights& rb,
    float* x_nhwc,
    float*& out_nhwc,
    int64_t H,
    int64_t W,
    double* stats_buf,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t HW = H * W;
    const int64_t C_in = rb.conv1.in_channels;
    const int64_t C_out = rb.conv1.out_channels;

    VramArena::ScopedScratch sc(arena);
    auto h_r = arena.allocate_scratch(static_cast<size_t>(HW * C_out) * sizeof(float), 256);
    if (!h_r.ok()) return h_r.status();
    float* h = static_cast<float*>(h_r.value());

    {
        VramArena::ScopedScratch sc_gn1(arena);
        auto gn1_r = arena.allocate_scratch(static_cast<size_t>(HW * C_in) * sizeof(float), 256);
        if (!gn1_r.ok()) return gn1_r.status();
        float* gn1 = static_cast<float*>(gn1_r.value());
        CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
            x_nhwc, rb.norm1.weight, rb.norm1.bias, gn1, stats_buf, H, W, C_in, 32, kGroupNormEps, true, stream));
        CMOSS_RETURN_IF_ERROR(run_conv3x3(rb.conv1, gn1, h, nullptr, H, W, arena, stream));
    }

    if (rb.has_shortcut) {
        CMOSS_RETURN_IF_ERROR(run_conv1x1(rb.nin_shortcut, x_nhwc, out_nhwc, nullptr, HW, arena, stream));
    } else {
        out_nhwc = x_nhwc;
    }

    auto gn2_r = arena.allocate_scratch(static_cast<size_t>(HW * C_out) * sizeof(float), 256);
    if (!gn2_r.ok()) return gn2_r.status();
    float* gn2 = static_cast<float*>(gn2_r.value());
    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        h, rb.norm2.weight, rb.norm2.bias, gn2, stats_buf, H, W, C_out, 32, kGroupNormEps, true, stream));
    CMOSS_RETURN_IF_ERROR(run_conv3x3(rb.conv2, gn2, h, out_nhwc, H, W, arena, stream));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        out_nhwc, h, static_cast<size_t>(HW * C_out) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return Status::Ok();
}

Status Flux2VaeEncoder::run_mid_attn(
    const AttnWeights& attn,
    float* x_nhwc,
    int64_t H,
    int64_t W,
    double* stats_buf,
    VramArena& arena,
    cudaStream_t stream) const {
    const int64_t S = H * W;
    const int64_t C = attn.norm.channels;

    VramArena::ScopedScratch sc(arena);
    auto h_norm_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto q_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto k_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    auto v_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(float), 256);
    if (!h_norm_r.ok() || !q_r.ok() || !k_r.ok() || !v_r.ok()) {
        return Status::Error(ErrorCode::OutOfMemory, "VAE encoder mid_attn scratch OOM");
    }
    float* h_norm = static_cast<float*>(h_norm_r.value());
    float* q = static_cast<float*>(q_r.value());
    float* k = static_cast<float*>(k_r.value());
    float* v = static_cast<float*>(v_r.value());

    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        x_nhwc, attn.norm.weight, attn.norm.bias, h_norm, stats_buf, H, W, C, 32, kGroupNormEps, false, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.q, h_norm, q, nullptr, S, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.k, h_norm, k, nullptr, S, arena, stream));
    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.v, h_norm, v, nullptr, S, arena, stream));

    float* attn_out = h_norm;
    const int64_t B_q = std::min<int64_t>(512, S);
    auto scores_r = arena.allocate_scratch(static_cast<size_t>(B_q * S) * sizeof(float), 256);
    if (!scores_r.ok()) return scores_r.status();
    float* scores = static_cast<float*>(scores_r.value());
    const float base_scale = 1.0f / std::sqrt(static_cast<float>(C));

    if (precision_ != VaePrecision::Mixed) {
        for (int64_t off = 0; off < S; off += B_q) {
            const int64_t cur = std::min(B_q, S - off);
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f32(q + off * C, k, scores, cur, S, C, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_f32_inplace(scores, cur, S, base_scale, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f32(scores, v, false, attn_out + off * C, cur, C, S, stream));
        }
    } else {
        auto scales_r = arena.allocate_scratch(3 * sizeof(float), 256);
        auto k_f16_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(uint16_t), 256);
        auto v_f16_r = arena.allocate_scratch(static_cast<size_t>(S * C) * sizeof(uint16_t), 256);
        auto q_f16_r = arena.allocate_scratch(static_cast<size_t>(B_q * C) * sizeof(uint16_t), 256);
        auto probs_r = arena.allocate_scratch(static_cast<size_t>(B_q * S) * sizeof(uint16_t), 256);
        auto out_c_r = arena.allocate_scratch(static_cast<size_t>(B_q * C) * sizeof(float), 256);
        if (!scales_r.ok() || !k_f16_r.ok() || !v_f16_r.ok() || !q_f16_r.ok() ||
            !probs_r.ok() || !out_c_r.ok()) {
            return Status::Error(ErrorCode::OutOfMemory, "VAE encoder mid_attn chunked attention OOM");
        }

        float* d_q_max = static_cast<float*>(scales_r.value()) + 0;
        float* d_k_max = static_cast<float*>(scales_r.value()) + 1;
        float* d_v_max = static_cast<float*>(scales_r.value()) + 2;

        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(q, d_q_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(k, d_k_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_absmax_f32(v, d_v_max, S, C, 0, C, stream));

        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(k, k_f16_r.value(), d_k_max, S, C, 0, C, stream));
        CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(v, v_f16_r.value(), d_v_max, S, C, 0, C, stream));

        float* out_c = static_cast<float*>(out_c_r.value());

        for (int64_t q_off = 0; q_off < S; q_off += B_q) {
            const int64_t cur_q = std::min(B_q, S - q_off);
            CMOSS_RETURN_IF_ERROR(cuda_ops::extract_head_f32_to_f16_scaled(
                q + q_off * C, q_f16_r.value(), d_q_max, cur_q, C, 0, C, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.linear_f16_to_f32(
                q_f16_r.value(), k_f16_r.value(), scores, cur_q, S, C, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::attn_softmax_scale_to_f16(
                scores, probs_r.value(), cur_q, S, base_scale, d_q_max, d_k_max, stream));
            CMOSS_RETURN_IF_ERROR(gemm_.matmul_f16_to_f32(
                probs_r.value(), false, v_f16_r.value(), false, out_c, cur_q, C, S, stream));
            CMOSS_RETURN_IF_ERROR(cuda_ops::scatter_head_f32_scaled(
                out_c, attn_out + q_off * C, d_v_max, cur_q, C, 0, C, stream));
        }
    }

    CMOSS_RETURN_IF_ERROR(run_conv1x1(attn.proj_out, attn_out, q, x_nhwc, S, arena, stream));
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        x_nhwc, q, static_cast<size_t>(S * C) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return Status::Ok();
}

Status Flux2VaeEncoder::encode_rgb8(
    const uint8_t* rgb8_host,
    int64_t H_img,
    int64_t W_img,
    VramArena& arena,
    std::vector<float>& out_latent_nchw,
    cudaStream_t stream) const {
    if (!conv_out_.bias_f32) {
        return Status::Error(ErrorCode::InternalError, "Flux2VaeEncoder is not loaded");
    }
    if (!rgb8_host || H_img <= 0 || W_img <= 0 || (H_img % 16) != 0 || (W_img % 16) != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Flux2VaeEncoder requires positive image dimensions divisible by 16");
    }

    ScopedTimer timer;
    VramArena::ScopedScratch sc(arena);

    const int64_t H_lat = H_img / 16;
    const int64_t W_lat = W_img / 16;
    const int64_t base_c = conv_in_.out_channels;

    auto stats_r = arena.allocate_scratch(64 * sizeof(double), 256);
    if (!stats_r.ok()) return stats_r.status();
    double* stats_buf = static_cast<double*>(stats_r.value());

    const size_t rgb_bytes = static_cast<size_t>(H_img * W_img * 3);
    auto rgb_dev_r = arena.allocate_scratch(rgb_bytes, 256);
    auto x_in_r = arena.allocate_scratch(static_cast<size_t>(H_img * W_img * 3) * sizeof(float), 256);
    auto x_a_r = arena.allocate_scratch(static_cast<size_t>(H_img * W_img * base_c) * sizeof(float), 256);
    auto x_b_r = arena.allocate_scratch(static_cast<size_t>((H_img / 2) * (W_img / 2) * (2 * base_c)) * sizeof(float), 256);
    if (!rgb_dev_r.ok() || !x_in_r.ok() || !x_a_r.ok() || !x_b_r.ok()) {
        return Status::Error(ErrorCode::OutOfMemory, "Flux2VaeEncoder activation scratch OOM");
    }

    CMOSS_CHECK_CUDA(cudaMemcpyAsync(rgb_dev_r.value(), rgb8_host, rgb_bytes, cudaMemcpyHostToDevice, stream));
    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_preprocess_rgb8_to_nhwc_f32(
        static_cast<const uint8_t*>(rgb_dev_r.value()), static_cast<float*>(x_in_r.value()),
        H_img * W_img * 3, stream));

    float* cur_buf = static_cast<float*>(x_a_r.value());
    float* alt_buf = static_cast<float*>(x_b_r.value());
    CMOSS_RETURN_IF_ERROR(run_conv3x3(
        conv_in_, static_cast<const float*>(x_in_r.value()), cur_buf, nullptr, H_img, W_img, arena, stream));

    int64_t cur_H = H_img;
    int64_t cur_W = W_img;
    for (int lvl = 0; lvl < 4; ++lvl) {
        const auto& level = down_[lvl];
        for (int b = 0; b < 2; ++b) {
            float* out_target = alt_buf;
            CMOSS_RETURN_IF_ERROR(run_resnet(
                level.blocks[b], cur_buf, out_target, cur_H, cur_W, stats_buf, arena, stream));
            if (out_target != cur_buf) {
                std::swap(cur_buf, alt_buf);
            }
        }
        if (level.has_downsample) {
            CMOSS_RETURN_IF_ERROR(run_conv3x3_downsample(
                level.downsample_conv, cur_buf, alt_buf, cur_H, cur_W, arena, stream));
            cur_H /= 2;
            cur_W /= 2;
            std::swap(cur_buf, alt_buf);
        }
    }

    // Mid blocks at (H_img/8, W_img/8) = (2*H_lat, 2*W_lat)
    {
        float* dummy = alt_buf;
        CMOSS_RETURN_IF_ERROR(run_resnet(mid_block_1_, cur_buf, dummy, cur_H, cur_W, stats_buf, arena, stream));
        CMOSS_RETURN_IF_ERROR(run_mid_attn(mid_attn_1_, cur_buf, cur_H, cur_W, stats_buf, arena, stream));
        CMOSS_RETURN_IF_ERROR(run_resnet(mid_block_2_, cur_buf, dummy, cur_H, cur_W, stats_buf, arena, stream));
    }

    const int64_t HW_mom = cur_H * cur_W;
    const int64_t mid_c = norm_out_.channels;
    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_group_norm_nhwc_f32(
        cur_buf, norm_out_.weight, norm_out_.bias, alt_buf, stats_buf,
        cur_H, cur_W, mid_c, 32, kGroupNormEps, true, stream));
    CMOSS_RETURN_IF_ERROR(run_conv3x3(conv_out_, alt_buf, cur_buf, nullptr, cur_H, cur_W, arena, stream));

    const float* moments_nhwc = cur_buf;
    if (quant_conv_.bias_f32) {
        CMOSS_RETURN_IF_ERROR(run_conv1x1(quant_conv_, cur_buf, alt_buf, nullptr, HW_mom, arena, stream));
        moments_nhwc = alt_buf;
    }

    const size_t lat_elems = static_cast<size_t>(128 * H_lat * W_lat);
    auto lat_dev_r = arena.allocate_scratch(lat_elems * sizeof(float), 256);
    if (!lat_dev_r.ok()) return lat_dev_r.status();

    CMOSS_RETURN_IF_ERROR(cuda_ops::vae_patchify_bn_norm_to_nchw_f32(
        moments_nhwc, 64, bn_mean_, bn_var_, bn_eps_,
        static_cast<float*>(lat_dev_r.value()), H_lat, W_lat, stream));

    out_latent_nchw.resize(lat_elems);
    CMOSS_CHECK_CUDA(cudaMemcpyAsync(
        out_latent_nchw.data(), lat_dev_r.value(), lat_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CMOSS_CHECK_CUDA(cudaStreamSynchronize(stream));

    CMOSS_LOG_INFO("Flux2VaeEncoder encoded ", W_img, "x", H_img, " -> [128,", H_lat, ",", W_lat, "] in ", timer.elapsed_ms(), " ms");
    return Status::Ok();
}

} // namespace cmoss
