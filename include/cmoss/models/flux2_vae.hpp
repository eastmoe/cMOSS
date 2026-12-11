#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/format/safetensors.hpp"
#include "cmoss/memory/pinned_pool.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/ops/gemm.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cmoss {

enum class VaePrecision { Mixed, Float32, DualFloat16 };

struct VaeDecodeOptions {
    bool auto_tile = true;
    bool force_tiled = false;
    int64_t auto_tile_pixel_threshold = 1536LL * 1536LL;
    int64_t tile_latent = 48;
    int64_t tile_overlap = 16;
};

class Flux2VaeDecoder {
public:
    explicit Flux2VaeDecoder(VaePrecision precision = VaePrecision::Mixed) : precision_(precision) {}

    Status load(
        const SafetensorsReader& reader,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr);

    // Decodes latent_nchw_host [128, H_lat, W_lat] to raw NHWC float32 [16*H_lat, 16*W_lat, 3] in [-1, 1] range.
    Status decode_raw_f32(
        const float* latent_nchw_host,
        int64_t H_lat,
        int64_t W_lat,
        VramArena& arena,
        std::vector<float>& out_rgb_nhwc_f32,
        bool& out_used_tiled,
        const VaeDecodeOptions& opts = {},
        cudaStream_t stream = nullptr) const;

    // Decodes latent_nchw_host [128, H_lat, W_lat] to RGB uint8 [16*H_lat, 16*W_lat, 3] in [0, 255].
    Status decode_to_rgb8(
        const float* latent_nchw_host,
        int64_t H_lat,
        int64_t W_lat,
        VramArena& arena,
        std::vector<uint8_t>& out_rgb8,
        bool& out_used_tiled,
        const VaeDecodeOptions& opts = {},
        cudaStream_t stream = nullptr) const;

    // Fast CPU Latent-to-RGB preview projection using Flux2 latent_rgb_factors (outputs [2*H_lat, 2*W_lat, 3]).
    static void project_latent_to_rgb8(
        const float* latent_nchw,
        int64_t H_lat,
        int64_t W_lat,
        std::vector<uint8_t>& out_rgb8,
        int64_t& out_h,
        int64_t& out_w);

    size_t loaded_vram_bytes() const { return loaded_vram_bytes_; }
    size_t loaded_tensor_count() const { return loaded_tensor_count_; }

private:
    struct NormWeights {
        const float* weight = nullptr;
        const float* bias = nullptr;
        int64_t channels = 0;
    };

    struct ConvWeights {
        const float* weight_f32 = nullptr; // [C_out, kH, kW, C_in]
        const float* bias_f32 = nullptr;    // [C_out]
        bool sensitive = false;           // post_quant_conv and conv_out
        int64_t out_channels = 0;
        int64_t in_channels = 0;
        int kernel_size = 3;
    };

    struct ResnetWeights {
        NormWeights norm1;
        ConvWeights conv1;
        NormWeights norm2;
        ConvWeights conv2;
        bool has_shortcut = false;
        ConvWeights nin_shortcut;
    };

    struct AttnWeights {
        NormWeights norm;
        ConvWeights q;
        ConvWeights k;
        ConvWeights v;
        ConvWeights proj_out;
    };

    struct UpLevelWeights {
        ResnetWeights blocks[3];
        bool has_upsample = false;
        ConvWeights upsample_conv;
    };

    Status decode_tile_raw_f32(
        const float* tile_latent_nchw_host,
        int64_t H_lat,
        int64_t W_lat,
        VramArena& arena,
        std::vector<float>& out_rgb_nhwc_f32,
        cudaStream_t stream) const;

    Status run_conv3x3(
        const ConvWeights& conv,
        const float* x_nhwc,
        float* y_nhwc,
        const float* residual_nhwc,
        int64_t H_in,
        int64_t W_in,
        bool upsample_2x,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_conv1x1(
        const ConvWeights& conv,
        const float* x_nhwc,
        float* y_nhwc,
        const float* residual_nhwc,
        int64_t num_pixels,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_resnet(
        const ResnetWeights& rb,
        float* x_nhwc,
        float*& out_nhwc,
        int64_t H,
        int64_t W,
        double* stats_buf,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_mid_attn(
        const AttnWeights& attn,
        float* x_nhwc,
        int64_t H,
        int64_t W,
        double* stats_buf,
        VramArena& arena,
        cudaStream_t stream) const;

    GemmContext gemm_;
    VaePrecision precision_;
    size_t loaded_vram_bytes_ = 0;
    size_t loaded_tensor_count_ = 0;

    const float* bn_mean_ = nullptr; // [128]
    const float* bn_var_ = nullptr;  // [128]
    float bn_eps_ = 1e-4f;

    ConvWeights post_quant_conv_;
    ConvWeights conv_in_;
    ResnetWeights mid_block_1_;
    AttnWeights mid_attn_1_;
    ResnetWeights mid_block_2_;
    UpLevelWeights up_[4];
    NormWeights norm_out_;
    ConvWeights conv_out_;
};

class Flux2VaeEncoder {
public:
    explicit Flux2VaeEncoder(VaePrecision precision = VaePrecision::Mixed) : precision_(precision) {}

    Status load(
        const SafetensorsReader& reader,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr);

    // Encodes tightly packed RGB uint8 [H_img, W_img, 3] (H_img % 16 == 0, W_img % 16 == 0)
    // to normalized FLUX.2 latent [128, H_img / 16, W_img / 16] on host.
    Status encode_rgb8(
        const uint8_t* rgb8_host,
        int64_t H_img,
        int64_t W_img,
        VramArena& arena,
        std::vector<float>& out_latent_nchw,
        cudaStream_t stream = nullptr) const;

    size_t loaded_vram_bytes() const { return loaded_vram_bytes_; }
    size_t loaded_tensor_count() const { return loaded_tensor_count_; }

private:
    struct NormWeights {
        const float* weight = nullptr;
        const float* bias = nullptr;
        int64_t channels = 0;
    };

    struct ConvWeights {
        const float* weight_f32 = nullptr;
        const float* bias_f32 = nullptr;
        bool sensitive = false;
        int64_t out_channels = 0;
        int64_t in_channels = 0;
        int kernel_size = 3;
    };

    struct ResnetWeights {
        NormWeights norm1;
        ConvWeights conv1;
        NormWeights norm2;
        ConvWeights conv2;
        bool has_shortcut = false;
        ConvWeights nin_shortcut;
    };

    struct AttnWeights {
        NormWeights norm;
        ConvWeights q;
        ConvWeights k;
        ConvWeights v;
        ConvWeights proj_out;
    };

    struct DownLevelWeights {
        ResnetWeights blocks[2];
        bool has_downsample = false;
        ConvWeights downsample_conv;
    };

    Status run_conv3x3(
        const ConvWeights& conv,
        const float* x_nhwc,
        float* y_nhwc,
        const float* residual_nhwc,
        int64_t H_in,
        int64_t W_in,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_conv3x3_downsample(
        const ConvWeights& conv,
        const float* x_nhwc,
        float* y_nhwc,
        int64_t H_in,
        int64_t W_in,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_conv1x1(
        const ConvWeights& conv,
        const float* x_nhwc,
        float* y_nhwc,
        const float* residual_nhwc,
        int64_t num_pixels,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_resnet(
        const ResnetWeights& rb,
        float* x_nhwc,
        float*& out_nhwc,
        int64_t H,
        int64_t W,
        double* stats_buf,
        VramArena& arena,
        cudaStream_t stream) const;

    Status run_mid_attn(
        const AttnWeights& attn,
        float* x_nhwc,
        int64_t H,
        int64_t W,
        double* stats_buf,
        VramArena& arena,
        cudaStream_t stream) const;

    GemmContext gemm_;
    VaePrecision precision_;
    size_t loaded_vram_bytes_ = 0;
    size_t loaded_tensor_count_ = 0;

    const float* bn_mean_ = nullptr; // [128]
    const float* bn_var_ = nullptr;  // [128]
    float bn_eps_ = 1e-4f;

    ConvWeights conv_in_;
    DownLevelWeights down_[4];
    ResnetWeights mid_block_1_;
    AttnWeights mid_attn_1_;
    ResnetWeights mid_block_2_;
    NormWeights norm_out_;
    ConvWeights conv_out_;
    ConvWeights quant_conv_;
};

} // namespace cmoss
