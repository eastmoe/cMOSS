#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/format/safetensors.hpp"
#include "cmoss/memory/pinned_pool.hpp"
#include "cmoss/memory/prompt_cache.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/models/qwen35_tokenizer.hpp"
#include "cmoss/ops/gemm.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cmoss {

struct Qwen35Config {
    int64_t vocab_size = 248320;
    int64_t hidden_size = 4096;
    int64_t intermediate_size = 12288;
    int num_hidden_layers = 32;

    // Full attention (GatedAttention)
    int num_attention_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 256;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;

    // Linear attention (GatedDeltaNet)
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_head_dim = 128;
    int conv_kernel_size = 4;

    float rms_norm_eps = 1e-6f;
};

class Qwen35Encoder {
public:
    Qwen35Encoder() = default;

    Status load(
        const SafetensorsReader& reader,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr,
        const std::string& model_revision = {});

    Status encode_tokens(
        const std::vector<int32_t>& token_ids,
        VramArena& arena,
        PinnedStagingPool& staging,
        std::vector<float>& out_hidden_states,
        cudaStream_t stream = nullptr) const;

    Status encode_prompt_cached(
        const Qwen35Tokenizer& tokenizer,
        PromptEmbeddingCache& cache,
        const std::string& prompt,
        VramArena& arena,
        PinnedStagingPool& staging,
        CachedEmbedding& out_embedding,
        bool& out_cache_hit,
        cudaStream_t stream = nullptr) const;

    const Qwen35Config& config() const { return cfg_; }
    size_t loaded_vram_bytes() const { return loaded_vram_bytes_; }
    size_t loaded_tensor_count() const { return loaded_tensor_count_; }
    const std::string& encoder_id() const { return encoder_id_; }

private:
    struct DeltaNetWeights {
        const void* in_proj_qkv = nullptr; // [8192, 4096] F16
        const void* in_proj_z = nullptr;   // [4096, 4096] F16
        const void* in_proj_a = nullptr;   // [32, 4096] F16
        const void* in_proj_b = nullptr;   // [32, 4096] F16
        const void* out_proj = nullptr;    // [4096, 4096] F16
        const void* conv1d = nullptr;      // [8192, 1, 4] F16
        const void* dt_bias = nullptr;     // [32] F16
        const float* a_log = nullptr;      // [32] F32
        const float* norm = nullptr;       // [128] F32
    };

    struct FullAttnWeights {
        const void* q_proj = nullptr;      // [8192, 4096] F16
        const void* k_proj = nullptr;      // [1024, 4096] F16
        const void* v_proj = nullptr;      // [1024, 4096] F16
        const void* o_proj = nullptr;      // [4096, 4096] F16
        const void* q_norm = nullptr;      // [256] F16
        const void* k_norm = nullptr;      // [256] F16
    };

    struct LayerWeights {
        bool is_full_attention = false;
        const void* input_layernorm = nullptr;          // [4096] F16
        const void* post_attention_layernorm = nullptr; // [4096] F16
        const void* mlp_gate = nullptr;                 // [12288, 4096] F16
        const void* mlp_up = nullptr;                   // [12288, 4096] F16
        const void* mlp_down = nullptr;                 // [4096, 12288] F16
        DeltaNetWeights linear_attn;
        FullAttnWeights self_attn;
    };

    Qwen35Config cfg_;
    CublasGemmContext gemm_;
    std::string encoder_id_;

    const uint8_t* embed_tokens_host_ = nullptr;
    DType embed_tokens_dtype_ = DType::F16;
    const void* final_norm_ = nullptr;

    std::vector<LayerWeights> layers_;
    size_t loaded_vram_bytes_ = 0;
    size_t loaded_tensor_count_ = 0;
};

} // namespace cmoss
