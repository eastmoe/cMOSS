#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/format/lora.hpp"
#include "cmoss/format/safetensors.hpp"
#include "cmoss/format/gguf.hpp"
#include "cmoss/memory/pinned_pool.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/ops/gemm.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <atomic>
#include <cstdint>
#include <list>
#include <string>
#include <vector>

namespace cmoss {

enum class DiTAttention { Reference, FlashMma };

enum class EditFormat {
    MossImageEdit = 0,
    AiToolkit,
    AiToolkitNoKvCache
};

struct ReferenceLatent {
    std::vector<float> nchw; // [128, H_lat, W_lat]
    int64_t H_lat = 0;
    int64_t W_lat = 0;
};

struct MossRefKvCache {
    int64_t ref_len = 0;
    EditFormat format = EditFormat::MossImageEdit;
    int64_t text_len_for_rope = 0;
    bool on_gpu = false;
    std::vector<const void*> k_gpu;               // per-layer [ref_len, dim] FP16 on arena
    std::vector<const void*> v_gpu;               // per-layer [ref_len, dim] FP16 on arena
    std::vector<std::vector<uint16_t>> k_host;    // per-layer [ref_len, dim] FP16 host fallback
    std::vector<std::vector<uint16_t>> v_host;    // per-layer [ref_len, dim] FP16 host fallback

    bool valid() const { return ref_len > 0 && (!k_gpu.empty() || !k_host.empty()); }
};

// Sampling-local state for one conditioning branch. Both buffers are arena-owned.
struct MossTeaCache {
    float* previous_input = nullptr;
    float* residual = nullptr;
    int evaluations = 0;
    int hits = 0;
    bool valid = false;
    int consecutive_hits = 0;
    float accumulated_distance = 0.0f;
    float distance_scale = 0.0f;
};

struct DiTOptions {
    DiTAttention attention = DiTAttention::FlashMma;
    bool cuda_graph = true;
    bool lora_fp32_bypass = false;
    bool cache_rope = true;
    bool fuse_situ = true;
    bool operator==(const DiTOptions&) const = default;
};

struct MossDiTConfig {
    int64_t dim = 3072;
    int64_t ffn_dim = 8192;
    int num_heads = 24;
    int head_dim = 128;
    int num_layers = 42;
    int64_t text_dim = 4096;
    int64_t latent_channels = 128;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
};

class MossDiT {
public:
    explicit MossDiT(DiTOptions options = {}) : options_(options) {}
    ~MossDiT();

    Status load(
        const SafetensorsReader& reader,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);
    Status load(
        const GgufReader& reader,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    Status apply_lora(
        const LoraWeights& lora,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    // Precomputes reference-image K/V prefix cache at t=0 across all 42 layers.
    Status build_ref_kv_cache(
        const std::vector<ReferenceLatent>& refs,
        EditFormat format,
        int64_t text_len_for_rope,
        VramArena& arena,
        MossRefKvCache& out_cache,
        cudaStream_t stream = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr) const;

    // Evaluates v = DiT(x, sigma, context).
    // latent_nchw: [1, 128, H_lat, W_lat] (host or device depending on io_on_device).
    // context_f32: [text_len, 4096] (host or device depending on io_on_device).
    // out_velocity_nchw: [1, 128, H_lat, W_lat] (host or device depending on io_on_device).
    Status forward(
        const float* latent_nchw,
        int64_t H_lat,
        int64_t W_lat,
        float sigma,
        const float* context_f32,
        int64_t text_len,
        const std::vector<int>& skip_layers,
        VramArena& arena,
        float* out_velocity_nchw,
        bool io_on_device = false,
        cudaStream_t stream = nullptr,
        const MossRefKvCache* ref_kv = nullptr,
        const std::vector<ReferenceLatent>* ref_latents_no_kv = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr,
        MossTeaCache* tea_cache = nullptr,
        bool force_refresh = false) const;

    const MossDiTConfig& config() const { return cfg_; }
    bool is_fused_qkv() const { return fused_qkv_; }
    bool has_int8_weights() const { return has_int8_weights_; }
    size_t loaded_vram_bytes() const { return loaded_vram_bytes_; }
    size_t loaded_tensor_count() const { return loaded_tensor_count_; }
    size_t lora_merged_count() const { return lora_merged_count_; }
    size_t lora_bypass_count() const { return lora_bypass_count_; }
    size_t graph_replays() const { return graph_replays_; }
    // A graph can only be replayed while the arena containing its scratch buffers is alive.
    void set_graph_arena(const VramArena* arena);

private:
    struct BypassAdapter {
        const float* down = nullptr; // [rank, in_dim]
        const float* up = nullptr;   // [out_dim, rank]
        int64_t rank = 0;
        int64_t in_dim = 0;
        int64_t out_dim = 0;
        int64_t col_offset = 0;
        float scale = 0.0f;
    };

    struct FloatVector {
        const void* data = nullptr;
        DType dtype = DType::F16;
    };

    struct LinearWeight {
        bool is_int8 = false;
        DType dtype = DType::F16;
        bool convrot = false;
        int convrot_groupsize = 256;
        int64_t out_features = 0;
        int64_t in_features = 0;
        void* weight_f16_mut = nullptr;
        const void* weight_non_native = nullptr;
        const int8_t* weight_i8 = nullptr;
        const uint8_t* weight_gguf = nullptr;
        GgmlType gguf_type = GgmlType::F32;
        const float* weight_scale = nullptr;
        FloatVector bias;
        std::vector<BypassAdapter> bypass_loras;
    };

    struct TextBlockWeights {
        FloatVector norm1;
        FloatVector norm2;
        FloatVector q_norm;
        FloatVector k_norm;
        LinearWeight qkv;
        LinearWeight proj;
        LinearWeight ffn_gate;
        LinearWeight ffn_up;
        LinearWeight ffn_down;
    };

    struct BlockWeights {
        FloatVector norm1;
        FloatVector norm2;
        FloatVector q_norm;
        FloatVector k_norm;
        LinearWeight qkv;
        LinearWeight q;
        LinearWeight k;
        LinearWeight v;
        LinearWeight o;
        LinearWeight ffn_up_gate;
        LinearWeight ffn_down;
    };

    struct ScratchContext {
        int64_t linear_chunk = 0;
        void* act_f16 = nullptr;
        float* row_scales = nullptr;
        void* unpacked_f16 = nullptr;
        float* weight_row_scales = nullptr;
        float* lora_tmp_f32 = nullptr;
        float* lora_delta_f32 = nullptr;
    };

    struct GraphKey {
        int64_t height, width, text_len;
        size_t scratch_mark, persistent_mark;
        bool tea_cache;
        std::vector<int> skip_layers;
        bool operator==(const GraphKey&) const = default;
    };

    struct GraphEntry {
        explicit GraphEntry(GraphKey key) : key(std::move(key)) {}
        ~GraphEntry() { if (exec) (void)cudaGraphExecDestroy(exec); }
        GraphEntry(const GraphEntry&) = delete;
        GraphEntry& operator=(const GraphEntry&) = delete;
        GraphKey key;
        cudaGraphExec_t exec = nullptr;
        bool capture_failed = false;
    };

    template <typename Lookup>
    Status load_weights(
        const Lookup& find_tensor,
        const std::unordered_map<std::string, ComfyQuantMeta>& cq_map,
        VramArena& arena,
        PinnedStagingPool& staging,
        cudaStream_t stream,
        const std::atomic<bool>* cancel_flag);

    Status run_linear(
        const LinearWeight& w,
        const float* x_f32,
        float* y_f32,
        int64_t M,
        ScratchContext& sc,
        cudaStream_t stream,
        bool input_situ = false) const;

    MossDiTConfig cfg_;
    DiTOptions options_;
    DiTFlashAttentionFn flash_attention_ = nullptr;
    cudaStream_t graph_stream_ = nullptr;
    const VramArena* graph_arena_ = nullptr;
    mutable std::list<GraphEntry> graphs_;
    mutable size_t graph_replays_ = 0;
    GemmContext gemm_;
    bool fused_qkv_ = false;
    bool has_int8_weights_ = false;
    size_t max_unpacked_elems_ = 0;
    size_t max_weight_rows_ = 0;
    size_t loaded_vram_bytes_ = 0;
    size_t loaded_tensor_count_ = 0;
    size_t lora_merged_count_ = 0;
    size_t lora_bypass_count_ = 0;
    size_t max_lora_rank_ = 0;
    size_t max_lora_out_ = 0;

    LinearWeight video_embedder_;
    LinearWeight text_proj_;
    TextBlockWeights text_blocks_[2];
    LinearWeight time_in_;
    LinearWeight time_out_;
    LinearWeight shared_mod_;
    LinearWeight head_mod_;
    std::vector<BlockWeights> blocks_;
    FloatVector final_norm_video_;
    LinearWeight final_linear_video_;
};

} // namespace cmoss
