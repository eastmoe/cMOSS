#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/memory/prompt_cache.hpp"
#include "cmoss/memory/host_model_cache.hpp"
#include "cmoss/models/flux2_vae.hpp"
#include "cmoss/sampling/sampler.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cmoss {

// Aligns pixel dimension to nearest multiple of 32 clamped in [512, 4096].
int align_resolution_32(int v);

struct LoraSpec {
    std::string path;
    float strength = 1.0f;
};

struct ReferenceImageInput {
    std::vector<uint8_t> rgb8;
    int width = 0;
    int height = 0;
};

struct GenerateRequest {
    std::string text_encoder_path;
    std::string dit_path;
    std::string vae_path;
    std::vector<LoraSpec> loras;

    std::string mode = "t2i";          // "t2i" | "edit"
    std::string edit_purpose;          // "edit" | "reference" | "custom"
    EditFormat edit_format = EditFormat::MossImageEdit;
    LoraSpec edit_lora;
    std::vector<ReferenceImageInput> ref_images;

    std::string positive_prompt;
    std::string quality_prompt;
    std::string negative_prompt;

    int width = 1024;
    int height = 1024;

    SamplingConfig sampling;
    VaeDecodeOptions vae_opts;
    VaePrecision vae_precision = VaePrecision::Mixed;
    DiTOptions dit_opts;
    HostModelPolicy host_model_policy = HostModelPolicy::FullRam;

    std::string output_path;          // Optional; if empty, writes to output_root/YYYY-MM-DD/YYYYMMDD_HHMMSS_<seed>.png
    std::string output_root = "outputs";
    double vram_budget_gb = 0.0;      // 0 = auto (up to 24 GiB with device-dependent headroom)
};

struct GenerateResult {
    std::string output_path;
    int aligned_width = 0;
    int aligned_height = 0;
    bool used_tiled_vae = false;
    bool text_encoder_cache_hit = false;
    bool dit_gpu_cache_hit = false;
    double te_ms = 0.0;
    double dit_ms = 0.0;
    double vae_ms = 0.0;
    double total_ms = 0.0;
    double dit_load_ms = 0.0;
    double vae_load_ms = 0.0;
    size_t dit_graph_replays = 0;
    size_t cached_host_model_bytes = 0;
    size_t te_peak_vram = 0;
    size_t dit_peak_vram = 0;
    size_t vae_peak_vram = 0;
    std::string cmoss_meta_json;
};

enum class PipelineStage {
    EncodingReferenceImages = 0,
    LoadingTextEncoder,
    EncodingPrompts,
    LoadingDiT,
    Sampling,
    LoadingVAE,
    DecodingVAE,
    SavingImage,
    PreparingReferenceCache
};

using StageCallback = std::function<bool(PipelineStage stage, const std::string& detail)>;

class MossPipeline {
public:
    explicit MossPipeline(bool keep_dit_on_gpu = false, bool ram_unique = false, bool tea_cache = true)
        : prompt_cache_(64, 512ULL * 1024 * 1024), keep_dit_on_gpu_(keep_dit_on_gpu),
          ram_unique_(ram_unique), tea_cache_(tea_cache) {}

    Status generate(
        const GenerateRequest& req,
        GenerateResult& out,
        StepCallback step_cb = nullptr,
        StageCallback stage_cb = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    PromptEmbeddingCache& prompt_cache() { return prompt_cache_; }
    size_t prompt_cache_entries() const { return prompt_cache_.size(); }
    size_t cached_host_model_bytes() const { return host_models_.resident_bytes(); }

private:
    struct ResidentDiT {
        ResidentDiT(VramArena&& arena, DiTOptions opts, std::string model_path, std::string model_revision, std::string lora_sig)
            : weights(std::move(arena)), model(opts), options(opts),
              path(std::move(model_path)), revision(std::move(model_revision)),
              lora_signature(std::move(lora_sig)) {}

        VramArena weights;
        MossDiT model;
        DiTOptions options;
        std::string path;
        std::string revision;
        std::string lora_signature;
    };

    PromptEmbeddingCache prompt_cache_;
    HostModelCache host_models_;
    bool keep_dit_on_gpu_;
    bool ram_unique_;
    bool tea_cache_;
    std::unique_ptr<ResidentDiT> resident_dit_;
};

} // namespace cmoss
