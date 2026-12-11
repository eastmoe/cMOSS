#include "cmoss/pipeline/moss_pipeline.hpp"
#include "cmoss/core/version.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/core/profiler.hpp"
#include "cmoss/format/lora.hpp"
#include "cmoss/format/png_io.hpp"
#include "cmoss/format/safetensors.hpp"
#include "cmoss/memory/pinned_pool.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/models/moss_dit.hpp"
#include "cmoss/models/qwen35_encoder.hpp"
#include "cmoss/models/qwen35_tokenizer.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace cmoss {

int align_resolution_32(int v) {
    const int rounded = ((v + 16) / 32) * 32;
    return std::clamp(rounded, 512, 4096);
}

namespace {

std::string format_local_date() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_local{};
    localtime_s(&tm_local, &tt);
    std::ostringstream oss;
    oss << std::put_time(&tm_local, "%Y-%m-%d");
    return oss.str();
}

std::string format_local_timestamp_compact() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_local{};
    localtime_s(&tm_local, &tt);
    std::ostringstream oss;
    oss << std::put_time(&tm_local, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string format_iso_utc() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    gmtime_s(&tm_utc, &tt);
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

std::string sampler_name(SamplerType t) {
    switch (t) {
        case SamplerType::Euler: return "euler";
        case SamplerType::ErSde: return "er_sde";
        case SamplerType::Lcm: return "lcm";
    }
    return "euler";
}

std::string scheduler_name(SchedulerType t) {
    switch (t) {
        case SchedulerType::Simple: return "simple";
        case SchedulerType::SgmUniform: return "sgm_uniform";
    }
    return "simple";
}

std::string dual_cfg_style_name(DualCfgStyle s) {
    switch (s) {
        case DualCfgStyle::Regular: return "regular";
        case DualCfgStyle::Nested: return "nested";
    }
    return "regular";
}

std::string edit_format_name(EditFormat f) {
    switch (f) {
        case EditFormat::MossImageEdit: return "moss_image_edit";
        case EditFormat::AiToolkit: return "ai_toolkit";
        case EditFormat::AiToolkitNoKvCache: return "ai_toolkit_no_kv";
    }
    return "moss_image_edit";
}

std::string build_lora_signature(const std::vector<LoraSpec>& loras) {
    if (loras.empty()) return {};
    std::ostringstream oss;
    for (const auto& l : loras) {
        if (l.path.empty()) continue;
        std::error_code ec;
        const std::filesystem::path p(std::u8string(l.path.begin(), l.path.end()));
        const auto sz = std::filesystem::file_size(p, ec);
        const auto mtime = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
        oss << l.path << "|" << sz << "|" << mtime << "|" << std::fixed << std::setprecision(4) << l.strength << ";";
    }
    return oss.str();
}

Result<size_t> available_vram(double budget_gb, size_t resident_bytes) {
    constexpr size_t gib = 1ULL << 30;
    size_t free_bytes = 0, total_bytes = 0;
    CMOSS_RETURN_IF_ERROR(VramArena::query_vram_info(free_bytes, total_bytes));
    const size_t limit = budget_gb > 0.0
        ? static_cast<size_t>(std::min(budget_gb * gib, static_cast<double>(total_bytes)))
        : 24 * gib;
    if (resident_bytes >= limit || free_bytes < 2) {
        return Status::Error(ErrorCode::OutOfMemory, "No VRAM available within the configured budget");
    }
    // Leave room for the driver and allocations outside the arena. A fixed 2 GiB
    // reserve on an 8 GiB card can leave less space than the INT8 DiT weights alone.
    const size_t reserve = std::min({2 * gib, total_bytes / 16, free_bytes / 8});
    return std::min(limit - resident_bytes, free_bytes - reserve);
}

Result<VramArena> create_workspace(double budget_gb, size_t resident_bytes) {
    auto capacity = available_vram(budget_gb, resident_bytes);
    if (!capacity.ok()) return capacity.status();
    constexpr size_t gib = 1ULL << 30;
    constexpr size_t small_step = 128ULL << 20;
    for (size_t bytes = capacity.value();;) {
        auto arena = VramArena::create(bytes);
        // WDDM can refuse one large allocation even when cudaMemGetInfo reports space.
        if (arena.ok() || arena.status().code() != ErrorCode::OutOfMemory || bytes <= gib) {
            return arena;
        }
        // Preserve headroom for activations on small cards when the first allocation fails.
        const bool near_small_limit = capacity.value() + resident_bytes <= 8 * gib && capacity.value() - bytes < gib;
        const size_t step = near_small_limit ? small_step : bytes / 8;
        bytes = std::max(gib, bytes - step);
    }
}

bool is_gguf_path(const std::string& path) {
    auto ext = std::filesystem::path(std::u8string(path.begin(), path.end())).extension().u8string();
    for (auto& c : ext) c = static_cast<char8_t>(std::tolower(static_cast<unsigned char>(c)));
    return ext == u8".gguf";
}

} // namespace

Status MossPipeline::generate(
    const GenerateRequest& req,
    GenerateResult& out,
    StepCallback step_cb,
    StageCallback stage_cb,
    const std::atomic<bool>* cancel_flag) {
    ScopedTimer total_timer;
    out = GenerateResult{};

    auto check_cancel = [&]() -> Status {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            return Status::Error(ErrorCode::Cancelled, "Generation cancelled");
        }
        return Status::Ok();
    };
    auto check_stage = [&](PipelineStage stage, const std::string& detail) -> Status {
        CMOSS_RETURN_IF_ERROR(check_cancel());
        if (stage_cb && !stage_cb(stage, detail)) {
            return Status::Error(ErrorCode::Cancelled, "Generation cancelled");
        }
        return Status::Ok();
    };

    if (req.text_encoder_path.empty() || req.dit_path.empty() || req.vae_path.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "text_encoder_path, dit_path, and vae_path are required");
    }

    auto disp_res = SMDispatcher::create(0);
    if (!disp_res.ok()) return disp_res.status();
    const std::string backend_tag = arch_backend_name(disp_res.value().device_info().backend);

    out.aligned_width = align_resolution_32(req.width);
    out.aligned_height = align_resolution_32(req.height);
    const int64_t H_lat = out.aligned_height / 16;
    const int64_t W_lat = out.aligned_width / 16;

    std::vector<LoraSpec> effective_loras;
    if (!req.edit_lora.path.empty()) {
        effective_loras.push_back(req.edit_lora);
    }
    for (const auto& lspec : req.loras) {
        if (!lspec.path.empty()) {
            effective_loras.push_back(lspec);
        }
    }
    const std::string lora_sig = build_lora_signature(effective_loras);

    auto dit_opts = req.dit_opts;
    dit_opts.lora_fp32_bypass = dit_opts.lora_fp32_bypass || effective_loras.size() > 1;
    const auto host_policy = ram_unique_ ? HostModelPolicy::OnDemandMmap : req.host_model_policy;
    const bool can_cache_dit = keep_dit_on_gpu_;
    if (resident_dit_ &&
        (!can_cache_dit || resident_dit_->path != req.dit_path ||
         resident_dit_->options != dit_opts || resident_dit_->lora_signature != lora_sig)) {
        resident_dit_.reset();
    }

    auto resident_bytes = [&]() -> size_t {
        return resident_dit_ ? resident_dit_->weights.capacity_bytes() : 0;
    };
    auto with_workspace = [&](const char* name, const auto& run) -> Status {
        const size_t resident = resident_bytes();
        auto result = create_workspace(req.vram_budget_gb, resident);
        if (!result.ok()) return result.status();
        auto arena = std::move(result).value();
        constexpr double gib = 1ULL << 30;
        CMOSS_LOG_INFO(name, ": arena capacity ", arena.capacity_bytes() / gib,
                       " GiB, resident DiT weights ", resident / gib, " GiB");
        return run(arena);
    };
    auto run_stage = [&](const char* name, const auto& run) -> Status {
        auto status = with_workspace(name, run);
        if (status.code() == ErrorCode::OutOfMemory && resident_dit_) {
            CMOSS_LOG_INFO(name, ": releasing resident DiT weights and retrying after OOM");
            resident_dit_.reset();
            status = with_workspace(name, run);
        }
        if (!status.ok() && status.code() != ErrorCode::Cancelled) {
            return Status::Error(status.code(), std::string(name) + ": " + status.message());
        }
        return status;
    };

    auto staging_res = PinnedStagingPool::create(128ULL * 1024 * 1024);
    if (!staging_res.ok()) return staging_res.status();
    auto staging = std::move(staging_res).value();

    // -------------------------------------------------------------------------
    // Stage 0: Optional Reference Image VAE Encoding (Edit Mode)
    // -------------------------------------------------------------------------
    std::vector<ReferenceLatent> ref_latents;
    if (!req.ref_images.empty()) {
        ScopedNvtxRange range("Stage 0 Reference VAE Encode");
        CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::EncodingReferenceImages, "Encoding reference images with FLUX.2 VAE"));
        auto vae_src = host_models_.open(req.vae_path, host_policy);
        if (!vae_src.ok()) return vae_src.status();

        CMOSS_RETURN_IF_ERROR(run_stage("Reference VAE Encoder", [&](VramArena& arena) -> Status {
            Flux2VaeEncoder encoder(req.vae_precision);
            if (!vae_src.value().reader) {
                auto reopened = host_models_.open(req.vae_path, host_policy);
                if (!reopened.ok()) return reopened.status();
                vae_src.value().reader = std::move(reopened.value().reader);
            }
            CMOSS_RETURN_IF_ERROR(encoder.load(*vae_src.value().reader, arena, staging));
            if (ram_unique_) vae_src.value().reader.reset();

            ref_latents.reserve(req.ref_images.size());
            for (const auto& img : req.ref_images) {
                CMOSS_RETURN_IF_ERROR(check_cancel());
                if (img.width <= 0 || img.height <= 0 ||
                    img.rgb8.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3) {
                    return Status::Error(ErrorCode::InvalidArgument, "Invalid reference image buffer");
                }
                int target_w = img.width;
                int target_h = img.height;
                const double pixels = static_cast<double>(target_w) * static_cast<double>(target_h);
                constexpr double kMaxRefPixels = 1024.0 * 1024.0;
                if (pixels > kMaxRefPixels) {
                    const double scale = std::sqrt(kMaxRefPixels / pixels);
                    target_w = static_cast<int>(std::round(target_w * scale));
                    target_h = static_cast<int>(std::round(target_h * scale));
                }
                target_w = align_resolution_16(target_w);
                target_h = align_resolution_16(target_h);

                std::vector<uint8_t> resized;
                const uint8_t* rgb_ptr = img.rgb8.data();
                if (target_w != img.width || target_h != img.height) {
                    CMOSS_RETURN_IF_ERROR(resize_rgb8_bicubic(
                        img.rgb8.data(), img.width, img.height, target_w, target_h, resized));
                    rgb_ptr = resized.data();
                }

                ReferenceLatent rl;
                rl.H_lat = target_h / 16;
                rl.W_lat = target_w / 16;
                CMOSS_RETURN_IF_ERROR(encoder.encode_rgb8(rgb_ptr, target_h, target_w, arena, rl.nchw));
                ref_latents.push_back(std::move(rl));
            }
            return Status::Ok();
        }));
    }

    // Determine which conditioning branches are needed
    const bool use_dual = req.sampling.use_dual_cfg;
    const bool prune_neg = use_dual
        ? ((req.sampling.dual_cfg_style == DualCfgStyle::Regular) && (std::fabs(req.sampling.cfg_qual - 1.0f) < 1e-5f))
        : (std::fabs(req.sampling.cfg_desc - 1.0f) < 1e-5f);
    const bool prune_qual = use_dual
        ? (prune_neg && (std::fabs(req.sampling.cfg_desc - 1.0f) < 1e-5f))
        : true;
    const bool need_qual = use_dual && !prune_qual;
    const bool need_neg = !prune_neg;

    // -------------------------------------------------------------------------
    // Stage 1: Qwen3.5-9B Text Encoder
    // -------------------------------------------------------------------------
    CachedEmbedding emb_pos, emb_qual, emb_neg;
    {
        ScopedNvtxRange range("Stage 1 Qwen3.5 TE");
        ScopedTimer te_timer;
        CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::LoadingTextEncoder, "Loading Qwen3.5-9B Text Encoder"));
        auto te_st_res = host_models_.open(req.text_encoder_path, host_policy);
        if (!te_st_res.ok()) return te_st_res.status();
        const auto& te_reader = *te_st_res.value().reader;
        auto tok_res = Qwen35Tokenizer::load_from_safetensors(te_reader);
        if (!tok_res.ok()) return tok_res.status();
        const auto& tok = tok_res.value();

        const auto& te_id = te_st_res.value().revision;
        const bool hit_pos = prompt_cache_.get(PromptEmbeddingCache::make_key(te_id, tok.apply_moss_template(req.positive_prompt)), emb_pos);
        const bool hit_qual = !need_qual || prompt_cache_.get(PromptEmbeddingCache::make_key(te_id, tok.apply_moss_template(req.quality_prompt)), emb_qual);
        const bool hit_neg = !need_neg || prompt_cache_.get(PromptEmbeddingCache::make_key(te_id, tok.apply_moss_template(req.negative_prompt)), emb_neg);

        if (hit_pos && hit_qual && hit_neg) {
            out.text_encoder_cache_hit = true;
            CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::EncodingPrompts, "Prompt embedding cache hit"));
        } else {
            out.text_encoder_cache_hit = false;
            CMOSS_RETURN_IF_ERROR(run_stage("Text encoder", [&](VramArena& arena) -> Status {
                CMOSS_RETURN_IF_ERROR(check_cancel());
                Qwen35Encoder encoder;
                CMOSS_RETURN_IF_ERROR(encoder.load(te_reader, arena, staging, nullptr, te_id, cancel_flag));
                CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::EncodingPrompts, "Encoding prompts"));
                bool dummy_hit = false;
                if (!hit_pos) {
                    CMOSS_RETURN_IF_ERROR(encoder.encode_prompt_cached(tok, prompt_cache_, req.positive_prompt, arena, staging, emb_pos, dummy_hit));
                }
                if (need_qual && !hit_qual) {
                    CMOSS_RETURN_IF_ERROR(check_cancel());
                    CMOSS_RETURN_IF_ERROR(encoder.encode_prompt_cached(tok, prompt_cache_, req.quality_prompt, arena, staging, emb_qual, dummy_hit));
                }
                if (need_neg && !hit_neg) {
                    CMOSS_RETURN_IF_ERROR(check_cancel());
                    CMOSS_RETURN_IF_ERROR(encoder.encode_prompt_cached(tok, prompt_cache_, req.negative_prompt, arena, staging, emb_neg, dummy_hit));
                }
                out.te_peak_vram = resident_bytes() + arena.peak_used_bytes();
                return Status::Ok();
            }));
        }
        out.te_ms = te_timer.elapsed_ms();
    }

    // -------------------------------------------------------------------------
    // Stage 2: MOSS-Image 5B DiT + Flow Matching Sampling (TE arena has been freed)
    // -------------------------------------------------------------------------
    std::vector<float> latent_nchw;
    {
        ScopedNvtxRange range("Stage 2 MOSS DiT");
        ScopedTimer dit_timer;
        CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::LoadingDiT, "Loading MOSS-Image 5B DiT"));
        auto run_dit = [&]<typename Reader>() -> Status {
            auto source = host_models_.open<Reader>(req.dit_path, host_policy);
            if (!source.ok()) return source.status();
            const auto& revision = source.value().revision;
            if (resident_dit_ && resident_dit_->revision != revision) resident_dit_.reset();
            const bool cache_hit = static_cast<bool>(resident_dit_);
            if (can_cache_dit && !resident_dit_) {
                // DiT keeps its stored weight dtype and uses 256-byte alignment for each tensor.
                const auto& reader = *source.value().reader;
                size_t extra_lora_bytes = 0;
                for (const auto& lspec : effective_loras) {
                    std::error_code lec;
                    const uint64_t lsz = std::filesystem::file_size(
                        std::filesystem::path(std::u8string(lspec.path.begin(), lspec.path.end())), lec);
                    extra_lora_bytes += (lsz > 0 ? static_cast<size_t>(lsz) * 2 + (32ULL << 20) : (256ULL << 20));
                }
                const size_t weight_bytes = reader.total_tensor_bytes() + reader.tensors().size() * 255 + extra_lora_bytes;
                auto capacity = available_vram(req.vram_budget_gb, 0);
                if (capacity.ok() && weight_bytes > 0 && weight_bytes < capacity.value()) {
                    auto weights = VramArena::create(weight_bytes);
                    if (weights.ok()) {
                        auto candidate = std::make_unique<ResidentDiT>(
                            std::move(weights).value(), dit_opts, req.dit_path, revision, lora_sig);
                        Status status = candidate->model.load(reader, candidate->weights, staging, nullptr, cancel_flag);
                        if (status.ok()) {
                            for (const auto& lspec : effective_loras) {
                                CMOSS_RETURN_IF_ERROR(check_cancel());
                                auto lres = LoraWeights::load_from_safetensors(lspec.path, lspec.strength);
                                if (!lres.ok()) { status = lres.status(); break; }
                                status = candidate->model.apply_lora(lres.value(), candidate->weights, staging, nullptr, cancel_flag);
                                if (!status.ok()) break;
                            }
                        }
                        if (status.ok()) resident_dit_ = std::move(candidate);
                        else if (status.code() != ErrorCode::OutOfMemory) return status;
                    } else if (weights.status().code() != ErrorCode::OutOfMemory) {
                        return weights.status();
                    }
                }
            }
            if (ram_unique_ && resident_dit_) source.value().reader.reset();

            ConditioningSet conds;
            conds.pos = emb_pos.data.data();
            conds.pos_len = emb_pos.seq_len;
            if (need_qual) {
                conds.qual = emb_qual.data.data();
                conds.qual_len = emb_qual.seq_len;
            }
            if (need_neg) {
                conds.neg = emb_neg.data.data();
                conds.neg_len = emb_neg.seq_len;
            }
            if (!ref_latents.empty()) {
                conds.ref_latents = &ref_latents;
                conds.edit_format = req.edit_format;
            }

            StepCallback wrapped_step_cb;
            if (step_cb || cancel_flag) {
                wrapped_step_cb = [&](int step, int total_steps, float sigma, const std::vector<float>& latent) -> bool {
                    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                        return false;
                    }
                    return step_cb ? step_cb(step, total_steps, sigma, latent) : true;
                };
            }

            auto sample = [&](MossDiT& dit, VramArena& arena) -> Status {
                out.dit_load_ms = dit_timer.elapsed_ms();
                if (conds.ref_latents && conds.edit_format != EditFormat::AiToolkitNoKvCache) {
                    CMOSS_RETURN_IF_ERROR(check_stage(
                        PipelineStage::PreparingReferenceCache, "Building reference-image attention cache"));
                }
                dit.set_graph_arena(&arena);
                struct ResetGraphArena {
                    MossDiT& dit;
                    ~ResetGraphArena() { dit.set_graph_arena(nullptr); }
                } reset_graph_arena{dit};
                CMOSS_RETURN_IF_ERROR(sample_flow_matching(
                    dit, conds, req.sampling, H_lat, W_lat, arena, latent_nchw, wrapped_step_cb,
                    nullptr, cancel_flag, [&]() {
                        return check_stage(PipelineStage::Sampling, "Flow Matching sampling");
                    }, tea_cache_));
                out.dit_peak_vram = resident_bytes() + arena.peak_used_bytes();
                out.dit_graph_replays = dit.graph_replays();
                return Status::Ok();
            };

            return run_stage("DiT", [&](VramArena& arena) -> Status {
                out.dit_gpu_cache_hit = resident_dit_ && cache_hit;
                if (resident_dit_) {
                    return sample(resident_dit_->model, arena);
                }
                MossDiT dit(dit_opts);
                // An OOM may evict the GPU copy after its file view has been closed.
                if (!source.value().reader) {
                    auto reopened = host_models_.open<Reader>(req.dit_path, host_policy);
                    if (!reopened.ok()) return reopened.status();
                    if (reopened.value().revision != revision) {
                        return Status::Error(ErrorCode::IoError, "DiT model changed while generating");
                    }
                    source.value().reader = std::move(reopened.value().reader);
                }
                CMOSS_RETURN_IF_ERROR(dit.load(*source.value().reader, arena, staging, nullptr, cancel_flag));
                if (ram_unique_) source.value().reader.reset();
                for (const auto& lspec : effective_loras) {
                    CMOSS_RETURN_IF_ERROR(check_cancel());
                    auto lres = LoraWeights::load_from_safetensors(lspec.path, lspec.strength);
                    if (!lres.ok()) return lres.status();
                    CMOSS_RETURN_IF_ERROR(dit.apply_lora(lres.value(), arena, staging, nullptr, cancel_flag));
                }
                return sample(dit, arena);
            });
        };
        CMOSS_RETURN_IF_ERROR(is_gguf_path(req.dit_path)
            ? run_dit.operator()<GgufReader>()
            : run_dit.operator()<SafetensorsReader>());
        out.dit_ms = dit_timer.elapsed_ms();
    }

    // -------------------------------------------------------------------------
    // Stage 3: FLUX.2 VAE Decoder + PNG Metadata Persistence
    // -------------------------------------------------------------------------
    std::vector<uint8_t> rgb8;
    {
        ScopedNvtxRange range("Stage 3 FLUX.2 VAE");
        ScopedTimer vae_timer;
        CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::LoadingVAE, "Loading FLUX.2 VAE"));
        auto source = host_models_.open(req.vae_path, host_policy);
        if (!source.ok()) return source.status();
        auto options = req.vae_opts;
        auto decode = [&](VramArena& arena) -> Status {
            Flux2VaeDecoder vae(req.vae_precision);
            if (!source.value().reader) {
                auto reopened = host_models_.open(req.vae_path, host_policy);
                if (!reopened.ok()) return reopened.status();
                if (reopened.value().revision != source.value().revision) {
                    return Status::Error(ErrorCode::IoError, "VAE model changed while generating");
                }
                source.value().reader = std::move(reopened.value().reader);
            }
            CMOSS_RETURN_IF_ERROR(vae.load(*source.value().reader, arena, staging));
            if (ram_unique_) source.value().reader.reset();
            out.vae_load_ms = vae_timer.elapsed_ms();
            CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::DecodingVAE, "Decoding latent with FLUX.2 VAE"));
            CMOSS_RETURN_IF_ERROR(vae.decode_to_rgb8(
                latent_nchw.data(), H_lat, W_lat, arena, rgb8, out.used_tiled_vae, options));
            out.vae_peak_vram = resident_bytes() + arena.peak_used_bytes();
            return Status::Ok();
        };
        auto status = run_stage("VAE", decode);
        if (status.code() == ErrorCode::OutOfMemory && options.tile_latent > 8 && std::max(H_lat, W_lat) > 8) {
            options.force_tiled = true;
            options.tile_latent = std::max<int64_t>(8, std::min(options.tile_latent, std::max(H_lat, W_lat)) / 2);
            CMOSS_LOG_INFO("VAE: retrying with tile size ", options.tile_latent, " after OOM");
            status = run_stage("VAE", decode);
        }
        CMOSS_RETURN_IF_ERROR(status);
        out.vae_ms = vae_timer.elapsed_ms();
    }
    out.cached_host_model_bytes = host_models_.resident_bytes();

    out.total_ms = total_timer.elapsed_ms();

    CMOSS_RETURN_IF_ERROR(check_stage(PipelineStage::SavingImage, "Writing PNG and metadata"));

    std::string dst_path = req.output_path;
    if (dst_path.empty()) {
        const std::string base = req.output_root + "/" + format_local_date() + "/" +
                                 format_local_timestamp_compact() + "_" + std::to_string(req.sampling.seed);
        dst_path = base + ".png";
        std::error_code ec;
        for (int suffix = 1; std::filesystem::exists(std::filesystem::path(std::u8string(dst_path.begin(), dst_path.end())), ec); ++suffix) {
            dst_path = base + "_" + std::to_string(suffix) + ".png";
        }
    }
    out.output_path = dst_path;

    auto fp_te = compute_file_fingerprint(req.text_encoder_path);
    auto fp_dit = compute_file_fingerprint(req.dit_path);
    auto fp_vae = compute_file_fingerprint(req.vae_path);

    nlohmann::json lora_arr = nlohmann::json::array();
    for (const auto& lspec : req.loras) {
        if (!lspec.path.empty()) {
            lora_arr.push_back({{"path", lspec.path}, {"strength", lspec.strength}});
        }
    }

    nlohmann::json meta = {
        {"engine", "cMOSS"},
        {"version", cmoss::kVersion},
        {"backend", backend_tag},
        {"mode", req.mode == "edit" ? "edit" : "t2i"},
        {"created_at_utc", format_iso_utc()},
        {"models", {
            {"text_encoder", {{"path", req.text_encoder_path}, {"fingerprint", fp_te.ok() ? fp_te.value() : ""}}},
            {"dit", {{"path", req.dit_path}, {"fingerprint", fp_dit.ok() ? fp_dit.value() : ""}}},
            {"vae", {{"path", req.vae_path}, {"fingerprint", fp_vae.ok() ? fp_vae.value() : ""}}}
        }},
        {"prompts", {
            {"positive", req.positive_prompt},
            {"quality", req.quality_prompt},
            {"negative", req.negative_prompt}
        }},
        {"dual_cfg", {
            {"enabled", req.sampling.use_dual_cfg},
            {"style", dual_cfg_style_name(req.sampling.dual_cfg_style)},
            {"cfg_desc", req.sampling.cfg_desc},
            {"cfg_qual", req.sampling.cfg_qual}
        }},
        {"sampling", {
            {"sampler", sampler_name(req.sampling.sampler)},
            {"scheduler", scheduler_name(req.sampling.scheduler)},
            {"steps", req.sampling.steps},
            {"seed", req.sampling.seed},
            {"skip_layers", req.sampling.skip_layers}
        }},
        {"resolution", {
            {"requested_width", req.width},
            {"requested_height", req.height},
            {"width", out.aligned_width},
            {"height", out.aligned_height},
            {"tiled_vae", out.used_tiled_vae}
        }},
        {"loras", lora_arr},
        {"precision", {
            {"text_encoder", "fp16-tc/fp32"},
            {"dit", "fp16-tc/fp32"},
            {"vae", req.vae_precision == VaePrecision::Float32 ? "fp32" :
                (req.vae_precision == VaePrecision::DualFloat16 ? "dual-fp16-tc/fp32" : "mixed-fp16-tc/fp32")}
        }},
        {"timings_ms", {
            {"text_encoder", out.te_ms},
            {"dit", out.dit_ms},
            {"vae", out.vae_ms},
            {"dit_load", out.dit_load_ms},
            {"vae_load", out.vae_load_ms},
            {"total", out.total_ms},
            {"te_cache_hit", out.text_encoder_cache_hit},
            {"dit_gpu_cache_hit", out.dit_gpu_cache_hit}
        }}
    };
    if (req.mode == "edit") {
        nlohmann::json edit_meta = {
            {"purpose", req.edit_purpose.empty() ? "edit" : req.edit_purpose},
            {"format", edit_format_name(req.edit_format)},
            {"ref_count", req.ref_images.size()}
        };
        if (!req.edit_lora.path.empty()) {
            edit_meta["lora"] = {
                {"path", req.edit_lora.path},
                {"strength", req.edit_lora.strength}
            };
        }
        meta["edit"] = std::move(edit_meta);
    }
    out.cmoss_meta_json = meta.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

    CMOSS_RETURN_IF_ERROR(write_png_rgb8(dst_path, out.aligned_width, out.aligned_height, rgb8.data(), out.cmoss_meta_json));
    CMOSS_LOG_INFO("Generated ", dst_path, " (", out.aligned_width, "x", out.aligned_height,
                   ", tiled=", out.used_tiled_vae, ") in ", out.total_ms, " ms");
    return Status::Ok();
}

} // namespace cmoss
