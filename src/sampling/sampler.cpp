#include "cmoss/sampling/sampler.hpp"
#include "cmoss/core/logger.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace cmoss {

namespace {

void fill_gaussian(std::mt19937_64& rng, std::vector<float>& dst) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : dst) {
        v = dist(rng);
    }
}

float er_sde_noise_scaler(float x) {
    return x * (std::exp(std::pow(x, 0.3f)) + 10.0f);
}

float sigma_to_er_lambda(float sigma) {
    // CONST Flow: half_log_snr = -logit(sigma) = log((1 - sigma) / sigma)
    // er_lambda = exp(-half_log_snr) = sigma / (1 - sigma)
    const float s = std::clamp(sigma, 1e-6f, 1.0f - 1e-6f);
    return s / (1.0f - s);
}

struct ResolvedRefCaches {
    const MossRefKvCache* pos_kv = nullptr;
    const MossRefKvCache* qual_kv = nullptr;
    const MossRefKvCache* neg_kv = nullptr;
    const std::vector<ReferenceLatent>* no_kv_refs = nullptr;
};

struct TeaCaches {
    MossTeaCache pos, qual, neg;
    bool neg_uses_slg = false;
};

Status predict_denoised(
    const MossDiT& dit,
    const ConditioningSet& conds,
    const ResolvedRefCaches& ref_caches,
    const SamplingConfig& cfg,
    const FlowMatchSchedule& sched,
    const std::vector<float>& x_nchw,
    int64_t H_lat,
    int64_t W_lat,
    float sigma,
    VramArena& arena,
    std::vector<float>& out_denoised,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag,
    TeaCaches* tea,
    bool force_refresh) {
    const size_t n = x_nchw.size();
    const float sigma_start = sched.percent_to_sigma(cfg.slg_start_percent);
    const float sigma_end = sched.percent_to_sigma(cfg.slg_end_percent);
    const bool use_slg = !cfg.skip_layers.empty() && (sigma >= sigma_end && sigma <= sigma_start);
    const std::vector<int> empty_skip;

    if (!conds.pos || conds.pos_len <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Positive conditioning is required");
    }

    if (tea && tea->neg_uses_slg != use_slg) {
        tea->neg.valid = false;
        tea->neg.distance_scale = 0.0f;
        tea->neg_uses_slg = use_slg;
    }

    std::vector<float> v_pos(n, 0.0f);
    CMOSS_RETURN_IF_ERROR(dit.forward(
        x_nchw.data(), H_lat, W_lat, sigma, conds.pos, conds.pos_len,
        empty_skip, arena, v_pos.data(), false, stream, ref_caches.pos_kv, ref_caches.no_kv_refs,
        cancel_flag, tea ? &tea->pos : nullptr, force_refresh));

    std::vector<float> v_out(n, 0.0f);

    if (!cfg.use_dual_cfg) {
        const bool do_neg = (std::fabs(cfg.cfg_desc - 1.0f) > 1e-5f) && (conds.neg != nullptr && conds.neg_len > 0);
        if (!do_neg) {
            v_out = std::move(v_pos);
        } else {
            std::vector<float> v_neg(n, 0.0f);
            CMOSS_RETURN_IF_ERROR(dit.forward(
                x_nchw.data(), H_lat, W_lat, sigma, conds.neg, conds.neg_len,
                use_slg ? cfg.skip_layers : empty_skip, arena, v_neg.data(), false, stream,
                ref_caches.neg_kv, ref_caches.no_kv_refs, cancel_flag, tea ? &tea->neg : nullptr, force_refresh));
            for (size_t i = 0; i < n; ++i) {
                v_out[i] = v_neg[i] + cfg.cfg_desc * (v_pos[i] - v_neg[i]);
            }
        }
    } else {
        // Dual CFG: cond1 = pos, cond2 = qual, negative = neg
        const bool prune_neg = (cfg.dual_cfg_style == DualCfgStyle::Regular) && (std::fabs(cfg.cfg_qual - 1.0f) < 1e-5f);
        const bool prune_qual = prune_neg && (std::fabs(cfg.cfg_desc - 1.0f) < 1e-5f);

        if (prune_qual || !conds.qual || conds.qual_len <= 0) {
            v_out = std::move(v_pos);
        } else {
            std::vector<float> v_qual(n, 0.0f);
            CMOSS_RETURN_IF_ERROR(dit.forward(
                x_nchw.data(), H_lat, W_lat, sigma, conds.qual, conds.qual_len,
                empty_skip, arena, v_qual.data(), false, stream, ref_caches.qual_kv, ref_caches.no_kv_refs,
                cancel_flag, tea ? &tea->qual : nullptr, force_refresh));

            if (prune_neg || !conds.neg || conds.neg_len <= 0) {
                for (size_t i = 0; i < n; ++i) {
                    v_out[i] = v_qual[i] + cfg.cfg_desc * (v_pos[i] - v_qual[i]);
                }
            } else {
                std::vector<float> v_neg(n, 0.0f);
                CMOSS_RETURN_IF_ERROR(dit.forward(
                    x_nchw.data(), H_lat, W_lat, sigma, conds.neg, conds.neg_len,
                    use_slg ? cfg.skip_layers : empty_skip, arena, v_neg.data(), false, stream,
                    ref_caches.neg_kv, ref_caches.no_kv_refs, cancel_flag, tea ? &tea->neg : nullptr, force_refresh));

                if (cfg.dual_cfg_style == DualCfgStyle::Nested) {
                    for (size_t i = 0; i < n; ++i) {
                        const float pred_text = v_qual[i] + cfg.cfg_desc * (v_pos[i] - v_qual[i]);
                        v_out[i] = v_neg[i] + cfg.cfg_qual * (pred_text - v_neg[i]);
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        v_out[i] = v_neg[i] + cfg.cfg_qual * (v_qual[i] - v_neg[i]) + cfg.cfg_desc * (v_pos[i] - v_qual[i]);
                    }
                }
            }
        }
    }

    // CONST Flow: denoised = x - v * sigma
    out_denoised.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out_denoised[i] = x_nchw[i] - v_out[i] * sigma;
    }
    return Status::Ok();
}

} // namespace

Status sample_flow_matching(
    const MossDiT& dit,
    const ConditioningSet& conds,
    const SamplingConfig& cfg,
    int64_t H_lat,
    int64_t W_lat,
    VramArena& arena,
    std::vector<float>& out_latent_nchw,
    StepCallback callback,
    cudaStream_t stream,
    const std::atomic<bool>* cancel_flag,
    const std::function<Status()>& on_sampling_start,
    bool tea_cache) {
    const FlowMatchSchedule sched(5.0f, 1.0f, 1000);
    std::vector<float> sigmas = sched.generate_sigmas(cfg.scheduler, cfg.steps);
    if (sigmas.size() < 2) {
        return Status::Error(ErrorCode::InvalidArgument, "Steps must be >= 1");
    }

    const size_t arena_pmark = arena.persistent_mark();
    struct PersistentGuard {
        VramArena& a;
        size_t mark;
        ~PersistentGuard() { a.reset_persistent(mark); }
    } p_guard{arena, arena_pmark};

    MossRefKvCache kv_pos, kv_qual, kv_neg;
    ResolvedRefCaches ref_caches;
    if (conds.ref_latents && !conds.ref_latents->empty()) {
        if (conds.edit_format == EditFormat::AiToolkitNoKvCache) {
            ref_caches.no_kv_refs = conds.ref_latents;
        } else if (conds.edit_format == EditFormat::MossImageEdit) {
            CMOSS_RETURN_IF_ERROR(dit.build_ref_kv_cache(
                *conds.ref_latents, EditFormat::MossImageEdit, 0, arena, kv_pos, stream, cancel_flag));
            ref_caches.pos_kv = &kv_pos;
            ref_caches.qual_kv = &kv_pos;
            ref_caches.neg_kv = &kv_pos;
        } else {
            CMOSS_RETURN_IF_ERROR(dit.build_ref_kv_cache(
                *conds.ref_latents, EditFormat::AiToolkit, conds.pos_len, arena, kv_pos, stream, cancel_flag));
            ref_caches.pos_kv = &kv_pos;
            if (conds.qual && conds.qual_len > 0) {
                if (conds.qual_len == conds.pos_len) {
                    ref_caches.qual_kv = &kv_pos;
                } else {
                    CMOSS_RETURN_IF_ERROR(dit.build_ref_kv_cache(
                        *conds.ref_latents, EditFormat::AiToolkit, conds.qual_len, arena, kv_qual, stream, cancel_flag));
                    ref_caches.qual_kv = &kv_qual;
                }
            }
            if (conds.neg && conds.neg_len > 0) {
                if (conds.neg_len == conds.pos_len) {
                    ref_caches.neg_kv = &kv_pos;
                } else if (ref_caches.qual_kv == &kv_qual && conds.neg_len == conds.qual_len) {
                    ref_caches.neg_kv = &kv_qual;
                } else {
                    CMOSS_RETURN_IF_ERROR(dit.build_ref_kv_cache(
                        *conds.ref_latents, EditFormat::AiToolkit, conds.neg_len, arena, kv_neg, stream, cancel_flag));
                    ref_caches.neg_kv = &kv_neg;
                }
            }
        }
    }

    const size_t n = static_cast<size_t>(dit.config().latent_channels * H_lat * W_lat);
    std::mt19937_64 rng(cfg.seed);
    std::vector<float> x(n);
    fill_gaussian(rng, x);

    const int n_steps = static_cast<int>(sigmas.size()) - 1;
    constexpr int kWarmupSteps = 3;
    constexpr int kFinalSteps = 3;
    const auto cache_mark = arena.persistent_mark();
    TeaCaches caches;
    TeaCaches* tea = nullptr;
    if (tea_cache && n_steps > kWarmupSteps + kFinalSteps) {
        const bool has_qual = cfg.use_dual_cfg && conds.qual && conds.qual_len > 0;
        const bool has_neg = conds.neg && conds.neg_len > 0;
        const size_t elements = static_cast<size_t>(dit.config().dim * H_lat * W_lat);
        const size_t branches = 1 + static_cast<size_t>(has_qual) + static_cast<size_t>(has_neg);
        auto storage = arena.allocate_persistent(2 * branches * elements * sizeof(float));
        if (storage.ok()) {
            float* next = static_cast<float*>(storage.value());
            auto bind = [&](MossTeaCache& cache) {
                cache.previous_input = next;
                cache.residual = next + elements;
                next += 2 * elements;
            };
            bind(caches.pos);
            if (has_qual) bind(caches.qual);
            if (has_neg) bind(caches.neg);
            tea = &caches;
        } else if (storage.status().code() != ErrorCode::OutOfMemory) {
            return storage.status();
        } else {
            CMOSS_LOG_INFO("TeaCache disabled for this generation: insufficient workspace");
        }
    }

    std::vector<float> denoised(n);
    if (on_sampling_start) {
        CMOSS_RETURN_IF_ERROR(on_sampling_start());
    }
    auto predict = [&](int step, float sigma) {
        const bool force_refresh = step < kWarmupSteps || step >= n_steps - kFinalSteps;
        auto evaluate = [&]() {
            return predict_denoised(dit, conds, ref_caches, cfg, sched, x, H_lat, W_lat,
                                    sigma, arena, denoised, stream, cancel_flag, tea, force_refresh);
        };
        auto status = evaluate();
        if (tea && status.code() == ErrorCode::OutOfMemory) {
            // The latent and sampler state only advance after all branches succeed.
            arena.reset_persistent(cache_mark);
            tea = nullptr;
            CMOSS_LOG_INFO("TeaCache disabled for this generation: insufficient DiT workspace");
            status = evaluate();
        }
        return status;
    };
    auto finish = [&]() {
        if (tea) {
            CMOSS_LOG_INFO("TeaCache: reused ", caches.pos.hits + caches.qual.hits + caches.neg.hits,
                           "/", caches.pos.evaluations + caches.qual.evaluations + caches.neg.evaluations,
                           " DiT evaluations");
        }
        out_latent_nchw = std::move(x);
        return Status::Ok();
    };

    if (cfg.sampler == SamplerType::Euler) {
        std::vector<float> noise_buf(n);
        for (int i = 0; i < n_steps; ++i) {
            float sigma_hat = sigmas[static_cast<size_t>(i)];
            if (cfg.s_churn > 0.0f) {
                const float gamma = std::min(cfg.s_churn / static_cast<float>(n_steps), std::sqrt(2.0f) - 1.0f);
                sigma_hat = sigmas[static_cast<size_t>(i)] * (gamma + 1.0f);
                fill_gaussian(rng, noise_buf);
                const float noise_amp = std::sqrt(std::max(0.0f, sigma_hat * sigma_hat - sigmas[static_cast<size_t>(i)] * sigmas[static_cast<size_t>(i)])) * cfg.s_noise;
                for (size_t k = 0; k < n; ++k) x[k] += noise_buf[k] * noise_amp;
            }

            CMOSS_RETURN_IF_ERROR(predict(i, sigma_hat));
            if (callback && !callback(i, n_steps, sigmas[static_cast<size_t>(i)], denoised)) {
                return Status::Error(ErrorCode::Cancelled, "Sampling cancelled");
            }

            const float dt = sigmas[static_cast<size_t>(i + 1)] - sigma_hat;
            const float inv_s = 1.0f / std::max(sigma_hat, 1e-8f);
            for (size_t k = 0; k < n; ++k) {
                const float d = (x[k] - denoised[k]) * inv_s;
                x[k] += d * dt;
            }
        }
        return finish();
    }

    if (cfg.sampler == SamplerType::Lcm) {
        std::vector<float> noise_buf(n);
        for (int i = 0; i < n_steps; ++i) {
            const float s_cur = sigmas[static_cast<size_t>(i)];
            const float s_next = sigmas[static_cast<size_t>(i + 1)];
            CMOSS_RETURN_IF_ERROR(predict(i, s_cur));
            if (callback && !callback(i, n_steps, s_cur, denoised)) {
                return Status::Error(ErrorCode::Cancelled, "Sampling cancelled");
            }
            x = denoised;
            if (s_next > 0.0f) {
                fill_gaussian(rng, noise_buf);
                for (size_t k = 0; k < n; ++k) {
                    x[k] = s_next * (noise_buf[k] * cfg.s_noise) + (1.0f - s_next) * x[k];
                }
            }
        }
        return finish();
    }

    // ER-SDE (VP ER-SDE-Solver-3)
    if (sigmas[0] >= 1.0f) {
        sigmas[0] = sched.percent_to_sigma(1e-4f);
    }
    std::vector<float> er_lambdas(sigmas.size(), 0.0f);
    for (size_t i = 0; i < sigmas.size(); ++i) {
        er_lambdas[i] = sigma_to_er_lambda(sigmas[i]);
    }

    std::vector<float> old_denoised;
    std::vector<float> old_denoised_d;
    std::vector<float> denoised_d(n);
    std::vector<float> noise_buf(n);
    constexpr int kQuadPts = 200;

    for (int i = 0; i < n_steps; ++i) {
        const float s_cur = sigmas[static_cast<size_t>(i)];
        const float s_next = sigmas[static_cast<size_t>(i + 1)];
        CMOSS_RETURN_IF_ERROR(predict(i, s_cur));
        if (callback && !callback(i, n_steps, s_cur, denoised)) {
            return Status::Error(ErrorCode::Cancelled, "Sampling cancelled");
        }

        const int stage_used = std::min(cfg.er_sde_max_stage, i + 1);
        if (s_next == 0.0f) {
            x = denoised;
        } else {
            const float lam_s = er_lambdas[static_cast<size_t>(i)];
            const float lam_t = er_lambdas[static_cast<size_t>(i + 1)];
            const float alpha_s = s_cur / lam_s;
            const float alpha_t = s_next / lam_t;
            const float r_alpha = alpha_t / alpha_s;
            const float ns_t = er_sde_noise_scaler(lam_t);
            const float ns_s = er_sde_noise_scaler(lam_s);
            const float r = ns_t / ns_s;

            for (size_t k = 0; k < n; ++k) {
                x[k] = r_alpha * r * x[k] + alpha_t * (1.0f - r) * denoised[k];
            }

            if (stage_used >= 2) {
                const float dt = lam_t - lam_s;
                const float step_sz = -dt / static_cast<float>(kQuadPts);
                double s_sum = 0.0;
                double su_sum = 0.0;
                for (int p = 0; p < kQuadPts; ++p) {
                    const float lam_p = lam_t + static_cast<float>(p) * step_sz;
                    const float sc_p = er_sde_noise_scaler(lam_p);
                    s_sum += 1.0 / static_cast<double>(sc_p);
                    su_sum += static_cast<double>(lam_p - lam_s) / static_cast<double>(sc_p);
                }
                const float s_val = static_cast<float>(s_sum) * step_sz;
                const float su_val = static_cast<float>(su_sum) * step_sz;
                const float d_denom = lam_s - er_lambdas[static_cast<size_t>(i - 1)];
                const float c2 = alpha_t * (dt + s_val * ns_t);

                for (size_t k = 0; k < n; ++k) {
                    denoised_d[k] = (denoised[k] - old_denoised[k]) / d_denom;
                    x[k] += c2 * denoised_d[k];
                }

                if (stage_used >= 3) {
                    const float u_denom = (lam_s - er_lambdas[static_cast<size_t>(i - 2)]) * 0.5f;
                    const float c3 = alpha_t * ((dt * dt) * 0.5f + su_val * ns_t);
                    for (size_t k = 0; k < n; ++k) {
                        const float denoised_u = (denoised_d[k] - old_denoised_d[k]) / u_denom;
                        x[k] += c3 * denoised_u;
                    }
                }
                old_denoised_d = denoised_d;
            }

            if (cfg.s_noise > 0.0f) {
                const float var = lam_t * lam_t - lam_s * lam_s * r * r;
                if (var > 0.0f) {
                    const float amp = alpha_t * cfg.s_noise * std::sqrt(var);
                    fill_gaussian(rng, noise_buf);
                    for (size_t k = 0; k < n; ++k) {
                        x[k] += noise_buf[k] * amp;
                    }
                }
            }
        }
        old_denoised = denoised;
    }

    return finish();
}

} // namespace cmoss
