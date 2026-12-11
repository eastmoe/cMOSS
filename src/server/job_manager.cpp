#include "cmoss/server/job_manager.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/format/png_io.hpp"
#include "cmoss/models/flux2_vae.hpp"
#include "cmoss/server/model_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace cmoss::server {

namespace {

std::string stage_to_string(PipelineStage stage) {
    switch (stage) {
        case PipelineStage::EncodingReferenceImages: return "encoding_refs";
        case PipelineStage::LoadingTextEncoder:      return "loading_te";
        case PipelineStage::EncodingPrompts:    return "encoding_prompts";
        case PipelineStage::LoadingDiT:         return "loading_dit";
        case PipelineStage::PreparingReferenceCache: return "preparing_ref_cache";
        case PipelineStage::Sampling:           return "sampling";
        case PipelineStage::LoadingVAE:         return "loading_vae";
        case PipelineStage::DecodingVAE:        return "decoding_vae";
        case PipelineStage::SavingImage:        return "saving_image";
    }
    return "unknown";
}

std::string stage_to_label(PipelineStage stage) {
    switch (stage) {
        case PipelineStage::EncodingReferenceImages: return "VAE 编码参考图像";
        case PipelineStage::LoadingTextEncoder:      return "加载 Qwen3.5-9B 文本编码器";
        case PipelineStage::EncodingPrompts:    return "编码提示词特征";
        case PipelineStage::LoadingDiT:         return "加载 MOSS-Image 5B DiT";
        case PipelineStage::PreparingReferenceCache: return "构建参考图像缓存";
        case PipelineStage::Sampling:           return "Flow Matching 扩散采样";
        case PipelineStage::LoadingVAE:         return "加载 FLUX.2 VAE";
        case PipelineStage::DecodingVAE:        return "VAE 解码高分辨率图像";
        case PipelineStage::SavingImage:        return "写入 PNG 与元数据";
    }
    return "处理中";
}

std::string format_sse_frame(const std::string& event_name, const nlohmann::json& payload) {
    std::string out;
    out.reserve(128);
    out += "event: ";
    out += event_name;
    out += "\ndata: ";
    out += payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    out += "\n\n";
    return out;
}

std::string encode_url_segments(const std::string& rel_id) {
    std::ostringstream oss;
    size_t start = 0;
    while (start <= rel_id.size()) {
        size_t slash = rel_id.find('/', start);
        if (slash == std::string::npos) slash = rel_id.size();
        if (start > 0) oss << '/';
        oss << url_encode(rel_id.substr(start, slash - start));
        if (slash == rel_id.size()) break;
        start = slash + 1;
    }
    return oss.str();
}

class TerminalProgressBar {
public:
    ~TerminalProgressBar() {
        finish();
    }

    void start(int total_steps) {
        start_time_ = std::chrono::steady_clock::now();
        total_steps_ = std::max(1, total_steps);
        active_ = true;
        finished_ = false;
        last_display_cols_ = 0;
        render(0, total_steps_, 0.0, 0.0);
    }

    void update(int completed_steps, int total_steps, double eta_ms, double avg_step_ms) {
        if (!active_) {
            start(total_steps);
        }
        total_steps_ = std::max(1, total_steps);
        render(completed_steps, total_steps_, eta_ms, avg_step_ms);
        if (completed_steps >= total_steps_) {
            std::fputc('\n', stderr);
            std::fflush(stderr);
            cmoss::Logger::instance().finish_progress(last_line_);
            last_line_.clear();
            finished_ = true;
            active_ = false;
        }
    }

    void finish() {
        if (active_ && !finished_) {
            std::fputc('\n', stderr);
            std::fflush(stderr);
            cmoss::Logger::instance().finish_progress(last_line_);
            last_line_.clear();
            finished_ = true;
            active_ = false;
        }
    }

private:
    static std::string format_hms(double sec) {
        const long long total_s = static_cast<long long>(std::max(0.0, std::floor(sec + 0.5)));
        const long long h = total_s / 3600;
        const long long m = (total_s % 3600) / 60;
        const long long s = total_s % 60;
        char buf[32];
        if (h > 0) {
            std::snprintf(buf, sizeof(buf), "%lld:%02lld:%02lld", h, m, s);
        } else {
            std::snprintf(buf, sizeof(buf), "%02lld:%02lld", m, s);
        }
        return std::string(buf);
    }

    void render(int completed, int total, double eta_ms, double avg_step_ms) {
        const int clamped_completed = std::clamp(completed, 0, total);
        const double frac = std::clamp(static_cast<double>(clamped_completed) / static_cast<double>(std::max(1, total)), 0.0, 1.0);
        const int pct_int = static_cast<int>(std::lround(frac * 100.0));

        char prefix_buf[32];
        std::snprintf(prefix_buf, sizeof(prefix_buf), "Sampling: %3d%%|", pct_int);
        const std::string prefix(prefix_buf);

        static constexpr int kBarWidth = 30;
        static constexpr const char* kFullBlock = "\xE2\x96\x88";
        static constexpr const char* kPartials[8] = {
            " ",
            "\xE2\x96\x8F",
            "\xE2\x96\x8E",
            "\xE2\x96\x8D",
            "\xE2\x96\x8C",
            "\xE2\x96\x8B",
            "\xE2\x96\x8A",
            "\xE2\x96\x89"
        };

        const int filled_eighths = std::clamp(static_cast<int>(std::floor(frac * kBarWidth * 8.0 + 1e-6)), 0, kBarWidth * 8);
        const int full_blocks = filled_eighths / 8;
        const int rem_eighths = filled_eighths % 8;

        std::string bar;
        bar.reserve(static_cast<size_t>(kBarWidth) * 3);
        for (int i = 0; i < full_blocks; ++i) {
            bar += kFullBlock;
        }
        if (full_blocks < kBarWidth) {
            bar += kPartials[rem_eighths];
            for (int i = full_blocks + 1; i < kBarWidth; ++i) {
                bar.push_back(' ');
            }
        }

        const double elapsed_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time_).count();
        const std::string elapsed_str = format_hms(elapsed_sec);
        const std::string eta_str = (clamped_completed <= 0)
            ? "?"
            : format_hms(std::max(0.0, eta_ms / 1000.0));

        char rate_buf[32];
        if (clamped_completed <= 0 || avg_step_ms <= 0.0) {
            std::snprintf(rate_buf, sizeof(rate_buf), "?it/s");
        } else {
            const double it_per_s = 1000.0 / avg_step_ms;
            if (it_per_s >= 1.0) {
                std::snprintf(rate_buf, sizeof(rate_buf), "%.2fit/s", it_per_s);
            } else {
                std::snprintf(rate_buf, sizeof(rate_buf), "%.2fs/it", avg_step_ms / 1000.0);
            }
        }

        std::string suffix = "| ";
        suffix += std::to_string(clamped_completed);
        suffix += '/';
        suffix += std::to_string(total);
        suffix += " [";
        suffix += elapsed_str;
        suffix += '<';
        suffix += eta_str;
        suffix += ", ";
        suffix += rate_buf;
        suffix += ']';

        const size_t display_cols = prefix.size() + static_cast<size_t>(kBarWidth) + suffix.size();
        std::string line = prefix + bar + suffix;
        if (display_cols < last_display_cols_) {
            line.append(last_display_cols_ - display_cols, ' ');
        }
        last_display_cols_ = display_cols;

        std::fprintf(stderr, "\r%s", line.c_str());
        std::fflush(stderr);
        last_line_ = line;
        cmoss::Logger::instance().update_progress(line);
    }

    std::chrono::steady_clock::time_point start_time_{};
    int total_steps_ = 1;
    bool active_ = false;
    bool finished_ = false;
    size_t last_display_cols_ = 0;
    std::string last_line_;
};

} // namespace

JobManager::JobManager(GalleryStore& gallery, bool keep_dit_on_gpu, double vram_budget_gb, bool ram_unique,
                       bool tea_cache)
    : gallery_(gallery), pipeline_(keep_dit_on_gpu, ram_unique, tea_cache), vram_budget_gb_(vram_budget_gb) {
    worker_ = std::thread(&JobManager::worker_loop, this);
}

JobManager::~JobManager() {
    shutdown();
}

void JobManager::shutdown() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return;
        stopping_ = true;
        if (active_job_) {
            active_job_->cancel_requested.store(true, std::memory_order_relaxed);
        }
        for (auto& j : pending_queue_) {
            j->cancel_requested.store(true, std::memory_order_relaxed);
        }
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

Result<JobSubmitResponse> JobManager::submit(const GenerateRequest& req, bool preview_enabled) {
    if (req.text_encoder_path.empty() || req.dit_path.empty() || req.vae_path.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Missing model path(s) for generation");
    }

    auto job = std::make_shared<JobRecord>();
    job->req = req;
    if (job->req.vram_budget_gb == 0.0) job->req.vram_budget_gb = vram_budget_gb_;
    job->preview_enabled = preview_enabled;
    job->total_steps = req.sampling.steps;

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) {
            return Status::Error(ErrorCode::InternalError, "Server is shutting down");
        }
        const uint64_t seq = next_job_seq_++;
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::ostringstream oss;
        oss << std::hex << now_ms << "-" << seq;
        job->job_id = oss.str();

        jobs_[job->job_id] = job;
        job_order_.push_back(job->job_id);
        push_event(job, "queued", {
            {"job_id", job->job_id},
            {"seed", req.sampling.seed},
            {"width", align_resolution_32(req.width)},
            {"height", align_resolution_32(req.height)},
            {"steps", req.sampling.steps}
        });
        pending_queue_.push_back(job);
        prune_old_jobs_locked();
    }

    queue_cv_.notify_one();

    JobSubmitResponse resp;
    resp.job_id = job->job_id;
    resp.seed = req.sampling.seed;
    resp.aligned_width = align_resolution_32(req.width);
    resp.aligned_height = align_resolution_32(req.height);
    resp.status = "queued";
    return resp;
}

bool JobManager::cancel(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    std::shared_ptr<JobRecord> target;
    if (!job_id.empty()) {
        auto it = jobs_.find(job_id);
        if (it != jobs_.end()) {
            target = it->second;
        }
    } else if (active_job_) {
        target = active_job_;
    } else if (!pending_queue_.empty()) {
        target = pending_queue_.back();
    }
    if (!target) return false;
    {
        std::lock_guard<std::mutex> job_lock(target->mutex);
        if (target->finished) return false;
        target->cancel_requested.store(true, std::memory_order_relaxed);
    }
    const auto pending = std::find(pending_queue_.begin(), pending_queue_.end(), target);
    if (pending != pending_queue_.end()) {
        pending_queue_.erase(pending);
        push_event(target, "cancelled", {{"job_id", target->job_id}, {"message", "任务已取消"}}, true);
    }
    return true;
}

void JobManager::push_event(
    const std::shared_ptr<JobRecord>& job,
    std::string name,
    nlohmann::json data,
    bool mark_finished) {
    {
        std::lock_guard<std::mutex> lock(job->mutex);
        if (mark_finished) {
            job->status = name;
            job->finished = true;
        }
        job->events.push_back(SseEvent{std::move(name), std::move(data)});
    }
    job->cv.notify_all();
}

void JobManager::prune_old_jobs_locked() {
    constexpr size_t kMaxRetainedJobs = 32;
    while (job_order_.size() > kMaxRetainedJobs) {
        const std::string& oldest_id = job_order_.front();
        auto it = jobs_.find(oldest_id);
        if (it != jobs_.end()) {
            const auto job = it->second;
            std::lock_guard<std::mutex> jlock(job->mutex);
            if (!job->finished) break;
            jobs_.erase(it);
        }
        job_order_.pop_front();
    }
}

void JobManager::worker_loop() {
    while (true) {
        std::shared_ptr<JobRecord> job;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [&]() { return stopping_ || !pending_queue_.empty(); });
            if (stopping_ && pending_queue_.empty()) {
                return;
            }
            job = pending_queue_.front();
            pending_queue_.pop_front();
            active_job_ = job;
        }

        execute_job(job);

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (active_job_ == job) {
                active_job_.reset();
            }
        }
    }
}

void JobManager::execute_job(const std::shared_ptr<JobRecord>& job) {
    if (job->cancel_requested.load(std::memory_order_relaxed)) {
        push_event(job, "cancelled", {{"job_id", job->job_id}, {"message", "任务已取消"}}, true);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(job->mutex);
        job->status = "running";
    }

    const auto job_start = std::chrono::steady_clock::now();
    auto last_step_time = job_start;
    double avg_step_ms = 0.0;
    TerminalProgressBar progress_bar;

    auto stage_cb = [&](PipelineStage stage, const std::string& detail) -> bool {
        if (job->cancel_requested.load(std::memory_order_relaxed)) {
            return false;
        }
        const std::string sname = stage_to_string(stage);
        {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->current_stage = sname;
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job_start).count();
        push_event(job, "stage_change", {
            {"job_id", job->job_id},
            {"stage", sname},
            {"label", stage_to_label(stage)},
            {"detail", detail},
            {"elapsed_ms", elapsed_ms}
        });
        if (stage == PipelineStage::Sampling) {
            last_step_time = std::chrono::steady_clock::now();
            progress_bar.start(job->total_steps);
        } else {
            progress_bar.finish();
        }
        return true;
    };

    auto step_cb = [&](int step, int total_steps, float sigma, const std::vector<float>& latent_nchw) -> bool {
        if (job->cancel_requested.load(std::memory_order_relaxed)) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        const double step_ms = std::chrono::duration<double, std::milli>(now - last_step_time).count();
        last_step_time = now;
        if (step == 0) {
            avg_step_ms = step_ms;
        } else {
            avg_step_ms = avg_step_ms * 0.7 + step_ms * 0.3;
        }
        const int completed_steps = step + 1;
        const int remaining = std::max(0, total_steps - completed_steps);
        const double eta_ms = avg_step_ms * static_cast<double>(remaining);

        {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->current_step = completed_steps;
            job->total_steps = total_steps;
        }

        std::string preview_data_url;
        if (job->preview_enabled && !latent_nchw.empty()) {
            const int64_t h_lat = align_resolution_32(job->req.height) / 16;
            const int64_t w_lat = align_resolution_32(job->req.width) / 16;
            if (static_cast<int64_t>(latent_nchw.size()) >= 128 * h_lat * w_lat) {
                std::vector<uint8_t> rgb8;
                int64_t ph = 0, pw = 0;
                Flux2VaeDecoder::project_latent_to_rgb8(latent_nchw.data(), h_lat, w_lat, rgb8, ph, pw);
                auto png_res = encode_png_rgb8(static_cast<int>(pw), static_cast<int>(ph), rgb8.data());
                if (png_res.ok()) {
                    preview_data_url = "data:image/png;base64," +
                        base64_encode(png_res.value().data(), png_res.value().size());
                }
            }
        }

        nlohmann::json ev = {
            {"job_id", job->job_id},
            {"step", completed_steps},
            {"total_steps", total_steps},
            {"progress", static_cast<double>(completed_steps) / std::max(1, total_steps)},
            {"sigma", sigma},
            {"step_ms", step_ms},
            {"eta_ms", eta_ms}
        };
        if (!preview_data_url.empty()) {
            ev["preview_data_url"] = std::move(preview_data_url);
        }
        progress_bar.update(completed_steps, total_steps, eta_ms, avg_step_ms);
        push_event(job, "step_progress", std::move(ev));
        return true;
    };

    GenerateResult result;
    Status st;
    {
        std::lock_guard<std::mutex> plock(pipeline_mutex_);
        st = pipeline_.generate(job->req, result, step_cb, stage_cb, &job->cancel_requested);
        cached_host_bytes_.store(pipeline_.cached_host_model_bytes(), std::memory_order_relaxed);
    }
    progress_bar.finish();

    if (!st.ok()) {
        if (st.code() == ErrorCode::Cancelled || job->cancel_requested.load(std::memory_order_relaxed)) {
            push_event(job, "cancelled", {
                {"job_id", job->job_id},
                {"message", "已中断当前生成任务"}
            }, true);
        } else {
            CMOSS_LOG_ERROR("Job ", job->job_id, " failed: ", st.to_string());
            push_event(job, "error", {
                {"job_id", job->job_id},
                {"code", error_code_name(st.code())},
                {"message", st.message()}
            }, true);
        }
        return;
    }

    const std::string rel_id = gallery_.to_relative_id(result.output_path);
    const std::string image_url = "/outputs/" + encode_url_segments(rel_id);
    nlohmann::json meta_json = nlohmann::json::object();
    if (!result.cmoss_meta_json.empty()) {
        try {
            meta_json = nlohmann::json::parse(result.cmoss_meta_json);
        } catch (...) {
        }
    }

    push_event(job, "completed", {
        {"job_id", job->job_id},
        {"id", rel_id},
        {"image_url", image_url},
        {"width", result.aligned_width},
        {"height", result.aligned_height},
        {"used_tiled_vae", result.used_tiled_vae},
        {"te_cache_hit", result.text_encoder_cache_hit},
        {"dit_gpu_cache_hit", result.dit_gpu_cache_hit},
        {"dit_graph_replays", result.dit_graph_replays},
        {"te_ms", result.te_ms},
        {"dit_ms", result.dit_ms},
        {"vae_ms", result.vae_ms},
        {"total_ms", result.total_ms},
        {"te_peak_vram", result.te_peak_vram},
        {"dit_peak_vram", result.dit_peak_vram},
        {"vae_peak_vram", result.vae_peak_vram},
        {"meta", meta_json}
    }, true);
}

bool JobManager::stream_events(
    const std::string& job_id,
    const std::function<bool(const std::string& sse_frame)>& write_fn) {
    std::shared_ptr<JobRecord> job;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        auto it = jobs_.find(job_id);
        if (it == jobs_.end()) {
            return false;
        }
        job = it->second;
    }

    if (!write_fn(": connected\n\n")) {
        return true;
    }

    size_t cursor = 0;
    while (true) {
        std::vector<SseEvent> batch;
        bool is_finished = false;
        {
            std::unique_lock<std::mutex> lock(job->mutex);
            if (cursor >= job->events.size() && !job->finished) {
                const bool woken = job->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
                    return cursor < job->events.size() || job->finished;
                });
                if (!woken) {
                    lock.unlock();
                    if (!write_fn(": ping\n\n")) {
                        return true;
                    }
                    continue;
                }
            }
            while (cursor < job->events.size()) {
                batch.push_back(job->events[cursor++]);
            }
            is_finished = job->finished && (cursor >= job->events.size());
        }

        // Only strip stale intermediate previews when replaying an already-finished job
        size_t last_preview_idx = batch.size();
        if (is_finished) {
            for (size_t i = 0; i < batch.size(); ++i) {
                if (batch[i].event_name == "step_progress" && batch[i].payload.contains("preview_data_url")) {
                    last_preview_idx = i;
                }
            }
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            if (is_finished && batch[i].event_name == "step_progress" && i != last_preview_idx) {
                batch[i].payload.erase("preview_data_url");
            }
            if (!write_fn(format_sse_frame(batch[i].event_name, batch[i].payload))) {
                return true;
            }
        }

        if (is_finished) {
            return true;
        }
    }
}

nlohmann::json JobManager::active_status_json() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (!active_job_) {
        return {
            {"busy", false},
            {"pending_count", pending_queue_.size()},
            {"active_job_id", nullptr}
        };
    }
    std::lock_guard<std::mutex> jlock(active_job_->mutex);
    return {
        {"busy", true},
        {"pending_count", pending_queue_.size()},
        {"active_job_id", active_job_->job_id},
        {"status", active_job_->status},
        {"stage", active_job_->current_stage},
        {"step", active_job_->current_step},
        {"total_steps", active_job_->total_steps}
    };
}

size_t JobManager::prompt_cache_entries() const {
    return pipeline_.prompt_cache_entries();
}

size_t JobManager::cached_host_model_bytes() const {
    return cached_host_bytes_.load(std::memory_order_relaxed);
}

void JobManager::clear_prompt_cache() {
    const_cast<MossPipeline&>(pipeline_).prompt_cache().clear();
}

} // namespace cmoss::server
