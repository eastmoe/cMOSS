#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/pipeline/moss_pipeline.hpp"
#include "cmoss/server/gallery_store.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cmoss::server {

struct SseEvent {
    std::string event_name;
    nlohmann::json payload;
};

struct JobSubmitResponse {
    std::string job_id;
    uint64_t seed = 0;
    int aligned_width = 0;
    int aligned_height = 0;
    std::string status = "queued";
};

class JobManager {
public:
    explicit JobManager(GalleryStore& gallery, bool keep_dit_on_gpu = false, double vram_budget_gb = 0.0,
                        bool ram_unique = false, bool tea_cache = true);
    ~JobManager();

    JobManager(const JobManager&) = delete;
    JobManager& operator=(const JobManager&) = delete;

    void shutdown();

    Result<JobSubmitResponse> submit(const GenerateRequest& req, bool preview_enabled = true);
    bool cancel(const std::string& job_id = "");

    // Blocks and streams SSE frames for `job_id` until job finishes or `write_fn` returns false.
    bool stream_events(
        const std::string& job_id,
        const std::function<bool(const std::string& sse_frame)>& write_fn);

    nlohmann::json active_status_json() const;
    size_t prompt_cache_entries() const;
    size_t cached_host_model_bytes() const;
    void clear_prompt_cache();

private:
    struct JobRecord {
        std::string job_id;
        GenerateRequest req;
        bool preview_enabled = true;
        std::string status = "queued";
        std::string current_stage = "queued";
        int current_step = 0;
        int total_steps = 0;
        std::atomic<bool> cancel_requested{false};

        mutable std::mutex mutex;
        std::condition_variable cv;
        std::vector<SseEvent> events;
        bool finished = false;
    };

    void worker_loop();
    void execute_job(const std::shared_ptr<JobRecord>& job);
    void push_event(const std::shared_ptr<JobRecord>& job, std::string name, nlohmann::json data, bool mark_finished = false);
    void prune_old_jobs_locked();

    GalleryStore& gallery_;
    mutable std::mutex pipeline_mutex_;
    MossPipeline pipeline_;
    double vram_budget_gb_;
    std::atomic<size_t> cached_host_bytes_{0};

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<JobRecord>> pending_queue_;
    std::unordered_map<std::string, std::shared_ptr<JobRecord>> jobs_;
    std::deque<std::string> job_order_;
    std::shared_ptr<JobRecord> active_job_;
    uint64_t next_job_seq_ = 1;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace cmoss::server
