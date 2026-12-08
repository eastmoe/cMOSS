#include <httplib/httplib.h>

#include "cmoss/server/http_server.hpp"
#include "cmoss/server/mhtml_parser.hpp"
#include "cmoss/core/version.hpp"
#include "cmoss/core/logger.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

namespace cmoss::server {

namespace {

std::string read_file_bytes(const std::string& path) {
    std::ifstream ifs(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void set_json_error(httplib::Response& res, int status, const std::string& code, const std::string& message) {
    nlohmann::json j = {
        {"error", true},
        {"code", code},
        {"message", message}
    };
    res.status = status;
    res.set_content(j.dump(), "application/json; charset=utf-8");
}

bool parse_generate_request(
    const nlohmann::json& j,
    const ModelRegistry& registry,
    GenerateRequest& out_req,
    bool& out_preview_enabled,
    std::string& out_error) {
    if (!j.is_object()) {
        out_error = "Request body must be a JSON object";
        return false;
    }

    out_req = GenerateRequest{};
    out_req.output_root = registry.config().output_dir;

    out_req.positive_prompt = j.value("positive_prompt", j.value("prompt", std::string{}));
    out_req.quality_prompt = j.value("quality_prompt", std::string{});
    out_req.negative_prompt = j.value("negative_prompt", std::string{});
    if (out_req.positive_prompt.empty()) {
        out_error = "positive_prompt is required";
        return false;
    }

    const std::string dit_id = j.value("dit_model", std::string{});
    const std::string te_id = j.value("te_model", std::string{});
    const std::string vae_id = j.value("vae_model", std::string{});

    out_req.dit_path = registry.resolve_dit_path(dit_id);
    out_req.text_encoder_path = registry.resolve_te_path(te_id);
    out_req.vae_path = registry.resolve_vae_path(vae_id);

    if (out_req.dit_path.empty()) {
        out_error = "DiT model not found: " + dit_id;
        return false;
    }
    if (out_req.text_encoder_path.empty()) {
        out_error = "Text encoder model not found: " + te_id;
        return false;
    }
    if (out_req.vae_path.empty()) {
        out_error = "VAE model not found: " + vae_id;
        return false;
    }

    out_req.width = align_resolution_32(j.value("width", 1024));
    out_req.height = align_resolution_32(j.value("height", 1024));

    out_req.sampling.steps = std::clamp(j.value("steps", 20), 1, 100);
    out_req.sampling.cfg_desc = std::clamp(j.value("cfg_desc", j.value("cfg", 4.0f)), 0.0f, 30.0f);
    out_req.sampling.cfg_qual = std::clamp(j.value("cfg_qual", 1.0f), 0.0f, 30.0f);
    out_req.sampling.use_dual_cfg = j.value("use_dual_cfg", false);

    const std::string dual_style = j.value("dual_cfg_style", std::string("regular"));
    out_req.sampling.dual_cfg_style = (dual_style == "nested") ? DualCfgStyle::Nested : DualCfgStyle::Regular;

    const std::string sampler_str = j.value("sampler", std::string("euler"));
    if (sampler_str == "er_sde") out_req.sampling.sampler = SamplerType::ErSde;
    else if (sampler_str == "lcm") out_req.sampling.sampler = SamplerType::Lcm;
    else out_req.sampling.sampler = SamplerType::Euler;

    const std::string sched_str = j.value("scheduler", std::string("simple"));
    if (sched_str == "sgm_uniform") out_req.sampling.scheduler = SchedulerType::SgmUniform;
    else out_req.sampling.scheduler = SchedulerType::Simple;

    // Seed: negative or omitted => random 32-bit/48-bit friendly seed
    if (j.contains("seed") && !j["seed"].is_null()) {
        if (j["seed"].is_number_integer()) {
            const int64_t sv = j["seed"].get<int64_t>();
            if (sv < 0) {
                std::random_device rd;
                std::mt19937_64 gen(rd());
                out_req.sampling.seed = gen() & 0x7FFFFFFFULL;
            } else {
                out_req.sampling.seed = static_cast<uint64_t>(sv);
            }
        } else if (j["seed"].is_number_unsigned()) {
            out_req.sampling.seed = j["seed"].get<uint64_t>();
        }
    } else {
        std::random_device rd;
        std::mt19937_64 gen(rd());
        out_req.sampling.seed = gen() & 0x7FFFFFFFULL;
    }

    if (j.contains("skip_layers") && j["skip_layers"].is_array()) {
        for (const auto& item : j["skip_layers"]) {
            if (item.is_number_integer()) {
                const int sk = item.get<int>();
                if (sk > 0) out_req.sampling.skip_layers.push_back(sk);
            }
        }
        std::sort(out_req.sampling.skip_layers.begin(), out_req.sampling.skip_layers.end());
        out_req.sampling.skip_layers.erase(
            std::unique(out_req.sampling.skip_layers.begin(), out_req.sampling.skip_layers.end()),
            out_req.sampling.skip_layers.end());
    } else if (j.contains("skip_layer") && j["skip_layer"].is_number_integer()) {
        const int sk = j["skip_layer"].get<int>();
        if (sk > 0) {
            out_req.sampling.skip_layers = {sk};
        }
    }

    const std::string vae_prec = j.value("vae_precision", std::string("mixed"));
    if (vae_prec == "fp32") out_req.vae_precision = VaePrecision::Float32;
    else if (vae_prec == "dual-fp16") out_req.vae_precision = VaePrecision::DualFloat16;
    else out_req.vae_precision = VaePrecision::Mixed;

    out_req.vae_opts.force_tiled = j.value("tiled_vae", false);
    const std::string host_policy = j.value("host_model_policy", std::string("full_ram"));
    out_req.host_model_policy = (host_policy == "mmap" || host_policy == "on_demand_mmap")
        ? HostModelPolicy::OnDemandMmap
        : HostModelPolicy::FullRam;

    out_req.dit_opts.cuda_graph = j.value("cuda_graph", true);
    out_req.dit_opts.lora_fp32_bypass = j.value("lora_fp32_bypass", false);
    out_preview_enabled = j.value("live_preview", true);

    if (j.contains("loras") && j["loras"].is_array()) {
        for (const auto& item : j["loras"]) {
            if (!item.is_object()) continue;
            const std::string lid = item.value("id", item.value("path", std::string{}));
            if (lid.empty()) continue;
            const std::string resolved = registry.resolve_lora_path(lid);
            if (resolved.empty()) {
                out_error = "LoRA not found: " + lid;
                return false;
            }
            LoraSpec spec;
            spec.path = resolved;
            spec.strength = item.value("strength", 1.0f);
            out_req.loras.push_back(std::move(spec));
        }
    }

    return true;
}

bool is_valid_design_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (unsigned char c : id) {
        const bool ok = (c >= 'A' && c <= 'Z') ||
                        (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

std::filesystem::path designs_root_dir(const ModelRegistry& registry) {
    const std::string& out_dir = registry.config().output_dir;
    return std::filesystem::path(std::u8string(out_dir.begin(), out_dir.end())) / "designs";
}

std::string path_to_utf8_str(const std::filesystem::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

} // namespace

struct HttpServer::Impl {
    ModelRegistry& registry;
    GalleryStore& gallery;
    JobManager& jobs;
    EmbeddedAssets& assets;
    SystemControlCallbacks sys_ctrl;
    httplib::Server svr;
    std::thread async_thread;
    std::mutex designs_mutex;
    MhtmlArchiveCache mhtml_cache;

    Impl(ModelRegistry& r, GalleryStore& g, JobManager& j, EmbeddedAssets& a, SystemControlCallbacks sc)
        : registry(r), gallery(g), jobs(j), assets(a), sys_ctrl(std::move(sc)) {
        svr.new_task_queue = [] { return new httplib::ThreadPool(16); };
        register_routes();
    }

    ~Impl() {
        svr.stop();
        if (async_thread.joinable()) {
            async_thread.join();
        }
    }

    void serve_embedded(const std::string& path, httplib::Response& res) {
        auto view = assets.get(path);
        if (!view.found) {
            res.status = 404;
            res.set_content("Not Found", "text/plain");
            return;
        }
        res.set_header("Cache-Control", "no-store, no-cache, must-revalidate");
        res.set_header("Pragma", "no-cache");
        res.set_header("Expires", "0");
        res.set_content(view.data, view.size, view.content_type);
    }

    void register_routes() {
        svr.Get("/", [this](const httplib::Request&, httplib::Response& res) {
            serve_embedded("/", res);
        });
        svr.Get("/index.html", [this](const httplib::Request&, httplib::Response& res) {
            serve_embedded("/index.html", res);
        });
        svr.Get("/favicon.png", [this](const httplib::Request&, httplib::Response& res) {
            serve_embedded("/favicon.png", res);
        });
        svr.Get("/favicon.ico", [this](const httplib::Request&, httplib::Response& res) {
            serve_embedded("/favicon.ico", res);
        });
        svr.Get(R"(/css/([A-Za-z0-9_.\-]+))", [this](const httplib::Request& req, httplib::Response& res) {
            serve_embedded("/css/" + req.matches[1].str(), res);
        });
        svr.Get(R"(/js/([A-Za-z0-9_.\-]+))", [this](const httplib::Request& req, httplib::Response& res) {
            serve_embedded("/js/" + req.matches[1].str(), res);
        });

        svr.Get("/api/models", [this](const httplib::Request& req, httplib::Response& res) {
            if (req.has_param("refresh") && req.get_param_value("refresh") == "1") {
                registry.scan();
            }
            nlohmann::json body = registry.to_json();
            body["hardware"] = query_hardware_status(jobs.prompt_cache_entries(), jobs.cached_host_model_bytes());
            body["job"] = jobs.active_status_json();
            body["ai_polish"] = {
                {"enabled", sys_ctrl.ai_polish.enabled},
                {"model", sys_ctrl.ai_polish.model}
            };
            res.set_content(body.dump(), "application/json; charset=utf-8");
        });

        svr.Get("/api/system", [this](const httplib::Request&, httplib::Response& res) {
            const auto& cfg = registry.config();
            nlohmann::json body = {
                {"hardware", query_hardware_status(jobs.prompt_cache_entries(), jobs.cached_host_model_bytes())},
                {"job", jobs.active_status_json()},
                {"server", {
                    {"version", cmoss::kVersion},
                    {"host", sys_ctrl.host},
                    {"port", sys_ctrl.port},
                    {"config_path", sys_ctrl.config_path},
                    {"auto_open", sys_ctrl.auto_open},
                    {"can_restart", static_cast<bool>(sys_ctrl.on_restart)},
                    {"can_shutdown", static_cast<bool>(sys_ctrl.on_shutdown)},
                    {"paths", {
                        {"dit_dir", cfg.dit_dir},
                        {"te_dir", cfg.te_dir},
                        {"vae_dir", cfg.vae_dir},
                        {"lora_dir", cfg.lora_dir},
                        {"output_dir", cfg.output_dir}
                    }},
                    {"ai_polish", {
                        {"enabled", sys_ctrl.ai_polish.enabled},
                        {"model", sys_ctrl.ai_polish.model},
                        {"reasoning_effort", sys_ctrl.ai_polish.reasoning_effort}
                    }}
                }}
            };
            res.set_content(body.dump(), "application/json; charset=utf-8");
        });

        svr.Post("/api/system/clear-cache", [this](const httplib::Request&, httplib::Response& res) {
            jobs.clear_prompt_cache();
            nlohmann::json body = {
                {"cleared", true},
                {"prompt_cache_entries", jobs.prompt_cache_entries()}
            };
            res.set_content(body.dump(), "application/json; charset=utf-8");
        });

        svr.Post("/api/ai/polish", [this](const httplib::Request& req, httplib::Response& res) {
            if (!sys_ctrl.ai_polish.enabled) {
                set_json_error(res, 400, "InvalidArgument", "AI 润色功能未启用");
                return;
            }
            nlohmann::json j;
            try {
                j = nlohmann::json::parse(req.body);
            } catch (const std::exception& e) {
                set_json_error(res, 400, "ParseError", std::string("Invalid JSON: ") + e.what());
                return;
            }
            if (!j.is_object()) {
                set_json_error(res, 400, "InvalidArgument", "Request body must be a JSON object");
                return;
            }
            const std::string prompt = j.value("prompt", std::string{});
            const std::string field_type = j.value("field_type", std::string("positive"));
            if (prompt.empty()) {
                set_json_error(res, 400, "InvalidArgument", "待润色的提示词不能为空");
                return;
            }

            auto result = polish_prompt_with_openai(sys_ctrl.ai_polish, prompt, field_type);
            if (!result.ok()) {
                const auto code = result.status().code();
                int http_status = 502;
                if (code == ErrorCode::InvalidArgument) http_status = 400;
                else if (code == ErrorCode::IoError) http_status = 504;
                set_json_error(res, http_status, error_code_name(code), result.status().message());
                return;
            }

            const auto& val = result.value();
            nlohmann::json out = {
                {"polished_prompt", val.polished_prompt},
                {"model", val.model},
                {"elapsed_ms", val.elapsed_ms}
            };
            res.set_content(out.dump(), "application/json; charset=utf-8");
        });

        svr.Post("/api/system/restart", [this](const httplib::Request&, httplib::Response& res) {
            if (!sys_ctrl.on_restart) {
                set_json_error(res, 501, "NotImplemented", "Restart is not supported in this host");
                return;
            }
            res.status = 202;
            res.set_content("{\"restarting\":true}", "application/json; charset=utf-8");
            auto cb = sys_ctrl.on_restart;
            std::thread([cb]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                cb();
            }).detach();
        });

        svr.Post("/api/system/shutdown", [this](const httplib::Request&, httplib::Response& res) {
            if (!sys_ctrl.on_shutdown) {
                set_json_error(res, 501, "NotImplemented", "Shutdown is not supported in this host");
                return;
            }
            res.status = 202;
            res.set_content("{\"shutting_down\":true}", "application/json; charset=utf-8");
            auto cb = sys_ctrl.on_shutdown;
            std::thread([cb]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                cb();
            }).detach();
        });

        svr.Get("/api/lora-preview", [this](const httplib::Request& req, httplib::Response& res) {
            if (!req.has_param("id")) {
                set_json_error(res, 400, "InvalidArgument", "Missing id query parameter");
                return;
            }
            const std::string id = req.get_param_value("id");
            auto resolved = registry.resolve_lora_preview(id);
            if (!resolved.ok()) {
                const int code = (resolved.status().code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(resolved.status().code()), resolved.status().message());
                return;
            }
            const std::string bytes = read_file_bytes(resolved.value().path);
            if (bytes.empty()) {
                set_json_error(res, 404, "IoError", "Unable to read LoRA preview file");
                return;
            }
            res.set_header("Cache-Control", "public, max-age=3600");
            res.set_content(bytes, resolved.value().mime_type);
        });

        svr.Get("/api/lora-info", [this](const httplib::Request& req, httplib::Response& res) {
            if (!req.has_param("id")) {
                set_json_error(res, 400, "InvalidArgument", "Missing id query parameter");
                return;
            }
            const std::string id = req.get_param_value("id");
            const std::string type_pref = req.has_param("type") ? req.get_param_value("type") : std::string{};
            auto resolved = registry.resolve_lora_info(id, type_pref);
            if (!resolved.ok()) {
                const int code = (resolved.status().code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(resolved.status().code()), resolved.status().message());
                return;
            }

            const auto& info = resolved.value();
            if (info.type == "txt") {
                const std::string raw = read_file_bytes(info.path);
                const std::string utf8 = normalize_text_to_utf8(raw);
                res.set_header("Cache-Control", "no-cache");
                res.set_content(utf8, "text/plain; charset=utf-8");
                return;
            }
            if (info.type == "html") {
                const std::string raw = read_file_bytes(info.path);
                if (raw.empty() && info.size_bytes > 0) {
                    set_json_error(res, 404, "IoError", "Unable to read LoRA HTML info file");
                    return;
                }
                const std::string html = inject_base_target_blank(raw);
                res.set_header("Cache-Control", "no-cache");
                res.set_content(html, "text/html; charset=utf-8");
                return;
            }
            if (info.type == "mhtml") {
                auto rendered = mhtml_cache.render_root_html(info.path, id);
                if (!rendered.ok()) {
                    const int code = (rendered.status().code() == ErrorCode::ParseError) ? 422 : 500;
                    set_json_error(res, code, error_code_name(rendered.status().code()), rendered.status().message());
                    return;
                }
                res.set_header("Cache-Control", "no-cache");
                res.set_content(rendered.value(), "text/html; charset=utf-8");
                return;
            }

            set_json_error(res, 400, "InvalidArgument", "Unsupported LoRA info type");
        });

        svr.Get("/api/lora-info-part", [this](const httplib::Request& req, httplib::Response& res) {
            if (!req.has_param("id") || !req.has_param("part")) {
                set_json_error(res, 400, "InvalidArgument", "Missing id or part query parameter");
                return;
            }
            const std::string id = req.get_param_value("id");
            const std::string part_str = req.get_param_value("part");
            size_t part_idx = 0;
            try {
                size_t parsed = 0;
                const unsigned long long val = std::stoull(part_str, &parsed);
                if (parsed != part_str.size()) {
                    set_json_error(res, 400, "InvalidArgument", "Invalid part index");
                    return;
                }
                part_idx = static_cast<size_t>(val);
            } catch (...) {
                set_json_error(res, 400, "InvalidArgument", "Invalid part index");
                return;
            }

            auto resolved = registry.resolve_lora_info(id, "mhtml");
            if (!resolved.ok()) {
                const int code = (resolved.status().code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(resolved.status().code()), resolved.status().message());
                return;
            }

            auto part_res = mhtml_cache.read_part(resolved.value().path, id, part_idx);
            if (!part_res.ok()) {
                const int code = (part_res.status().code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(part_res.status().code()), part_res.status().message());
                return;
            }

            res.set_header("Cache-Control", "private, max-age=3600");
            res.set_content(part_res.value().bytes, part_res.value().content_type);
        });

        svr.Post("/api/generate", [this](const httplib::Request& req, httplib::Response& res) {
            nlohmann::json j;
            try {
                j = nlohmann::json::parse(req.body);
            } catch (const std::exception& e) {
                set_json_error(res, 400, "ParseError", std::string("Invalid JSON: ") + e.what());
                return;
            }

            GenerateRequest gen_req;
            bool preview_enabled = true;
            std::string err;
            if (!parse_generate_request(j, registry, gen_req, preview_enabled, err)) {
                set_json_error(res, 400, "InvalidArgument", err);
                return;
            }

            auto sub_res = jobs.submit(gen_req, preview_enabled);
            if (!sub_res.ok()) {
                set_json_error(res, 500, error_code_name(sub_res.status().code()), sub_res.status().message());
                return;
            }
            const auto& r = sub_res.value();
            nlohmann::json out = {
                {"job_id", r.job_id},
                {"seed", r.seed},
                {"aligned_width", r.aligned_width},
                {"aligned_height", r.aligned_height},
                {"status", r.status}
            };
            res.status = 202;
            res.set_content(out.dump(), "application/json; charset=utf-8");
        });

        svr.Get("/api/events", [this](const httplib::Request& req, httplib::Response& res) {
            if (!req.has_param("job_id")) {
                set_json_error(res, 400, "InvalidArgument", "Missing job_id query parameter");
                return;
            }
            const std::string job_id = req.get_param_value("job_id");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [this, job_id](size_t, httplib::DataSink& sink) {
                    const bool found = jobs.stream_events(job_id, [&](const std::string& frame) {
                        return sink.write(frame.data(), frame.size());
                    });
                    if (!found) {
                        const std::string err_frame =
                            "event: error\ndata: {\"code\":\"NotFound\",\"message\":\"Unknown job_id\"}\n\n";
                        sink.write(err_frame.data(), err_frame.size());
                    }
                    sink.done();
                    return true;
                });
        });

        svr.Post("/api/cancel", [this](const httplib::Request& req, httplib::Response& res) {
            std::string job_id;
            if (!req.body.empty()) {
                try {
                    auto j = nlohmann::json::parse(req.body);
                    job_id = j.value("job_id", std::string{});
                } catch (...) {
                }
            } else if (req.has_param("job_id")) {
                job_id = req.get_param_value("job_id");
            }
            const bool ok = jobs.cancel(job_id);
            nlohmann::json out = {
                {"cancelled", ok},
                {"job_id", job_id}
            };
            res.set_content(out.dump(), "application/json; charset=utf-8");
        });

        svr.Get("/api/gallery", [this](const httplib::Request& req, httplib::Response& res) {
            int page = 1;
            int page_size = 24;
            std::string query;
            if (req.has_param("page")) {
                try { page = std::stoi(req.get_param_value("page")); } catch (...) {}
            }
            if (req.has_param("page_size")) {
                try { page_size = std::stoi(req.get_param_value("page_size")); } catch (...) {}
            }
            if (req.has_param("q")) {
                query = req.get_param_value("q");
            }
            res.set_content(gallery.list_page(page, page_size, query).dump(), "application/json; charset=utf-8");
        });

        svr.Delete("/api/gallery", [this](const httplib::Request& req, httplib::Response& res) {
            std::string id;
            if (req.has_param("id")) {
                id = req.get_param_value("id");
            }
            if (id.empty()) {
                set_json_error(res, 400, "InvalidArgument", "Missing id query parameter");
                return;
            }
            auto st = gallery.delete_output_file(id);
            if (!st.ok()) {
                const int code = (st.code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(st.code()), st.message());
                return;
            }
            res.set_content("{\"deleted\":true}", "application/json; charset=utf-8");
        });

        svr.Get(R"(/outputs/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
            const std::string rel = url_decode(req.matches[1].str());
            auto resolved = gallery.resolve_output_file(rel);
            if (!resolved.ok()) {
                const int code = (resolved.status().code() == ErrorCode::InvalidArgument) ? 400 : 404;
                set_json_error(res, code, error_code_name(resolved.status().code()), resolved.status().message());
                return;
            }
            const std::string bytes = read_file_bytes(resolved.value());
            if (bytes.empty()) {
                set_json_error(res, 404, "IoError", "Unable to read PNG output");
                return;
            }
            res.set_header("Cache-Control", "public, max-age=86400");
            res.set_content(bytes, "image/png");
        });

        svr.Get("/api/designs", [this](const httplib::Request&, httplib::Response& res) {
            std::lock_guard<std::mutex> lock(designs_mutex);
            nlohmann::json list = nlohmann::json::array();
            std::error_code ec;
            const std::filesystem::path dir = designs_root_dir(registry);
            if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (ec || !entry.is_regular_file(ec)) continue;
                    if (entry.path().extension() != ".json") continue;
                    const std::string raw = read_file_bytes(path_to_utf8_str(entry.path()));
                    if (raw.empty()) continue;
                    try {
                        auto parsed = nlohmann::json::parse(raw);
                        if (parsed.is_object() && parsed.contains("id") && parsed["id"].is_string()) {
                            list.push_back(std::move(parsed));
                        }
                    } catch (...) {
                        // Skip corrupted design file
                    }
                }
            }
            std::sort(list.begin(), list.end(), [](const nlohmann::json& a, const nlohmann::json& b) {
                const std::string ua = a.value("updated_at", std::string{});
                const std::string ub = b.value("updated_at", std::string{});
                return ua > ub;
            });
            res.set_content(nlohmann::json({{"designs", std::move(list)}}).dump(), "application/json; charset=utf-8");
        });

        svr.Put("/api/designs", [this](const httplib::Request& req, httplib::Response& res) {
            nlohmann::json body;
            try {
                body = nlohmann::json::parse(req.body);
            } catch (const std::exception& e) {
                set_json_error(res, 400, "ParseError", std::string("Invalid JSON: ") + e.what());
                return;
            }
            if (!body.is_object() || !body.contains("id") || !body["id"].is_string()) {
                set_json_error(res, 400, "InvalidArgument", "Missing string design id");
                return;
            }
            const std::string id = body["id"].get<std::string>();
            if (!is_valid_design_id(id)) {
                set_json_error(res, 400, "InvalidArgument", "Invalid design id format");
                return;
            }

            std::lock_guard<std::mutex> lock(designs_mutex);
            std::error_code ec;
            const std::filesystem::path dir = designs_root_dir(registry);
            std::filesystem::create_directories(dir, ec);
            if (ec) {
                set_json_error(res, 500, "IoError", "Failed to create designs directory");
                return;
            }

            const std::filesystem::path dst = dir / (id + ".json");
            const std::filesystem::path tmp = dir / (id + ".json.tmp");
            const std::string serialized = body.dump(2);
            {
                std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
                if (!ofs) {
                    set_json_error(res, 500, "IoError", "Failed to open temporary design file");
                    return;
                }
                ofs.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
                if (!ofs) {
                    set_json_error(res, 500, "IoError", "Failed to write design file");
                    return;
                }
            }
            std::filesystem::rename(tmp, dst, ec);
            if (ec) {
                std::filesystem::remove(tmp, ec);
                set_json_error(res, 500, "IoError", "Failed to save design file");
                return;
            }
            res.set_content(nlohmann::json({{"saved", true}, {"design", body}}).dump(), "application/json; charset=utf-8");
        });

        svr.Delete("/api/designs", [this](const httplib::Request& req, httplib::Response& res) {
            if (!req.has_param("id")) {
                set_json_error(res, 400, "InvalidArgument", "Missing id query parameter");
                return;
            }
            const std::string id = req.get_param_value("id");
            if (!is_valid_design_id(id)) {
                set_json_error(res, 400, "InvalidArgument", "Invalid design id format");
                return;
            }

            std::lock_guard<std::mutex> lock(designs_mutex);
            std::error_code ec;
            const std::filesystem::path target = designs_root_dir(registry) / (id + ".json");
            if (!std::filesystem::exists(target, ec) || !std::filesystem::is_regular_file(target, ec)) {
                set_json_error(res, 404, "NotFound", "Design not found");
                return;
            }
            if (!std::filesystem::remove(target, ec) || ec) {
                set_json_error(res, 500, "IoError", "Failed to delete design file");
                return;
            }
            res.set_content("{\"deleted\":true}", "application/json; charset=utf-8");
        });
    }
};

HttpServer::HttpServer(
    ModelRegistry& registry,
    GalleryStore& gallery,
    JobManager& jobs,
    EmbeddedAssets& assets,
    SystemControlCallbacks sys_ctrl)
    : impl_(std::make_unique<Impl>(registry, gallery, jobs, assets, std::move(sys_ctrl))) {}

HttpServer::~HttpServer() {
    stop();
}

int HttpServer::bind_and_listen_async(const std::string& host, int port) {
    int actual_port = port;
    if (port == 0) {
        actual_port = impl_->svr.bind_to_any_port(host.c_str());
        if (actual_port <= 0) {
            return -1;
        }
    } else {
        if (!impl_->svr.bind_to_port(host.c_str(), port)) {
            return -1;
        }
    }
    bound_port_ = actual_port;
    impl_->async_thread = std::thread([this]() {
        impl_->svr.listen_after_bind();
    });
    for (int i = 0; i < 100 && !impl_->svr.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return bound_port_;
}

bool HttpServer::listen_blocking(const std::string& host, int port, std::function<void()> on_ready) {
    if (!impl_->svr.bind_to_port(host.c_str(), port)) {
        return false;
    }
    bound_port_ = port;

    std::atomic<bool> listen_finished{false};
    std::thread ready_thread;
    if (on_ready) {
        ready_thread = std::thread([this, &listen_finished, cb = std::move(on_ready)]() {
            while (!impl_->svr.is_running() && !listen_finished.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (impl_->svr.is_running() && !listen_finished.load(std::memory_order_acquire)) {
                cb();
            }
        });
    }

    const bool ok = impl_->svr.listen_after_bind();
    listen_finished.store(true, std::memory_order_release);
    if (ready_thread.joinable()) {
        ready_thread.join();
    }
    return ok;
}

void HttpServer::stop() {
    if (!impl_) return;
    impl_->svr.stop();
    if (impl_->async_thread.joinable()) {
        impl_->async_thread.join();
    }
}

bool HttpServer::is_running() const {
    return impl_ && impl_->svr.is_running();
}

} // namespace cmoss::server
