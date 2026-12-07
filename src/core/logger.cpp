#include "cmoss/core/logger.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <iomanip>

namespace cmoss {

namespace {

const char* level_tag(LogLevel level) {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO ";
}

const char* base_filename(const char* path) {
    if (!path) return "";
    const char* last = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') last = p + 1;
    }
    return last;
}

} // namespace

Logger& Logger::instance() {
    static Logger inst;
    return inst;
}

void Logger::set_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex_);
    level_ = level;
}

LogLevel Logger::level() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return level_;
}

void Logger::set_sink(LogSink sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    sink_ = std::move(sink);
}

void Logger::set_progress_sink(ProgressSink sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress_sink_ = std::move(sink);
}

void Logger::log(LogLevel level, const char* file, int line, std::string_view msg) {
    std::string formatted;
    LogSink sink_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (static_cast<int>(level) < static_cast<int>(level_)) return;

        const auto now = std::chrono::system_clock::now();
        const auto t = std::chrono::system_clock::to_time_t(now);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
        std::tm tm_buf{};
#ifdef _WIN32
        localtime_s(&tm_buf, &t);
#else
        localtime_r(&t, &tm_buf);
#endif

        char header[128];
        const int hlen = std::snprintf(
            header,
            sizeof(header),
            "[%02d:%02d:%02d.%03lld] [%s] (%s:%d) ",
            tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
            static_cast<long long>(ms),
            level_tag(level),
            base_filename(file),
            line);
        if (hlen > 0) {
            formatted.append(header, static_cast<size_t>(hlen));
        }
        formatted.append(msg);

        std::fwrite(formatted.data(), 1, formatted.size(), stderr);
        std::fputc('\n', stderr);
        std::fflush(stderr);

        sink_copy = sink_;
    }

    if (sink_copy) {
        sink_copy(formatted);
    }
}

void Logger::log_raw(std::string_view text) {
    LogSink sink_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!text.empty()) {
            std::fwrite(text.data(), 1, text.size(), stderr);
            if (text.back() != '\n') {
                std::fputc('\n', stderr);
            }
            std::fflush(stderr);
        }
        sink_copy = sink_;
    }

    if (sink_copy && !text.empty()) {
        size_t start = 0;
        while (start < text.size()) {
            size_t end = text.find('\n', start);
            if (end == std::string_view::npos) {
                end = text.size();
            }
            std::string_view line = text.substr(start, end - start);
            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }
            sink_copy(line);
            start = (end < text.size()) ? (end + 1) : text.size();
        }
    }
}

void Logger::update_progress(std::string_view line) {
    ProgressSink progress_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        progress_copy = progress_sink_;
    }
    if (progress_copy) {
        progress_copy(line);
    }
}

void Logger::finish_progress(std::string_view final_line) {
    LogSink sink_copy;
    ProgressSink progress_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        sink_copy = sink_;
        progress_copy = progress_sink_;
    }
    if (sink_copy && !final_line.empty()) {
        sink_copy(final_line);
    }
    if (progress_copy) {
        progress_copy("");
    }
}

} // namespace cmoss
