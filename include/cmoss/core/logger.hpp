#pragma once

#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace cmoss {

enum class LogLevel {
    Trace = 0,
    Debug,
    Info,
    Warn,
    Error
};

class Logger {
public:
    using LogSink = std::function<void(std::string_view)>;
    using ProgressSink = std::function<void(std::string_view)>;

    static Logger& instance();

    void set_level(LogLevel level);
    LogLevel level() const;

    void set_sink(LogSink sink);
    void set_progress_sink(ProgressSink sink);

    void log(LogLevel level, const char* file, int line, std::string_view msg);
    void log_raw(std::string_view text);
    void update_progress(std::string_view line);
    void finish_progress(std::string_view final_line);

private:
    Logger() = default;
    mutable std::mutex mutex_;
    LogLevel level_ = LogLevel::Info;
    LogSink sink_;
    ProgressSink progress_sink_;
};

namespace detail {
inline void append_stream(std::ostringstream&) {}

template <typename T, typename... Args>
void append_stream(std::ostringstream& oss, T&& first, Args&&... rest) {
    oss << std::forward<T>(first);
    append_stream(oss, std::forward<Args>(rest)...);
}

template <typename... Args>
std::string format_log(Args&&... args) {
    std::ostringstream oss;
    append_stream(oss, std::forward<Args>(args)...);
    return oss.str();
}
} // namespace detail

} // namespace cmoss

#define CMOSS_LOG(lvl, ...) \
    do { \
        if (static_cast<int>(lvl) >= static_cast<int>(::cmoss::Logger::instance().level())) { \
            ::cmoss::Logger::instance().log(lvl, __FILE__, __LINE__, ::cmoss::detail::format_log(__VA_ARGS__)); \
        } \
    } while (0)

#define CMOSS_LOG_TRACE(...) CMOSS_LOG(::cmoss::LogLevel::Trace, __VA_ARGS__)
#define CMOSS_LOG_DEBUG(...) CMOSS_LOG(::cmoss::LogLevel::Debug, __VA_ARGS__)
#define CMOSS_LOG_INFO(...)  CMOSS_LOG(::cmoss::LogLevel::Info, __VA_ARGS__)
#define CMOSS_LOG_WARN(...)  CMOSS_LOG(::cmoss::LogLevel::Warn, __VA_ARGS__)
#define CMOSS_LOG_ERROR(...) CMOSS_LOG(::cmoss::LogLevel::Error, __VA_ARGS__)
