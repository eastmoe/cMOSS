#pragma once

#include <string>
#include <utility>
#include <variant>

namespace cmoss {

enum class ErrorCode {
    Ok = 0,
    InvalidArgument,
    IoError,
    ParseError,
    CudaError,
    OutOfMemory,
    NotImplemented,
    UnsupportedArch,
    Cancelled,
    InternalError
};

inline const char* error_code_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::Ok: return "Ok";
        case ErrorCode::InvalidArgument: return "InvalidArgument";
        case ErrorCode::IoError: return "IoError";
        case ErrorCode::ParseError: return "ParseError";
        case ErrorCode::CudaError: return "CudaError";
        case ErrorCode::OutOfMemory: return "OutOfMemory";
        case ErrorCode::NotImplemented: return "NotImplemented";
        case ErrorCode::UnsupportedArch: return "UnsupportedArch";
        case ErrorCode::Cancelled: return "Cancelled";
        case ErrorCode::InternalError: return "InternalError";
    }
    return "Unknown";
}

class Status {
public:
    Status() = default;
    Status(ErrorCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    static Status Ok() { return Status(); }
    static Status Error(ErrorCode code, std::string message) {
        return Status(code, std::move(message));
    }

    bool ok() const { return code_ == ErrorCode::Ok; }
    explicit operator bool() const { return ok(); }
    ErrorCode code() const { return code_; }
    const std::string& message() const { return message_; }

    std::string to_string() const {
        if (ok()) return "Ok";
        return std::string(error_code_name(code_)) + ": " + message_;
    }

private:
    ErrorCode code_ = ErrorCode::Ok;
    std::string message_;
};

template <typename T>
class Result {
public:
    Result(const T& value) : data_(value) {}
    Result(T&& value) : data_(std::move(value)) {}
    Result(const Status& status) : data_(status) {}
    Result(Status&& status) : data_(std::move(status)) {}

    bool ok() const { return std::holds_alternative<T>(data_); }
    explicit operator bool() const { return ok(); }

    const T& value() const& { return std::get<T>(data_); }
    T& value() & { return std::get<T>(data_); }
    T&& value() && { return std::get<T>(std::move(data_)); }

    const Status& status() const {
        static const Status ok_status = Status::Ok();
        return ok() ? ok_status : std::get<Status>(data_);
    }

private:
    std::variant<T, Status> data_;
};

} // namespace cmoss

#define CMOSS_RETURN_IF_ERROR(expr) \
    do { \
        const ::cmoss::Status _cmoss_st = (expr); \
        if (!_cmoss_st.ok()) return _cmoss_st; \
    } while (0)

#define CMOSS_CHECK_CUDA(expr) \
    do { \
        const cudaError_t _cmoss_err = (expr); \
        if (_cmoss_err != cudaSuccess) { \
            return ::cmoss::Status::Error( \
                _cmoss_err == cudaErrorMemoryAllocation ? ::cmoss::ErrorCode::OutOfMemory : ::cmoss::ErrorCode::CudaError, \
                std::string(#expr) + " failed: " + cudaGetErrorString(_cmoss_err)); \
        } \
    } while (0)
