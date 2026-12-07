#include "cmoss/format/mmap_file.hpp"

#include <windows.h>

#include <algorithm>
#include <new>
#include <utility>

namespace cmoss {

namespace {

std::wstring utf8_to_wide(const std::string& str) {
    if (str.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, str.data(), static_cast<int>(str.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, str.data(), static_cast<int>(str.size()), wide.data(), needed);
    return wide;
}

std::string format_win32_error(DWORD err) {
    LPSTR buf = nullptr;
    const DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg;
    if (len > 0 && buf) {
        msg.assign(buf, len);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n')) msg.pop_back();
    }
    if (buf) LocalFree(buf);
    if (msg.empty()) msg = "Win32 error " + std::to_string(err);
    return msg;
}

} // namespace

MmapFile::~MmapFile() {
    close();
}

MmapFile::MmapFile(MmapFile&& other) noexcept
    : file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_),
      view_(other.view_),
      size_(other.size_),
      path_(std::move(other.path_)),
      cached_bytes_(std::move(other.cached_bytes_)) {
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
    other.view_ = nullptr;
    other.size_ = 0;
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        close();
        file_handle_ = other.file_handle_;
        mapping_handle_ = other.mapping_handle_;
        view_ = other.view_;
        size_ = other.size_;
        path_ = std::move(other.path_);
        cached_bytes_ = std::move(other.cached_bytes_);
        other.file_handle_ = nullptr;
        other.mapping_handle_ = nullptr;
        other.view_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MmapFile::close() {
    if (view_) {
        UnmapViewOfFile(view_);
        view_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    cached_bytes_.reset();
    size_ = 0;
}

bool MmapFile::cache_in_pageable_ram() {
    if (cached_bytes_) return true;
    if (!view_) return false;

    // Let Windows read ahead while filling the RAM cache. Reopen by handle
    // so the sequential reader refers to the same file as the mapping.
    HANDLE sequential = ReOpenFile(file_handle_, GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   FILE_FLAG_SEQUENTIAL_SCAN);
    if (sequential == INVALID_HANDLE_VALUE) return false;
    const std::unique_ptr<void, decltype(&CloseHandle)> source(sequential, CloseHandle);

    const size_t bytes = static_cast<size_t>(size_);
    auto copy = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[bytes]);
    if (!copy) return false;
    constexpr size_t chunk_bytes = 8 * 1024 * 1024;
    for (size_t offset = 0; offset < bytes;) {
        const DWORD requested = static_cast<DWORD>(std::min(chunk_bytes, bytes - offset));
        DWORD bytes_read = 0;
        if (!ReadFile(source.get(), copy.get() + offset, requested, &bytes_read, nullptr) || bytes_read == 0) {
            return false;
        }
        offset += bytes_read;
    }

    close();
    size_ = bytes;
    cached_bytes_ = std::move(copy);
    return true;
}

Result<MmapFile> MmapFile::open(const std::string& utf8_path) {
    if (utf8_path.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Empty file path");
    }
    const std::wstring wpath = utf8_to_wide(utf8_path);
    if (wpath.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid UTF-8 file path: " + utf8_path);
    }

    HANDLE hFile = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        return Status::Error(ErrorCode::IoError, "Cannot open file '" + utf8_path + "': " + format_win32_error(err));
    }

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(hFile, &file_size)) {
        const DWORD err = GetLastError();
        CloseHandle(hFile);
        return Status::Error(ErrorCode::IoError, "GetFileSizeEx failed for '" + utf8_path + "': " + format_win32_error(err));
    }

    MmapFile mf;
    mf.file_handle_ = static_cast<void*>(hFile);
    mf.size_ = static_cast<uint64_t>(file_size.QuadPart);
    mf.path_ = utf8_path;

    if (mf.size_ == 0) {
        return mf;
    }

    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        const DWORD err = GetLastError();
        mf.close();
        return Status::Error(ErrorCode::IoError, "CreateFileMappingW failed for '" + utf8_path + "': " + format_win32_error(err));
    }
    mf.mapping_handle_ = static_cast<void*>(hMap);

    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        const DWORD err = GetLastError();
        mf.close();
        return Status::Error(ErrorCode::IoError, "MapViewOfFile failed for '" + utf8_path + "': " + format_win32_error(err));
    }
    mf.view_ = static_cast<const uint8_t*>(view);
    return mf;
}

} // namespace cmoss
