#pragma once

#include "cmoss/core/status.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cmoss {

// Encodes an 8-bit RGB PNG into memory with optional UTF-8 `cmoss_meta` iTXt chunk.
Result<std::vector<uint8_t>> encode_png_rgb8(
    int width,
    int height,
    const uint8_t* rgb_data,
    const std::string& cmoss_meta_json = "");

// Writes an 8-bit RGB PNG file with optional UTF-8 `cmoss_meta` iTXt chunk.
Status write_png_rgb8(
    const std::string& path,
    int width,
    int height,
    const uint8_t* rgb_data,
    const std::string& cmoss_meta_json = "");

// Reads width and height from a PNG IHDR chunk without reading the entire file.
Result<std::pair<int, int>> read_png_dimensions(const std::string& path);

// Reads an uncompressed iTXt or tEXt chunk by keyword from a PNG file.
Result<std::string> read_png_text_chunk(
    const std::string& path,
    const std::string& keyword);

// Convenience wrapper for reading the `cmoss_meta` chunk.
Result<std::string> read_png_cmoss_meta(const std::string& path);

// Fast fingerprint: SHA-256 of "<file_size>:<first_64KiB_bytes>".
Result<std::string> compute_file_fingerprint(const std::string& path);

// Standard RFC 4648 Base64 encoding and decoding.
std::string base64_encode(const uint8_t* data, size_t len);
Result<std::vector<uint8_t>> base64_decode(std::string_view b64);

// Decodes PNG / JPEG / WebP / BMP bytes or file into tightly packed RGB uint8 [H * W * 3].
Status decode_image_rgb8(
    const uint8_t* bytes,
    size_t len,
    int& out_w,
    int& out_h,
    std::vector<uint8_t>& out_rgb8);

Status decode_image_file_rgb8(
    const std::string& utf8_path,
    int& out_w,
    int& out_h,
    std::vector<uint8_t>& out_rgb8);

// High-quality WIC scaler for RGB uint8 images.
Status resize_rgb8_bicubic(
    const uint8_t* src,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& out_rgb8);

// Aligns pixel dimension to nearest multiple of 16 clamped in [64, 4096].
int align_resolution_16(int v);

} // namespace cmoss
