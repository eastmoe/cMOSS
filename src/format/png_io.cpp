#include "cmoss/format/png_io.hpp"
#include "cmoss/memory/prompt_cache.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace cmoss {

namespace {

constexpr uint8_t kPngSignature[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

void write_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const size_t crc_start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0 && data != nullptr) {
        out.insert(out.end(), data, data + len);
    }
    const uint32_t crc = crc32_ieee(out.data() + crc_start, 4 + len);
    append_be32(out, crc);
}

std::filesystem::path utf8_to_path(const std::string& p) {
    return std::filesystem::path(std::u8string(p.begin(), p.end()));
}

} // namespace

Result<std::vector<uint8_t>> encode_png_rgb8(
    int width,
    int height,
    const uint8_t* rgb_data,
    const std::string& cmoss_meta_json) {
    if (width <= 0 || height <= 0 || !rgb_data) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid PNG dimensions or null pixel buffer");
    }

    const size_t row_bytes = static_cast<size_t>(width) * 3;
    const size_t raw_scanlines_bytes = static_cast<size_t>(height) * (1 + row_bytes);

    // Build zlib stream with RFC 1951 stored blocks
    std::vector<uint8_t> zlib_stream;
    const size_t num_blocks = std::max<size_t>(1, (raw_scanlines_bytes + 65534) / 65535);
    zlib_stream.reserve(2 + raw_scanlines_bytes + num_blocks * 5 + 4);
    zlib_stream.push_back(0x78);
    zlib_stream.push_back(0x01);

    uint32_t s1 = 1;
    uint32_t s2 = 0;
    constexpr uint32_t kAdlerMod = 65521u;

    // Stream scanlines into stored blocks of at most 65535 bytes
    size_t scan_y = 0;
    size_t scan_pos = 0; // 0 = filter byte, 1..row_bytes = rgb byte
    size_t remaining = raw_scanlines_bytes;

    auto next_byte = [&]() -> uint8_t {
        uint8_t b = 0;
        if (scan_pos == 0) {
            b = 0;
        } else {
            b = rgb_data[scan_y * row_bytes + (scan_pos - 1)];
        }
        ++scan_pos;
        if (scan_pos == 1 + row_bytes) {
            scan_pos = 0;
            ++scan_y;
        }
        s1 = (s1 + b) % kAdlerMod;
        s2 = (s2 + s1) % kAdlerMod;
        return b;
    };

    while (remaining > 0) {
        const size_t blk_len = std::min<size_t>(65535, remaining);
        const bool is_last = (remaining == blk_len);
        zlib_stream.push_back(is_last ? 0x01 : 0x00);
        const uint16_t len16 = static_cast<uint16_t>(blk_len);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib_stream.push_back(static_cast<uint8_t>(len16 & 0xFF));
        zlib_stream.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFF));
        zlib_stream.push_back(static_cast<uint8_t>(nlen16 & 0xFF));
        zlib_stream.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFF));
        for (size_t i = 0; i < blk_len; ++i) {
            zlib_stream.push_back(next_byte());
        }
        remaining -= blk_len;
    }

    append_be32(zlib_stream, (s2 << 16) | s1);

    std::vector<uint8_t> png;
    png.reserve(8 + 25 + cmoss_meta_json.size() + 64 + zlib_stream.size() + 64);
    png.insert(png.end(), kPngSignature, kPngSignature + 8);

    // IHDR
    std::vector<uint8_t> ihdr;
    append_be32(ihdr, static_cast<uint32_t>(width));
    append_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    write_chunk(png, "IHDR", ihdr.data(), ihdr.size());

    // iTXt (cmoss_meta)
    if (!cmoss_meta_json.empty()) {
        std::vector<uint8_t> itxt;
        const std::string kw = "cmoss_meta";
        itxt.insert(itxt.end(), kw.begin(), kw.end());
        itxt.push_back(0); // null-terminated keyword
        itxt.push_back(0); // compression flag = 0 (uncompressed)
        itxt.push_back(0); // compression method = 0
        itxt.push_back(0); // language tag = ""
        itxt.push_back(0); // translated keyword = ""
        itxt.insert(itxt.end(), cmoss_meta_json.begin(), cmoss_meta_json.end());
        write_chunk(png, "iTXt", itxt.data(), itxt.size());
    }

    // IDAT (split into <= 16 MiB chunks)
    constexpr size_t kMaxIdatBytes = 16ULL * 1024 * 1024;
    for (size_t off = 0; off < zlib_stream.size(); off += kMaxIdatBytes) {
        const size_t chunk = std::min(kMaxIdatBytes, zlib_stream.size() - off);
        write_chunk(png, "IDAT", zlib_stream.data() + off, chunk);
    }

    // IEND
    write_chunk(png, "IEND", nullptr, 0);
    return png;
}

Status write_png_rgb8(
    const std::string& path,
    int width,
    int height,
    const uint8_t* rgb_data,
    const std::string& cmoss_meta_json) {
    auto encoded = encode_png_rgb8(width, height, rgb_data, cmoss_meta_json);
    if (!encoded.ok()) {
        return encoded.status();
    }
    const auto& png = encoded.value();

    const std::filesystem::path fspath = utf8_to_path(path);
    if (fspath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(fspath.parent_path(), ec);
        if (ec) {
            return Status::Error(ErrorCode::IoError, "Failed to create PNG output directory: " + ec.message());
        }
    }

    std::ofstream ofs(fspath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Cannot open PNG file for writing: " + path);
    }
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Failed while writing PNG file: " + path);
    }
    return Status::Ok();
}

Result<std::pair<int, int>> read_png_dimensions(const std::string& path) {
    std::ifstream ifs(utf8_to_path(path), std::ios::binary);
    if (!ifs) {
        return Status::Error(ErrorCode::IoError, "Cannot open PNG file: " + path);
    }
    uint8_t header[24]{};
    ifs.read(reinterpret_cast<char*>(header), sizeof(header));
    if (ifs.gcount() < static_cast<std::streamsize>(sizeof(header))) {
        return Status::Error(ErrorCode::ParseError, "PNG header truncated: " + path);
    }
    if (std::memcmp(header, kPngSignature, 8) != 0 || std::memcmp(header + 12, "IHDR", 4) != 0) {
        return Status::Error(ErrorCode::ParseError, "Invalid PNG signature/IHDR: " + path);
    }
    const int w = static_cast<int>(read_be32(header + 16));
    const int h = static_cast<int>(read_be32(header + 20));
    if (w <= 0 || h <= 0) {
        return Status::Error(ErrorCode::ParseError, "Invalid PNG dimensions in: " + path);
    }
    return std::pair<int, int>{w, h};
}

Result<std::string> read_png_text_chunk(
    const std::string& path,
    const std::string& keyword) {
    std::ifstream ifs(utf8_to_path(path), std::ios::binary);
    if (!ifs) {
        return Status::Error(ErrorCode::IoError, "Cannot open PNG file: " + path);
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff size = ifs.tellg();
    if (size < 8) {
        return Status::Error(ErrorCode::ParseError, "File too small to be a PNG: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    ifs.read(reinterpret_cast<char*>(buf.data()), size);

    if (std::memcmp(buf.data(), kPngSignature, 8) != 0) {
        return Status::Error(ErrorCode::ParseError, "Invalid PNG signature: " + path);
    }

    size_t pos = 8;
    while (pos + 12 <= buf.size()) {
        const uint32_t len = read_be32(buf.data() + pos);
        const uint8_t* type = buf.data() + pos + 4;
        const size_t data_pos = pos + 8;
        if (data_pos + static_cast<size_t>(len) + 4 > buf.size()) {
            return Status::Error(ErrorCode::ParseError, "Truncated PNG chunk in: " + path);
        }
        const uint8_t* data = buf.data() + data_pos;

        if (std::memcmp(type, "iTXt", 4) == 0) {
            const uint8_t* nul = static_cast<const uint8_t*>(std::memchr(data, 0, len));
            if (nul) {
                const std::string kw(reinterpret_cast<const char*>(data), static_cast<size_t>(nul - data));
                if (kw == keyword) {
                    const size_t after_kw = static_cast<size_t>(nul - data) + 1;
                    if (after_kw + 2 <= len) {
                        const uint8_t comp_flag = data[after_kw];
                        if (comp_flag != 0) {
                            return Status::Error(ErrorCode::ParseError, "Compressed iTXt is not supported");
                        }
                        size_t p = after_kw + 2;
                        // skip language tag
                        while (p < len && data[p] != 0) ++p;
                        if (p < len) ++p;
                        // skip translated keyword
                        while (p < len && data[p] != 0) ++p;
                        if (p < len) ++p;
                        return std::string(reinterpret_cast<const char*>(data + p), len - p);
                    }
                }
            }
        } else if (std::memcmp(type, "tEXt", 4) == 0) {
            const uint8_t* nul = static_cast<const uint8_t*>(std::memchr(data, 0, len));
            if (nul) {
                const std::string kw(reinterpret_cast<const char*>(data), static_cast<size_t>(nul - data));
                if (kw == keyword) {
                    const size_t text_off = static_cast<size_t>(nul - data) + 1;
                    return std::string(reinterpret_cast<const char*>(data + text_off), len - text_off);
                }
            }
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos = data_pos + static_cast<size_t>(len) + 4;
    }

    return Status::Error(ErrorCode::ParseError, "PNG chunk '" + keyword + "' not found in: " + path);
}

Result<std::string> read_png_cmoss_meta(const std::string& path) {
    return read_png_text_chunk(path, "cmoss_meta");
}

Result<std::string> compute_file_fingerprint(const std::string& path) {
    std::ifstream ifs(utf8_to_path(path), std::ios::binary);
    if (!ifs) {
        return Status::Error(ErrorCode::IoError, "Cannot open file for fingerprint: " + path);
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff fsize = ifs.tellg();
    ifs.seekg(0, std::ios::beg);

    constexpr size_t kHeadBytes = 64ULL * 1024;
    const size_t to_read = std::min<size_t>(kHeadBytes, static_cast<size_t>(std::max<std::streamoff>(0, fsize)));
    std::string payload = std::to_string(fsize) + ":";
    const size_t prefix_len = payload.size();
    payload.resize(prefix_len + to_read);
    if (to_read > 0) {
        ifs.read(payload.data() + prefix_len, static_cast<std::streamsize>(to_read));
    }
    return sha256_hex(payload);
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data || len == 0) return {};

    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const bool has_b1 = (i + 1) < len;
        const bool has_b2 = (i + 2) < len;
        const uint32_t b1 = has_b1 ? data[i + 1] : 0;
        const uint32_t b2 = has_b2 ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;

        out.push_back(kAlphabet[(triple >> 18) & 0x3F]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3F]);
        out.push_back(has_b1 ? kAlphabet[(triple >> 6) & 0x3F] : '=');
        out.push_back(has_b2 ? kAlphabet[triple & 0x3F] : '=');
    }
    return out;
}

} // namespace cmoss
