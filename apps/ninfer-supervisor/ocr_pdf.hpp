#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::supervisor {

inline constexpr std::size_t kOcrPdfMaxBytes = 32u * 1024u * 1024u;

struct OcrPdfPage {
    std::string png;
    int pages;
};

struct OcrPdfUnsupportedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One-based page number. The page image and document stay in memory.
OcrPdfPage render_ocr_pdf_page(std::string_view pdf, int page, int max_edge);

} // namespace ninfer::supervisor
