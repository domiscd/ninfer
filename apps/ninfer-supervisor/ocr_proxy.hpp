#pragma once

#include "ocr_pdf.hpp"
#include "playground_proxy.hpp"

#include <httplib.h>

#include <atomic>
#include <charconv>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::supervisor {
namespace ocr {

inline constexpr auto kSidecar = "lighton-ocr";
inline constexpr auto kModel   = "lighton-ocr-3-0.8b";

inline bool upload(const httplib::Request& req, httplib::Response& res,
                   const httplib::ContentReader& read, bool pdf, std::string& bytes) {
    if (!playground::authorize(req, res)) { return false; }
    const auto type = req.get_header_value("Content-Type");
    if (pdf ? type != "application/pdf" : (type != "image/png" && type != "image/jpeg")) {
        return playground::reject(res, 415, pdf ? "Choose a PDF document." : "Choose a PNG or JPEG image.");
    }
    const std::size_t limit = pdf ? kOcrPdfMaxBytes : (16u << 20);
    const char* too_large = pdf ? "PDFs must be at most 32 MiB." : "Images must be at most 16 MiB.";
    if (!playground::read_body(req, res, read, limit, too_large, bytes)) { return false; }
    if (bytes.empty()) { return playground::reject(res, 400, "The uploaded file is empty."); }
    if ((type == "image/png" && !bytes.starts_with("\x89PNG\r\n\x1a\n")) ||
        (type == "image/jpeg" && !bytes.starts_with("\xff\xd8\xff"))) {
        return playground::reject(res, 400, "The image does not match its file type.");
    }
    return true;
}

inline void pdf_page(const httplib::Request& req, httplib::Response& res,
                     const httplib::ContentReader& read) {
    std::string pdf;
    if (!upload(req, res, read, true, pdf)) { return; }
    const auto page = req.get_param_value("page");
    const auto edge = req.get_param_value("max_edge");
    int index = 0;
    const auto end = page.data() + page.size();
    const auto parsed = std::from_chars(page.data(), end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end || index < 1 ||
        req.get_param_value_count("page") != 1 || req.get_param_value_count("max_edge") != 1 ||
        (edge != "1540" && edge != "2200")) {
        write_engine_error(res, 400, "invalid_request_error",
                           "Use a page number starting at 1 and max_edge of 1540 or 2200.");
        return;
    }
    try {
        auto rendered = render_ocr_pdf_page(pdf, index, edge == "1540" ? 1540 : 2200);
        res.set_header("X-OCR-Pages", std::to_string(rendered.pages));
        res.set_content(std::move(rendered.png), "image/png");
    } catch (const std::invalid_argument& e) {
        write_engine_error(res, 400, "invalid_request_error", e.what());
    } catch (const OcrPdfUnsupportedError& e) {
        write_engine_error(res, 501, "unsupported", e.what());
    } catch (const std::exception&) {
        write_engine_error(res, 500, "server_error", "Could not render the PDF page.");
    }
}

inline std::string chat_body(const std::string& type, const std::string& image, int max_tokens) {
    using json = nlohmann::json;
    auto content = json::array({{{"type", "text"}, {"text", ""}}});
    content.push_back({{"type", "image_url"}, {"image_url", json::object()}});
    content.back()["image_url"]["url"] = "data:" + type + ";base64," +
                                         httplib::detail::base64_encode(image);
    json body{{"model", kModel},
              {"temperature", 0},
              {"max_tokens", max_tokens},
              {"stream", true},
              {"stream_options", {{"include_usage", true}}},
              {"chat_template_kwargs", {{"enable_thinking", false}}},
              {"messages", json::array({{{"role", "user"}}})}};
    body["messages"].front()["content"] = std::move(content);
    return body.dump();
}

} // namespace ocr

inline void add_ocr_routes(httplib::Server& server, const SupervisorConfig& cfg,
                           const SidecarManager* sidecars, const std::atomic<bool>& stopping) {
    server.Post("/api/ocr/pdf", ocr::pdf_page);
    server.Post("/api/ocr/recognize",
                [engine = playground::local_engine(cfg, ocr::kSidecar), sidecars, &stopping](
                    const httplib::Request& req, httplib::Response& res,
                    const httplib::ContentReader& read) {
        std::string image;
        if (!ocr::upload(req, res, read, false, image)) { return; }
        const auto limit = req.get_param_value("max_tokens");
        if (req.has_param("max_tokens") && (req.get_param_value_count("max_tokens") != 1 ||
                                            (limit != "3072" && limit != "6144"))) {
            write_engine_error(res, 400, "invalid_request_error", "Choose 3072 or 6144 output tokens.");
            return;
        }
        if (!engine || !playground::ready(sidecars, ocr::kSidecar)) {
            write_engine_error(res, 503, "server_error",
                               "The local LightOnOCR sidecar is unavailable. Check Monitor → Sidecars.");
            return;
        }
        // Keep disconnect handling from the browser request, but none of its headers.
        httplib::Request chat;
        chat.method = "POST";
        chat.is_connection_closed = req.is_connection_closed;
        chat.set_header("Content-Type", "application/json");
        chat.set_header("Accept", "text/event-stream");
        chat.body = ocr::chat_body(req.get_header_value("Content-Type"), image,
                                   limit == "6144" ? 6144 : 3072);
        forward_to_engine(chat, res, *engine, stopping, "/v1/chat/completions");
    });
}

} // namespace ninfer::supervisor
