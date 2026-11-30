// Request and response content codings on the wire, with the httplib build configuration and the
// error rendering the server uses: compressed request bodies decode before a handler reads them,
// the payload limit applies to the decoded size, and codings httplib cannot decode are refused in
// the route's protocol. Responses are encoded only for clients that accept it, never for SSE.

#include "serve/http_server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <zlib.h>
#include <zstd.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string zstd_encode(const std::string& text) {
    std::string out(ZSTD_compressBound(text.size()), '\0');
    const std::size_t size = ZSTD_compress(out.data(), out.size(), text.data(), text.size(), 3);
    if (ZSTD_isError(size)) { throw std::runtime_error(ZSTD_getErrorName(size)); }
    out.resize(size);
    return out;
}

// window_bits 31 writes a gzip member, 15 a zlib stream (HTTP's "deflate").
std::string zlib_encode(const std::string& text, int window_bits) {
    z_stream stream{};
    if (deflateInit2(&stream, Z_BEST_COMPRESSION, Z_DEFLATED, window_bits, 8,
                     Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("deflateInit2 failed");
    }
    std::string out(deflateBound(&stream, static_cast<uLong>(text.size())), '\0');
    stream.next_in   = reinterpret_cast<Bytef*>(const_cast<char*>(text.data()));
    stream.avail_in  = static_cast<uInt>(text.size());
    stream.next_out  = reinterpret_cast<Bytef*>(out.data());
    stream.avail_out = static_cast<uInt>(out.size());
    const int result = deflate(&stream, Z_FINISH);
    out.resize(stream.total_out);
    deflateEnd(&stream);
    if (result != Z_STREAM_END) { throw std::runtime_error("deflate did not finish"); }
    return out;
}

} // namespace

int main() {
    int failures = 0;
    ninfer::product::ServeOptions options;
    options.max_request_bytes = 4096;

    httplib::Server server;
    server.set_payload_max_length(options.max_request_bytes);
    server.set_error_handler([&options](const httplib::Request& request, httplib::Response& response) {
        return ninfer::serve::handle_unrendered_http_error(options, request, response);
    });
    // The server's POST routes refuse a body httplib left encoded before the handler reads it.
    server.Post("/v1/systemone", [](const httplib::Request& req, httplib::Response& res) {
        if (const auto error = ninfer::serve::unsupported_content_encoding(req)) {
            ninfer::serve::write_typesafe_error(res, *error);
            return;
        }
        res.set_content(Json{{"body", req.body}}.dump(), "application/json");
    });
    server.Get("/json", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(Json{{"text", std::string(2048, 'a')}}.dump(), "application/json");
    });
    server.Get("/events", [](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider("text/event-stream",
                                         [](std::size_t, httplib::DataSink& sink) {
                                             const std::string event = "data: {}\n\n";
                                             sink.write(event.data(), event.size());
                                             sink.done();
                                             return true;
                                         });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) { return check(false, "failed to bind the loopback test server"); }
    std::thread listener([&server] { server.listen_after_bind(); });
    server.wait_until_ready();

    const std::string request =
        Json{{"model", "jev-latest"},
             {"state", std::string(1500, 's')},
             {"questions", Json{{"q", Json{{"type", "noul"}, {"instructions", "Is it s?"}}}}}}
            .dump();
    const auto post = [&](const std::string& body, const char* coding) {
        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(std::chrono::seconds(5));
        client.set_read_timeout(std::chrono::seconds(5));
        httplib::Headers headers;
        if (coding != nullptr) { headers.emplace("Content-Encoding", coding); }
        return client.Post("/v1/systemone", headers, body, "application/json");
    };
    const auto echoed = [&](const httplib::Result& result) {
        return result && result->status == 200 &&
               Json::parse(result->body).at("body").get<std::string>() == request;
    };

    failures += check(echoed(post(request, nullptr)), "an uncompressed body was not passed through");
    failures += check(echoed(post(zstd_encode(request), "zstd")),
                      "a zstd body (TypeSafe SDK default) was not decoded");
    failures += check(echoed(post(zlib_encode(request, 31), "gzip")), "a gzip body was not decoded");
    failures += check(echoed(post(zlib_encode(request, 31), "GZip")),
                      "a gzip body with a mixed-case coding was not decoded");
    failures += check(echoed(post(zlib_encode(request, 15), "deflate")),
                      "a deflate body was not decoded");

    const auto detail = [](const httplib::Result& result, int status) -> Json {
        if (!result || result->status != status) { return Json(); }
        const Json body = Json::parse(result->body, nullptr, false);
        return body.is_object() && body.contains("detail") ? body.at("detail") : Json();
    };
    const Json corrupt = detail(post(std::string("not zstd at all"), "zstd"), 400);
    failures += check(corrupt.is_object() && corrupt.value("error_type", "") == "api_usage_error" &&
                          corrupt.value("message", "").find("zstd") != std::string::npos,
                      "an undecodable zstd body did not answer a TypeSafe 400");

    // A small wire body that decodes past the limit is a payload-limit rejection, not a bomb.
    const std::string expanding =
        Json{{"model", "m"}, {"state", std::string(64 * 1024, ' ')}, {"questions", Json::object()}}
            .dump();
    const std::string bomb = zstd_encode(expanding);
    const Json too_large = detail(post(bomb, "zstd"), 413);
    failures += check(bomb.size() < options.max_request_bytes && too_large.is_object() &&
                          too_large.value("message", "").find("4096 bytes") != std::string::npos,
                      "a body over the payload limit once decoded was not a TypeSafe 413");

    const Json stacked = detail(post(zlib_encode(zstd_encode(request), 31), "zstd, gzip"), 415);
    failures += check(stacked.is_object() &&
                          stacked.value("message", "").find("zstd, gzip") != std::string::npos,
                      "a body with two codings was not a TypeSafe 415");
    failures += check(detail(post(zlib_encode(request, 31), "x-gzip"), 415).is_object(),
                      "an x-gzip body reached the handler undecoded");
    // httplib refuses brotli before reading the body, and closing a socket with unread bytes can
    // reset the connection ahead of the answer, so its 415 rendering is covered without a socket
    // in the error-handler test.

    // Response codings: httplib's client advertises gzip, deflate and zstd and decodes the answer.
    {
        httplib::Client client("127.0.0.1", port);
        const httplib::Result json = client.Get("/json");
        failures += check(json && json->status == 200 &&
                              json->get_header_value("Content-Encoding") == "gzip" &&
                              Json::parse(json->body).at("text").get<std::string>().size() == 2048,
                          "a JSON answer to a client accepting gzip was not gzip-encoded");
        const httplib::Result events = client.Get("/events");
        failures += check(events && events->status == 200 &&
                              !events->has_header("Content-Encoding") &&
                              events->body == "data: {}\n\n",
                          "an SSE stream was encoded, which would hold events back");
        const httplib::Result identity =
            client.Get("/json", httplib::Headers{{"Accept-Encoding", "identity"}});
        failures += check(identity && identity->status == 200 &&
                              !identity->has_header("Content-Encoding"),
                          "an answer was encoded for a client that accepts none");
    }

    server.stop();
    listener.join();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
