#include "serve/embedding_service.h"

#include "product/media_acquire/acquire.h"
#include "serve/generation_service.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {
namespace {

[[noreturn]] void throw_embed_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "input";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    }
    throw ApiException(std::move(error));
}

} // namespace

EmbeddingService::EmbeddingService(product::ServeOptions options, StartupObserver startup_observer)
    : options_(std::move(options)) {
    options_.launch.engine.purpose          = EnginePurpose::Embedding;
    options_.launch.engine.startup_observer = std::move(startup_observer);
    engine_                                 = std::make_unique<ninfer::Engine>(options_.launch.engine);
    if (engine_->purpose() != EnginePurpose::Embedding) {
        throw std::logic_error("EmbeddingService requires an Engine with EnginePurpose::Embedding");
    }
}

void EmbeddingService::acquire_media(OpenAIEmbeddingRequest& request,
                                     const std::function<bool()>& is_cancelled,
                                     bool allow_local_files) const {
    if (request.media_sources.empty()) { return; }

    for (const auto& item : request.media_sources) {
        if (item.kind == ninfer::MediaKind::Audio && !supports_audio()) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.param   = "input";
            error.code    = "audio_not_supported";
            error.message =
                "audio encoder is not loaded on this server (start without --no-audio on a multimodal artifact)";
            throw ApiException(std::move(error));
        }
        if ((item.kind == ninfer::MediaKind::Image || item.kind == ninfer::MediaKind::Video) &&
            !supports_vision()) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.param   = "input";
            error.code    = "vision_not_supported";
            error.message =
                "vision encoder is not loaded on this server (start without --no-vision on a multimodal artifact)";
            throw ApiException(std::move(error));
        }
        if (item.source.kind == ninfer::product::media_acquire::SourceKind::Path &&
            !allow_local_files) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.param   = "input";
            error.code    = "loopback_only";
            error.message = "file:// media URIs are restricted to loopback clients";
            throw ApiException(std::move(error));
        }
    }

    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(options_.launch.engine.pending_timeout_ms);
    std::size_t remaining_bytes = ninfer::kMaximumPromptMediaBytes;

    for (const auto& item : request.media_sources) {
        if (remaining_bytes == 0) {
            throw_embed_media_error(ninfer::product::media_acquire::Error(
                ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
                "request media exceeds aggregate byte limit"));
        }
        ninfer::product::media_acquire::Policy policy;
        policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
        policy.deadline     = deadline;
        policy.is_cancelled = is_cancelled;

        std::vector<std::uint8_t> bytes;
        try {
            bytes = ninfer::product::media_acquire::acquire_bytes(item.source, policy);
        } catch (const ninfer::product::media_acquire::Error& exception) {
            throw_embed_media_error(exception);
        } catch (const std::invalid_argument& exception) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.param   = "input";
            error.code    = "invalid_media";
            error.message = exception.what();
            throw ApiException(std::move(error));
        }

        remaining_bytes -= bytes.size();
        auto& mm   = std::get<ninfer::MultimodalEmbeddingInput>(
            request.engine_request.inputs.at(item.input_index));
        auto& part = mm.parts.at(item.part_index);
        part.media.kind       = item.kind;
        part.media.media_type = item.source.media_type;
        switch (item.source.kind) {
        case ninfer::product::media_acquire::SourceKind::Path:
        case ninfer::product::media_acquire::SourceKind::Url:
            part.media.source_name = item.source.value;
            break;
        case ninfer::product::media_acquire::SourceKind::Data:
            part.media.source_name = "inline-data";
            break;
        case ninfer::product::media_acquire::SourceKind::Bytes:
            part.media.source_name = "inline-bytes";
            break;
        }
        part.media.bytes = std::move(bytes);
    }
    request.media_sources.clear();
}

ninfer::EmbeddingResult EmbeddingService::embed(ninfer::EmbeddingRequest request,
                                                const std::function<bool()>& is_cancelled) const {
    try {
        ninfer::CancellationView cancellation;
        if (is_cancelled) { cancellation = ninfer::CancellationView(is_cancelled); }
        return engine_->embed(std::move(request), cancellation);
    } catch (const ninfer::RequestError& exception) {
        ApiError error = request_error_to_api_error(exception);
        if (exception.kind() == ninfer::RequestErrorKind::ContextLengthExceeded) {
            error.param = "input";
        }
        throw ApiException(std::move(error));
    } catch (const std::invalid_argument& exception) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = exception.what();
        throw ApiException(std::move(error));
    }
}

void EmbeddingService::warmup() {
    ninfer::EmbeddingRequest req;
    req.inputs.emplace_back(std::string("warmup"));
    req.truncate  = true;
    req.normalize = true;
    (void)engine_->embed(std::move(req));
}

} // namespace ninfer::serve
