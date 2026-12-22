#include "capi_internal.h"

#include <cuda_runtime.h>

namespace ninfer::capi {
namespace {

uint32_t map_request_error_kind(ninfer::RequestErrorKind kind) noexcept {
    switch (kind) {
    case ninfer::RequestErrorKind::ConflictingPromptOptions:
        return NINFER_REQ_ERR_CONFLICTING_PROMPT_OPTIONS;
    case ninfer::RequestErrorKind::UnsupportedPromptContinuation:
        return NINFER_REQ_ERR_UNSUPPORTED_PROMPT_CONTINUATION;
    case ninfer::RequestErrorKind::UnsupportedOutputCombination:
        return NINFER_REQ_ERR_UNSUPPORTED_OUTPUT_COMBINATION;
    case ninfer::RequestErrorKind::InvalidToolConstraint:
        return NINFER_REQ_ERR_INVALID_TOOL_CONSTRAINT;
    case ninfer::RequestErrorKind::InvalidToolOutput:
        return NINFER_REQ_ERR_INVALID_TOOL_OUTPUT;
    case ninfer::RequestErrorKind::InvalidGrammar:
        return NINFER_REQ_ERR_INVALID_GRAMMAR;
    case ninfer::RequestErrorKind::InvalidChoice:
        return NINFER_REQ_ERR_INVALID_CHOICE;
    case ninfer::RequestErrorKind::InvalidRegex:
        return NINFER_REQ_ERR_INVALID_REGEX;
    case ninfer::RequestErrorKind::InvalidJsonSchema:
        return NINFER_REQ_ERR_INVALID_JSON_SCHEMA;
    case ninfer::RequestErrorKind::UnsupportedJsonSchema:
        return NINFER_REQ_ERR_UNSUPPORTED_JSON_SCHEMA;
    case ninfer::RequestErrorKind::UnsatisfiableJsonSchema:
        return NINFER_REQ_ERR_UNSATISFIABLE_JSON_SCHEMA;
    case ninfer::RequestErrorKind::ConstraintDeadEnd:
        return NINFER_REQ_ERR_CONSTRAINT_DEAD_END;
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        return NINFER_REQ_ERR_CONTEXT_LENGTH_EXCEEDED;
    case ninfer::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        return NINFER_REQ_ERR_THINKING_BUDGET_CAPACITY_INSUFF;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        return NINFER_REQ_ERR_MEDIA_BUDGET_EXCEEDED;
    case ninfer::RequestErrorKind::InvalidMedia:
        return NINFER_REQ_ERR_INVALID_MEDIA;
    case ninfer::RequestErrorKind::Overloaded:
        return NINFER_REQ_ERR_OVERLOADED;
    case ninfer::RequestErrorKind::QueueTimeout:
        return NINFER_REQ_ERR_QUEUE_TIMEOUT;
    case ninfer::RequestErrorKind::Cancelled:
        return NINFER_REQ_ERR_CANCELLED;
    case ninfer::RequestErrorKind::Unavailable:
        return NINFER_REQ_ERR_UNAVAILABLE;
    }
    return NINFER_REQ_ERR_NONE;
}

uint32_t http_status_for_request_error(ninfer::RequestErrorKind kind) noexcept {
    switch (kind) {
    case ninfer::RequestErrorKind::Overloaded:
        return 429;
    case ninfer::RequestErrorKind::QueueTimeout:
        return 504;
    case ninfer::RequestErrorKind::Unavailable:
        return 503;
    case ninfer::RequestErrorKind::Cancelled:
        return 499;
    case ninfer::RequestErrorKind::InvalidToolOutput:
    case ninfer::RequestErrorKind::ConstraintDeadEnd:
        return 500;
    default:
        return 400;
    }
}

} // namespace

void set_error(NinferError* err, NinferStatus status, std::string_view message,
               uint32_t http_status, uint32_t req_kind, uint32_t source,
               std::string_view pointer) noexcept {
    if (!err) { return; }
    ninfer_error_clear(err);
    err->status       = static_cast<int32_t>(status);
    err->request_kind = req_kind;
    err->source       = source;
    err->http_status  = http_status;
    try {
        if (!message.empty()) { err->message = dup_cstr(message); }
        if (!pointer.empty()) { err->pointer = dup_cstr(pointer); }
    } catch (...) {
        // Allocation failure while reporting an error; preserve numeric status.
    }
}

int32_t translate_current_exception(NinferError* err) noexcept {
    try {
        throw;
    } catch (const ninfer::RequestError& e) {
        const uint32_t kind = map_request_error_kind(e.kind());
        const uint32_t src  = e.source() == ninfer::RequestErrorSource::Tools
                                  ? NINFER_ERR_SRC_TOOLS
                                  : NINFER_ERR_SRC_OUTPUT_CONSTRAINT;
        const NinferStatus st =
            e.kind() == ninfer::RequestErrorKind::Cancelled
                ? NINFER_ERR_CANCELLED
                : (e.kind() == ninfer::RequestErrorKind::Unavailable ? NINFER_ERR_UNAVAILABLE
                                                                     : NINFER_ERR_REQUEST);
        set_error(err, st, e.what(), http_status_for_request_error(e.kind()), kind, src,
                  e.pointer());
        return static_cast<int32_t>(st);
    } catch (const ninfer::DeviceReserveBreach& e) {
        set_error(err, NINFER_ERR_DESKTOP_RESERVE, e.what(), 503);
        return NINFER_ERR_DESKTOP_RESERVE;
    } catch (const std::bad_alloc&) {
        set_error(err, NINFER_ERR_OUT_OF_MEMORY, "host memory allocation failed", 503);
        return NINFER_ERR_OUT_OF_MEMORY;
    } catch (const std::invalid_argument& e) {
        set_error(err, NINFER_ERR_INVALID_ARGUMENT, e.what(), 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_error(err, NINFER_ERR_INTERNAL, e.what(), 500);
        return NINFER_ERR_INTERNAL;
    } catch (...) {
        set_error(err, NINFER_ERR_INTERNAL, "unknown C++ exception", 500);
        return NINFER_ERR_INTERNAL;
    }
}

} // namespace ninfer::capi

extern "C" {

NINFER_API uint32_t NINFER_CALL ninfer_capi_abi_version(void) { return NINFER_CAPI_ABI_VERSION; }

NINFER_API void NINFER_CALL ninfer_error_clear(NinferError* err) {
    if (!err) { return; }
    delete[] err->message;
    delete[] err->pointer;
    err->status       = NINFER_OK;
    err->request_kind = NINFER_REQ_ERR_NONE;
    err->source       = NINFER_ERR_SRC_OUTPUT_CONSTRAINT;
    err->http_status  = 0;
    err->message      = nullptr;
    err->pointer      = nullptr;
}

NINFER_API void NINFER_CALL ninfer_buffer_free(NinferOwnedBuffer* buf) {
    if (!buf) { return; }
    delete[] buf->ptr;
    buf->ptr = nullptr;
    buf->len = 0;
}

NINFER_API int32_t NINFER_CALL ninfer_pinned_alloc(size_t bytes, void** out_ptr, NinferError* err) {
    if (!out_ptr || bytes == 0) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "out_ptr must be non-null and bytes > 0", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_ptr = nullptr;
    void* ptr = nullptr;
    const cudaError_t rc = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    if (rc != cudaSuccess) {
        ninfer::capi::set_error(err, NINFER_ERR_CUDA, cudaGetErrorString(rc), 503);
        return NINFER_ERR_CUDA;
    }
    *out_ptr = ptr;
    return NINFER_OK;
}

NINFER_API void NINFER_CALL ninfer_pinned_free(void* ptr) {
    if (ptr) { (void)cudaFreeHost(ptr); }
}

NINFER_API NinferCancelToken* NINFER_CALL ninfer_cancel_token_create(void) {
    return new (std::nothrow) NinferCancelToken();
}

NINFER_API void NINFER_CALL ninfer_cancel_token_cancel(NinferCancelToken* tok) {
    if (tok) { tok->cancelled.store(1u, std::memory_order_release); }
}

NINFER_API uint8_t NINFER_CALL ninfer_cancel_token_is_cancelled(const NinferCancelToken* tok) {
    if (!tok) { return 0u; }
    return tok->cancelled.load(std::memory_order_acquire) != 0 ? 1u : 0u;
}

NINFER_API void NINFER_CALL ninfer_cancel_token_destroy(NinferCancelToken* tok) { delete tok; }

} // extern "C"
