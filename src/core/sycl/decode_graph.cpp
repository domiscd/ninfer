#include "core/decode_graph.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

[[noreturn]] void throw_graphs_unsupported(const char* operation) {
    throw std::logic_error(std::string(operation) +
                           ": SYCL decode graphs are not yet enabled on arc_b70 (Phase 4); "
                           "run in eager mode");
}

} // namespace

void DecodeGraphSection::begin(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphSection::begin");
}

void DecodeGraphSection::end(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphSection::end");
}

void DecodeGraphSection::capture(GpuStreamHandle, const std::function<void()>&) {
    throw_graphs_unsupported("DecodeGraphSection::capture");
}

void DecodeGraphSection::set_enabled(const DecodeGraphExecutable&, bool) {
    throw_graphs_unsupported("DecodeGraphSection::set_enabled");
}

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)) {}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
    }
    return *this;
}

void DecodeGraphDefinition::capture(GpuStreamHandle, const std::function<void()>&) {
    throw_graphs_unsupported("DecodeGraphDefinition::capture");
}

DecodeGraphChild DecodeGraphDefinition::append_to(GpuStreamHandle) const {
    throw_graphs_unsupported("DecodeGraphDefinition::append_to");
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept { graph_ = nullptr; }

void DecodeGraphAccessPolicyGroup::capture(GpuStreamHandle, const std::function<void()>&) {
    throw_graphs_unsupported("DecodeGraphAccessPolicyGroup::capture");
}

bool DecodeGraphAccessPolicyGroup::apply(const DecodeGraphDefinition&, DecodeGraphExecutable&,
                                         const AccessPolicyWindow&) {
    return false;
}

GraphConditionalHandle create_graph_conditional_handle(GpuStreamHandle, unsigned int) {
    throw_graphs_unsupported("create_graph_conditional_handle");
}

void append_graph_conditional_if(GpuStreamHandle, GraphConditionalHandle, std::function<void()>) {
    throw_graphs_unsupported("append_graph_conditional_if");
}

void DecodeGraphKernelPatch::capture(GpuStreamHandle, const std::function<void()>&) {
    throw_graphs_unsupported("DecodeGraphKernelPatch::capture");
}

void DecodeGraphKernelPatch::reset() noexcept {
    params_.clear();
    definition_.reset();
}

void DecodeGraphKernelSlice::begin(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphKernelSlice::begin");
}

void DecodeGraphKernelSlice::end(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphKernelSlice::end");
}

void DecodeGraphKernelSlice::capture(GpuStreamHandle, const std::function<void()>&) {
    throw_graphs_unsupported("DecodeGraphKernelSlice::capture");
}

DecodeGraphCapture::DecodeGraphCapture(GpuStreamHandle stream) : stream_(stream) {
    throw_graphs_unsupported("DecodeGraphCapture::DecodeGraphCapture");
}

DecodeGraphCapture::~DecodeGraphCapture() = default;

DecodeGraphDefinition DecodeGraphCapture::finish() {
    throw_graphs_unsupported("DecodeGraphCapture::finish");
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(std::exchange(other.exec_, nullptr)) {}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this != &other) {
        reset();
        exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition&) {
    throw_graphs_unsupported("DecodeGraphExecutable::instantiate");
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition&) {
    throw_graphs_unsupported("DecodeGraphExecutable::update");
}

bool DecodeGraphExecutable::try_update(const DecodeGraphDefinition&) {
    throw_graphs_unsupported("DecodeGraphExecutable::try_update");
}

void DecodeGraphExecutable::update_child(DecodeGraphChild, const DecodeGraphDefinition&) {
    throw_graphs_unsupported("DecodeGraphExecutable::update_child");
}

void DecodeGraphExecutable::update_slice(const DecodeGraphKernelSlice&,
                                         const DecodeGraphKernelPatch&) {
    throw_graphs_unsupported("DecodeGraphExecutable::update_slice");
}

void DecodeGraphExecutable::upload(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphExecutable::upload");
}

void DecodeGraphExecutable::launch(GpuStreamHandle) {
    throw_graphs_unsupported("DecodeGraphExecutable::launch");
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { exec_ = nullptr; }

} // namespace ninfer
