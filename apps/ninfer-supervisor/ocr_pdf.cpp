#include "ocr_pdf.hpp"

#ifdef _WIN32
#include <windows.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Data.Pdf.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Storage.Streams.h>
#include <winrt/Windows.UI.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::supervisor {
#ifdef _WIN32
namespace {

using namespace winrt::Windows::Storage::Streams;
using namespace winrt::Windows::Data::Pdf;

// HTTP workers have no UI dispatcher. Balance COM initialization on the calling
// worker even when Windows rejects the file or a render fails.
struct WorkerApartment {
    WorkerApartment() { winrt::init_apartment(winrt::apartment_type::multi_threaded); }
    ~WorkerApartment() { winrt::uninit_apartment(); }
};

template <typename Operation>
auto complete(const Operation& op) {
    if (op.wait_for(std::chrono::seconds(30)) == winrt::Windows::Foundation::AsyncStatus::Started) {
        op.Cancel();
        throw std::invalid_argument("PDF processing timed out. Try a smaller document.");
    }
    return op.GetResults();
}

constexpr char kPasswordError[] = "Unlock the password-protected PDF before opening it.";

} // namespace
#endif // _WIN32

OcrPdfPage render_ocr_pdf_page(std::string_view pdf, int page, int max_edge) {
    if (pdf.empty() || pdf.size() > kOcrPdfMaxBytes) {
        throw std::invalid_argument("Choose a nonempty PDF up to 32 MiB.");
    }
    if (page < 1) { throw std::invalid_argument("PDF page numbers start at 1."); }
    if (max_edge != 1540 && max_edge != 2200) {
        throw std::invalid_argument("Choose a PDF page size of 1540 or 2200 pixels.");
    }

#ifdef _WIN32
    try {
        WorkerApartment apartment;
        InMemoryRandomAccessStream input;
        {
            DataWriter writer(input.GetOutputStreamAt(0));
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(pdf.data());
            writer.WriteBytes({bytes, bytes + pdf.size()});
            if (complete(writer.StoreAsync()) != pdf.size()) {
                throw std::invalid_argument("Could not load the complete PDF.");
            }
        }
        const auto doc = complete(PdfDocument::LoadFromStreamAsync(input));
        if (doc.IsPasswordProtected()) { throw std::invalid_argument(kPasswordError); }
        const auto count = doc.PageCount();
        if (count > std::numeric_limits<int>::max() || static_cast<std::uint32_t>(page) > count) {
            throw std::invalid_argument("The selected page is outside this PDF.");
        }
        const auto selected = doc.GetPage(static_cast<std::uint32_t>(page - 1));
        const auto size = selected.Size();
        if (!std::isfinite(size.Width) || !std::isfinite(size.Height) ||
            size.Width <= 0 || size.Height <= 0) {
            throw std::invalid_argument("This PDF page has invalid dimensions.");
        }
        const double scale = static_cast<double>(max_edge) / std::max(size.Width, size.Height);
        const auto pixels = [scale](float dip) {
            return static_cast<std::uint32_t>(std::max(1L, std::lround(dip * scale)));
        };
        PdfPageRenderOptions options;
        options.DestinationWidth(pixels(size.Width));
        options.DestinationHeight(pixels(size.Height));
        options.BackgroundColor({255, 255, 255, 255});
        options.IsIgnoringHighContrast(true);
        options.BitmapEncoderId(winrt::Windows::Graphics::Imaging::BitmapEncoder::PngEncoderId());
        InMemoryRandomAccessStream output;
        complete(selected.RenderToStreamAsync(output, options));
        selected.Close();

        const auto length = output.Size();
        if (length == 0 || length > 24u * 1024u * 1024u) {
            throw std::invalid_argument("Could not render a usable image of this PDF page.");
        }
        DataReader reader(output.GetInputStreamAt(0));
        if (complete(reader.LoadAsync(static_cast<std::uint32_t>(length))) != length) {
            throw std::invalid_argument("Could not read the complete PDF page image.");
        }
        std::string png(static_cast<std::size_t>(length), '\0');
        auto* bytes = reinterpret_cast<std::uint8_t*>(png.data());
        reader.ReadBytes({bytes, bytes + png.size()});
        return {std::move(png), static_cast<int>(count)};
    } catch (const winrt::hresult_error& e) {
        if (e.code() == HRESULT_FROM_WIN32(ERROR_WRONG_PASSWORD)) {
            throw std::invalid_argument(kPasswordError);
        }
        throw std::invalid_argument("Windows could not open or render this PDF. Try an unlocked, valid PDF.");
    }
#else
    throw OcrPdfUnsupportedError(
        "PDF rendering is not supported on headless Linux; upload a PNG or JPEG image instead.");
#endif
}

} // namespace ninfer::supervisor
