#include "models/muse_glimmer/frontend/processor_config.h"

#include "artifact/schema.h"

namespace ninfer::models::muse_glimmer {

ProcessorConfig parse_processor_config(std::string_view json) {
    const auto config = artifact::parse_json(json, "processor_config.json");
    const ProcessorConfig out;
    try {
        const auto& image = config.at("image_processor");
        const auto& video = config.at("video_processor");
        for (const auto* p : {&image, &video}) {
            if (p->at("patch_size") != out.native_patch_size ||
                p->at("merge_size") != out.merge_size ||
                p->at("temporal_patch_size") != out.temporal_patch_size ||
                p->at("image_mean") != out.mean || p->at("image_std") != out.std ||
                p->at("resample") != 1 || p->at("rescale_factor") != out.rescale_factor ||
                p->at("do_convert_rgb") != true || p->at("do_normalize") != true ||
                p->at("do_rescale") != true || p->at("do_resize") != true)
                throw artifact::ArtifactError("unsupported Muse Glimmer patch processor");
        }
        if (config.at("processor_class") != "MuseGlimmerProcessor" ||
            image.at("max_image_tokens") != out.max_image_tokens ||
            video.at("max_video_frame_tokens") != out.max_video_frame_tokens ||
            video.at("video_compression_ratio") != out.video_compression_ratio ||
            video.at("fps") != out.fps || video.at("num_frames") != out.num_frames)
            throw artifact::ArtifactError("unsupported Muse Glimmer image or video policy");
    } catch (const artifact::Json::exception& error) {
        throw artifact::ArtifactError(std::string("invalid Muse Glimmer processor: ") +
                                      error.what());
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer
