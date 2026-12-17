// MiniMax-H3 video in stages, with no model weights and no GPU: the refusals that run before any
// weight is read. A start latent made from a clip cannot take H3's place (its latent packs the sound
// in with the picture), and a latent without its `audio_scale` cannot be decoded (the sound is
// unpacked with the shift the sample packed it with, so a decode must never guess it).

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "api/fugue_stages.h"
#include "api/generation.h"
#include "stable-diffusion.h"

namespace {
    int failures = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    }

    // One F32 [1] tensor per name.
    void write_safetensors(const std::filesystem::path& path, const std::vector<std::string>& names) {
        std::string header = "{";
        for (size_t i = 0; i < names.size(); ++i) {
            header += (i ? "," : "") + std::string("\"") + names[i] + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" +
                      std::to_string(i * 4) + "," + std::to_string(i * 4 + 4) + "]}";
        }
        header += "}";
        std::ofstream out(path, std::ios::binary);
        const uint64_t size = header.size();
        for (int i = 0; i < 8; ++i)
            out.put(static_cast<char>((size >> (8 * i)) & 0xff));
        out << header << std::string(names.size() * 4, '\0');
    }

    struct Files {
        std::filesystem::path dir, dit, vae, llm;
    };

    // The error a staged request ends in, or "" when it did not fail.
    std::string run(const Files& files, const char* option, const std::string& value) {
        std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)> context(sd_ctx_opt_create(), sd_opt_free);
        sd_opt_set_string(context.get(), "model_path", files.dit.string().c_str());
        sd_opt_set_string(context.get(), "vae_path", files.vae.string().c_str());
        sd_opt_set_string(context.get(), "llm_path", files.llm.string().c_str());
        std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)> video(sd_vid_gen_opt_create(), sd_opt_free);
        sd_opt_set_string(video.get(), "prompt", "a red panda");
        sd_opt_set_int(video.get(), "width", 256);
        sd_opt_set_int(video.get(), "height", 256);
        sd_opt_set_int(video.get(), "frames", 22);
        sd_opt_set_string(video.get(), option, value.c_str());
        sd::api::GenerationContext generation(context.get(), sd::api::Context);
        sd_result_t* result = nullptr;
        try {
            sd::api::generate_video(generation, video.get(), &result);
        } catch (const std::exception& error) {
            return error.what();
        }
        return "";
    }

    bool mentions(const std::string& text, const std::string& part) {
        return text.find(part) != std::string::npos;
    }

    void write_latent(const std::string& path, bool with_scale) {
        fugue_stages::File file;
        file.meta["kind"]    = "fugue/latent";
        file.meta["version"] = "MiniMax-H3";
        file.meta["width"]   = "256";
        file.meta["height"]  = "256";
        if (with_scale)
            file.meta["audio_scale"] = "4.0";
        fugue_stages::put_list(file, "latent", {sd::Tensor<float>({1}, std::vector<float>{0.f})});
        fugue_stages::write_file(path, file);
    }
}

int main() {
    Files files;
    files.dir = std::filesystem::temp_directory_path() / ("sd-h3-stage-test-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(files.dir);
    files.dit = files.dir / "dit.safetensors";
    files.vae = files.dir / "vae.safetensors";
    files.llm = files.dir / "llm.safetensors";
    write_safetensors(files.dit, {"model.diffusion_model.video_patch_proj.weight", "model.diffusion_model.condition_proj.weight", "model.diffusion_model.audio_patch_proj.weight"});
    write_safetensors(files.vae, {"first_stage_model.decoder.conv_in.weight"});
    write_safetensors(files.llm, {"text_encoders.llm.model.embed_tokens.weight"});

    const auto clip = (files.dir / "clip.y4m").string();
    std::ofstream(clip) << "YUV4MPEG2 W256 H256 F24:1 Ip C420\n";
    const auto start = run(files, "fugue.init_video", clip);
    expect(mentions(start, "MiniMax-H3 does not redraw a start latent"), "H3 refuses init_video: " + start);
    const auto latent_in = run(files, "fugue.init_latent_in", (files.dir / "start.latent").string());
    expect(mentions(latent_in, "MiniMax-H3 does not redraw a start latent"), "H3 refuses init_latent_in: " + latent_in);

    const auto plain = (files.dir / "plain.latent").string();
    write_latent(plain, false);
    const auto missing = run(files, "fugue.latent_in", plain);
    expect(mentions(missing, "has no audio_scale"), "H3 decode refuses a latent without audio_scale: " + missing);

    std::filesystem::remove_all(files.dir);
    return failures ? 1 : 0;
}
