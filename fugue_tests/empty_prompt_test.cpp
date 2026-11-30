// An empty MiniMax-H3-Image prompt, with no model weights and no GPU.
//
// The generation program: an empty negative prompt is the positive's conditioning zeroed (ComfyUI's
// ConditioningZeroOut, which its MiniMax-H3-Image templates feed as the negative), so the text encoder never
// sees it, and the program passes the DGL checker. The model files are safetensors headers naming the tensors
// that identify the family. The tokens: MiniMax-H3 has no chat template, so an empty prompt is no tokens for the
// Qwen tokenizer; the conditioner then encodes one pad token, as ComfyUI's MiniMaxH3Tokenizer does.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "api/generation.h"
#include "conditioning/conditioner.hpp"
#include "stable-diffusion.h"
#include "tokenizers/qwen2_tokenizer.h"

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

    size_t count(const std::string& text, const std::string& part) {
        size_t found = 0;
        for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
            ++found;
        return found;
    }

    struct Files {
        std::filesystem::path dir, dit, vae, llm;
    };

    std::string program(const Files& files, const char* negative, double cfg) {
        std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)> context(sd_ctx_opt_create(), sd_opt_free);
        sd_opt_set_string(context.get(), "model_path", files.dit.string().c_str());
        sd_opt_set_string(context.get(), "vae_path", files.vae.string().c_str());
        sd_opt_set_string(context.get(), "llm_path", files.llm.string().c_str());
        std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)> image(sd_img_gen_opt_create(), sd_opt_free);
        sd_opt_set_string(image.get(), "prompt", "a red panda");
        sd_opt_set_string(image.get(), "negative_prompt", negative);
        sd_opt_set_float(image.get(), "sample.guidance.txt_cfg", cfg);
        sd_opt_set_int(image.get(), "width", 512);
        sd_opt_set_int(image.get(), "height", 512);
        sd::api::GenerationContext generation(context.get(), sd::api::Context);
        sd::OptConfig config;
        if (sd::api::resolve(image.get(), sd::api::Image, config) != SD_STATUS_OK)
            return "";
        return sd::api::image_program(generation, config.image, image.get(), 42).source;
    }

    void check_programs(const Files& files) {
        std::string empty;
        try {
            empty = program(files, "", 4.0);
        } catch (const std::exception& error) {
            std::printf("     %s\n", error.what());
        }
        expect(!empty.empty(), "MiniMax-H3-Image renders a program from the files' headers");
        expect(count(empty, "negative_text = zero_out(positive_text, fields = [\"crossattn\"])") == 1,
               "an empty negative at CFG 4 is the positive zeroed (crossattn; the token types are the positive's)");
        expect(count(empty, "encode_prompt(") == 1, "an empty negative is not encoded: one encode_prompt, the positive's");
        const sd_status_t checked = sd_dgl_check(empty.c_str(), true);
        expect(checked == SD_STATUS_OK, "the empty-negative program passes sd_dgl_check");
        if (checked != SD_STATUS_OK)
            std::printf("     %s\n", sd_dgl_error());

        const auto written = program(files, "blurry", 4.0);
        expect(count(written, "negative_text = encode_prompt(text, negative_prompt") == 1 && count(written, "zero_out(") == 0,
               "a written negative is still encoded");
        const auto guidance_one = program(files, "", 1.0);
        expect(count(guidance_one, "negative_text = positive_text") == 1 && count(guidance_one, "zero_out(") == 0,
               "at CFG 1 the negative is unused and nothing changes");
    }

    void check_tokens() {
        Qwen2Tokenizer tokenizer;
        std::vector<int> tokens;
        tokenizer.encode("", tokens);
        std::vector<float> weights(tokens.size(), 1.f), mask;
        tokenizer.pad_tokens(tokens, &weights, &mask);
        expect(tokens.empty(), "the Qwen tokenizer makes no tokens of an empty prompt (the bug's cause)");
        LLMEmbedder::keep_one_token(tokenizer, tokens, weights, mask);
        expect(tokens == std::vector<int>{151643} && weights == std::vector<float>{1.f} && mask == std::vector<float>{1.f},
               "an empty MiniMax-H3 prompt is one attended pad token (151643), as ComfyUI's");

        std::vector<int> words;
        tokenizer.encode("a red panda", words);
        std::vector<float> word_weights(words.size(), 1.f), word_mask(words.size(), 1.f);
        const auto before = words;
        LLMEmbedder::keep_one_token(tokenizer, words, word_weights, word_mask);
        expect(!before.empty() && words == before, "a prompt with tokens is left alone");
    }
}

int main() {
    Files files;
    files.dir = std::filesystem::temp_directory_path() / ("sd-empty-prompt-test-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(files.dir);
    files.dit = files.dir / "dit.safetensors";
    files.vae = files.dir / "vae.safetensors";
    files.llm = files.dir / "llm.safetensors";
    write_safetensors(files.dit, {"model.diffusion_model.video_patch_proj.weight", "model.diffusion_model.condition_proj.weight"});
    write_safetensors(files.vae, {"first_stage_model.decoder.conv_in.weight"});
    write_safetensors(files.llm, {"text_encoders.llm.model.embed_tokens.weight"});

    check_programs(files);
    check_tokens();

    std::filesystem::remove_all(files.dir);
    return failures ? 1 : 0;
}
