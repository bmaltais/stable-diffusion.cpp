#ifndef __SD_MODEL_TE_MING_IMAGE_TE_HPP__
#define __SD_MODEL_TE_MING_IMAGE_TE_HPP__

#include "llm.hpp"

namespace MingImageTE {
    struct MingImageTEConfig {
        LLM::LLMConfig backbone;
        LLM::LLMConfig connector;
        int64_t num_queries   = 256;
        int64_t caption_dim   = 2560;
        int64_t diffusion_dim = 3840;
        // The Qwen2.5-VL tower reference pictures go through; text-to-image files may leave it out.
        bool has_vision = false;
        LLM::LLMVisionConfig vision_tower;

        static MingImageTEConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            MingImageTEConfig config;
            for (const auto& entry : tensors) {
                if (starts_with(entry.first, prefix + ".llm.backbone.") &&
                    contains(entry.first, ".mlp.experts.") && entry.second.type == GGML_TYPE_I8) {
                    throw std::runtime_error("Ming-Image INT8/W4A8 text encoder experts are not supported; use the BF16 text encoder");
                }
            }
            bool vision           = false;
            config.backbone       = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".llm.backbone.", LLM::LLMArch::BAILING_MOE, vision);
            config.connector      = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".connector.", LLM::LLMArch::QWEN2, vision);
            const auto query      = tensors.find(prefix + ".connector.query_tokens_dict.16x16");
            const auto projection = tensors.find(prefix + ".connector.proj_out.weight");
            const auto direct     = tensors.find(prefix + ".connector.proj_directvlm.1.weight");
            if (query == tensors.end() || projection == tensors.end() || direct == tensors.end()) {
                throw std::runtime_error("Ming-Image requires the learned queries, connector and both condition projections");
            }
            config.num_queries   = query->second.ne[1];
            config.caption_dim   = projection->second.ne[1];
            config.diffusion_dim = direct->second.ne[1];
            if (config.num_queries != 256 || config.caption_dim != 2560 || config.diffusion_dim != 3840 ||
                config.backbone.num_layers != 20 || config.backbone.hidden_size != 2048 ||
                config.connector.num_layers != 28 || config.connector.hidden_size != 1536) {
                throw std::runtime_error("unsupported Ming-Image text encoder configuration");
            }
            config.has_vision                      = tensors.count(prefix + ".llm.vision.patch_embed.proj.weight") != 0 &&
                                                     tensors.count(prefix + ".llm.linear_proj.0.weight") != 0;
            config.vision_tower.intermediate_size  = 3456;
            config.vision_tower.out_hidden_size    = 8192;
            config.vision_tower.linear_patch_embed = true;
            LOG_VERBOSE("ming_image_te: queries = %" PRId64 ", caption_dim = %" PRId64 ", diffusion_dim = %" PRId64,
                        config.num_queries, config.caption_dim, config.diffusion_dim);
            return config;
        }
    };

    struct ConnectorModel : LLM::TextModel {
        explicit ConnectorModel(const LLM::LLMConfig& config)
            : LLM::TextModel(config, "ming_image.connector") {
            blocks.erase("embed_tokens");
        }
    };

    // A reference picture's embeddings, where they sit in the token sequence, and its merged grid.
    struct ImageBlock {
        int64_t start  = 0;
        int64_t grid_h = 0;
        int64_t grid_w = 0;
        sd::Tensor<float> embeds;
    };

    class MingImageTextModel : public GGMLBlock {
        MingImageTEConfig config;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensors = {}, const std::string prefix = "") override {
            params["connector.query_tokens_dict.16x16"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.backbone.hidden_size, config.num_queries);
        }

    public:
        explicit MingImageTextModel(const MingImageTEConfig& config)
            : config(config) {
            blocks["llm.backbone"]               = std::make_shared<LLM::TextModel>(config.backbone, "ming_image.backbone");
            blocks["connector"]                  = std::make_shared<ConnectorModel>(config.connector);
            blocks["connector.proj_in"]          = std::make_shared<Linear>(config.backbone.hidden_size, config.connector.hidden_size);
            blocks["connector.proj_out"]         = std::make_shared<Linear>(config.connector.hidden_size, config.caption_dim);
            blocks["connector.proj_directvlm.0"] = std::make_shared<RMSNorm>(config.backbone.hidden_size * 3, 1e-5f);
            blocks["connector.proj_directvlm.1"] = std::make_shared<Linear>(config.backbone.hidden_size * 3, config.diffusion_dim);
            if (config.has_vision) {
                blocks["llm.vision"]        = std::make_shared<LLM::VisionModel>(false, config.vision_tower);
                blocks["llm.linear_proj.0"] = std::make_shared<Linear>(config.vision_tower.out_hidden_size, config.backbone.hidden_size);
                blocks["llm.linear_proj.2"] = std::make_shared<Linear>(config.backbone.hidden_size, config.backbone.hidden_size);
            }
        }

        std::shared_ptr<LLM::VisionModel> vision_model() {
            return std::dynamic_pointer_cast<LLM::VisionModel>(blocks["llm.vision"]);
        }

        // Linear-GELU-Linear, then L2 normalized, as the vendor's extract_image_feature does.
        ggml_tensor* project_image(GGMLRunnerContext* ctx, ggml_tensor* features) {
            auto x = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.0"])->forward(ctx, features);
            x      = ggml_gelu_erf(ctx->ggml_ctx, x);
            x      = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.2"])->forward(ctx, x);
            return ggml_scale(ctx->ggml_ctx, ggml_rms_norm(ctx->ggml_ctx, x, 1e-24f), 1.f / std::sqrt(static_cast<float>(x->ne[0])));
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* ids, int64_t prompt_length, ggml_tensor* mask, ggml_tensor* image_mask, ggml_tensor* cos, ggml_tensor* sin, ggml_tensor* connector_positions, const std::vector<std::pair<int64_t, ggml_tensor*>>& image_embeds) {
            auto gctx      = ctx->ggml_ctx;
            auto backbone  = std::dynamic_pointer_cast<LLM::TextModel>(blocks["llm.backbone"]);
            auto connector = std::dynamic_pointer_cast<ConnectorModel>(blocks["connector"]);
            auto x         = backbone->embed(ctx, ids);
            for (const auto& [start, embeds] : image_embeds) {
                auto head = ggml_ext_slice(ctx, x, 1, 0, start);
                auto tail = ggml_ext_slice(ctx, x, 1, start + embeds->ne[1], x->ne[1]);
                x         = ggml_concat(gctx, ggml_concat(gctx, head, embeds, 1), tail, 1);
            }
            const int64_t query_start = prompt_length + 1;
            auto before               = ggml_ext_slice(ctx, x, 1, 0, query_start);
            auto after                = ggml_ext_slice(ctx, x, 1, query_start + config.num_queries, x->ne[1]);
            x                         = ggml_concat(gctx, ggml_concat(gctx, before, params["connector.query_tokens_dict.16x16"], 1), after, 1);
            // HF hidden_states[20] includes final RMSNorm; sd.cpp selects it as num_layers + 1.
            x            = backbone->forward_embeds(ctx, x, nullptr, mask, {5, 12, 21}, {}, nullptr, false, image_mask, cos, sin);
            auto direct  = ggml_ext_slice(ctx, x, 1, 0, prompt_length);
            direct       = std::dynamic_pointer_cast<RMSNorm>(blocks["connector.proj_directvlm.0"])->forward(ctx, direct);
            direct       = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_directvlm.1"])->forward(ctx, direct);
            auto queries = ggml_ext_slice(ctx, x, 0, config.backbone.hidden_size * 2, config.backbone.hidden_size * 3);
            queries      = ggml_ext_slice(ctx, queries, 1, query_start, query_start + config.num_queries);
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_in"])->forward(ctx, queries);
            queries      = connector->forward_embeds(ctx, queries, connector_positions, nullptr, {});
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_out"])->forward(ctx, queries);
            queries      = ggml_pad(gctx, queries, static_cast<int>(config.diffusion_dim - config.caption_dim), 0, 0, 0);
            return ggml_concat(gctx, queries, direct, 1);
        }
    };

    struct MingImageTextRunner : GGMLRunner {
        MingImageTEConfig config;
        MingImageTextModel model;
        std::vector<int> window_index_vec;
        std::vector<int> window_inverse_index_vec;
        std::vector<float> window_mask_vec;
        std::vector<float> vision_pe_vec;
        std::array<std::vector<int32_t>, 4> pos_embed_idx_data;
        std::array<std::vector<float>, 4> pos_embed_weight_data;

        MingImageTextRunner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager), config(MingImageTEConfig::detect_from_weights(tensors, prefix)), model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "ming_image_text"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
            model.get_param_tensors(tensors, prefix);
        }

        void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& ops) {
            model.get_param_tensor_ops(ops);
        }

        // pixels: a CLIP-normalized RGB picture, sides multiples of 28. Returns [hidden_size, tokens].
        sd::Tensor<float> encode_image(int n_threads, const sd::Tensor<float>& pixels) {
            auto graph = [&]() {
                auto gf       = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto image    = make_input(pixels);
                auto ctx      = get_context();
                auto features = LLM::LLMRunner::encode_image_common(this, &ctx, image, config.vision_tower, model.vision_model(),
                                                                    window_index_vec, window_inverse_index_vec, window_mask_vec,
                                                                    vision_pe_vec, pos_embed_idx_data, pos_embed_weight_data);
                ggml_build_forward_expand(gf, model.project_image(&ctx, features));
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(graph, n_threads, false));
        }

        sd::Tensor<float> compute(int n_threads, const std::vector<int>& tokens, const std::vector<ImageBlock>& images = {}) {
            const int64_t prompt_length = tokens.size();
            const int64_t query_start   = prompt_length + 1;
            const int64_t total         = prompt_length + config.num_queries + 2;
            std::vector<int32_t> ids(tokens.begin(), tokens.end());
            ids.push_back(157158);
            ids.insert(ids.end(), config.num_queries, 157157);
            ids.push_back(157159);
            auto input = sd::Tensor<int32_t>({total}, std::move(ids));
            sd::Tensor<float> attention_mask({total, total});
            sd::Tensor<float> image_mask({1, total});
            sd::Tensor<float> cos({32, 1, total}), sin({32, 1, total});
            std::vector<int32_t> positions(config.num_queries);
            std::iota(positions.begin(), positions.end(), 0);
            auto connector_positions = sd::Tensor<int32_t>({config.num_queries}, std::move(positions));
            for (int64_t token = 0; token < total; ++token) {
                for (int64_t key = 0; key < total; ++key) {
                    attention_mask[key + token * total] = key > token ? -INFINITY : 0.f;
                }
            }
            // An image block takes one text position, its tokens form an (h, w) grid centered there, and
            // the tokens after it follow from the next position. The 16x16 query bank is a 1x256 block.
            std::vector<std::array<int64_t, 3>> blocks;
            for (const auto& image : images) {
                blocks.push_back({image.start, image.grid_h, image.grid_w});
            }
            blocks.push_back({query_start, 1, config.num_queries});
            int64_t position = 0;
            size_t block     = 0;
            for (int64_t token = 0; token < total; ++position) {
                const bool in_block  = block < blocks.size() && token == blocks[block][0];
                const int64_t grid_h = in_block ? blocks[block][1] : 1;
                const int64_t grid_w = in_block ? blocks[block][2] : 1;
                for (int64_t i = 0; i < grid_h * grid_w; ++i, ++token) {
                    const int64_t height = position + i / grid_w - (grid_h - 1) / 2;
                    const int64_t width  = position + i % grid_w - (grid_w - 1) / 2;
                    image_mask[token]    = in_block ? 1.f : 0.f;
                    for (int j = 0; j < 32; ++j) {
                        const int64_t axis    = j < 24 ? (j % 2 ? width : height) : position;
                        const float frequency = 1.f / std::pow(600000.f, static_cast<float>(2 * j) / 64.f);
                        const float angle     = static_cast<float>(axis) * frequency;
                        cos[token * 32 + j]   = std::cos(angle);
                        sin[token * 32 + j]   = std::sin(angle);
                    }
                }
                block += in_block ? 1 : 0;
            }
            auto graph = [&]() {
                auto gf  = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto ctx = get_context();
                std::vector<std::pair<int64_t, ggml_tensor*>> image_embeds;
                for (const auto& image : images) {
                    image_embeds.emplace_back(image.start, make_input(image.embeds));
                }
                auto out = model.forward(&ctx, make_input(input), prompt_length, make_input(attention_mask),
                                         make_input(image_mask), make_input(cos), make_input(sin), make_input(connector_positions),
                                         image_embeds);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(graph, n_threads));
        }
    };
}

#endif  // __SD_MODEL_TE_MING_IMAGE_TE_HPP__
