#ifndef __SD_CONDITIONING_LLM_CONDITIONER_H__
#define __SD_CONDITIONING_LLM_CONDITIONER_H__

#include <memory>
#include <vector>

#include "model.h"

struct Conditioner;
struct DeviceResidencyManager;
class Tokenizer;
class TokenizerConfig;

namespace sd {

    // MiniMax-H3's prompt has no chat template, so an empty one is no tokens, and the LLM cannot run on none.
    // ComfyUI's MiniMaxH3Tokenizer (comfy/text_encoders/minimax.py) encodes it as one attended pad token.
    void keep_one_token(const Tokenizer& tokenizer,
                        std::vector<int>& tokens,
                        std::vector<float>& weights,
                        std::vector<float>& mask);

    std::shared_ptr<Conditioner> make_llm_conditioner(ggml_backend_t backend,
                                                      const String2TensorStorage& weights,
                                                      SDVersion version,
                                                      bool enable_vision,
                                                      std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                      const TokenizerConfig& tokenizers);

    std::shared_ptr<Conditioner> make_fibo2_conditioner(ggml_backend_t backend,
                                                        const String2TensorStorage& weights,
                                                        std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                        const TokenizerConfig& tokenizers);

}  // namespace sd

#endif  // __SD_CONDITIONING_LLM_CONDITIONER_H__
