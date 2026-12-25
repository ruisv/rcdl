// SPDX-License-Identifier: Apache-2.0
//
// Conversations in, prompt text out: the C++ counterpart of Python's
// rcdl.llm._chatfmt.ChatFormat. The model directory's model.json names the
// dialect (`tokenizer.chat_dialect`: qwen3.5, qwen3, lfm3, paddleocr_vl, ...);
// the templates decide where each turn's markers, system prompt, tools and
// thinking blocks go.
//
//   auto tok = rcdl::llm::Tokenizer::load_model(dir);
//   auto fmt = rcdl::llm::ChatFormat::load_model(dir);
//   auto ids = tok.encode(fmt.render({{"user", "Hello"}}, /*enable_thinking=*/false));
//
// render() returns the history and the generation prompt (Python's render +
// opener). Tools are OpenAI-style function objects as JSON text; a message's
// tool calls carry their arguments as a JSON object. The reply parser
// (Python's ChatFormat.parse_reply) is not here: rcdl-cli prints the model's
// raw reply text.
#pragma once

#include <string>
#include <vector>

namespace rcdl::llm {

struct ChatMessage {
  std::string role;     // system, developer, user, assistant or tool
  std::string content;  // text (an assistant turn may hold a <think> block inline)
  bool has_reasoning_content = false;
  std::string reasoning_content;
  struct ToolCall {
    std::string name;
    std::string arguments = "{}";  // a JSON object
  };
  std::vector<ToolCall> tool_calls;
};

class ChatFormat {
 public:
  /// Plain ChatML (no dialect).
  ChatFormat();
  /// A dialect: "", "qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5", "lfm3", "paddleocr_vl".
  explicit ChatFormat(const std::string& dialect);
  /// The dialect a converted model directory declares (model.json's
  /// tokenizer.chat_dialect; "" when none).
  static ChatFormat load_model(const std::string& model_dir);

  const std::string& dialect() const { return dialect_; }
  /// Whether replies may carry a <think> block.
  bool thinks() const;
  /// The generation prompt: the assistant marker plus the template's think tail.
  std::string opener(bool enable_thinking = false) const;

  /// The conversation history (everything before the generation prompt).
  /// Throws std::runtime_error on a conversation the format cannot render.
  std::string render_history(const std::vector<ChatMessage>& messages, bool enable_thinking = false,
                             const std::vector<std::string>& tools_json = {}) const;
  /// render_history() + opener().
  std::string render(const std::vector<ChatMessage>& messages, bool enable_thinking = false,
                     const std::vector<std::string>& tools_json = {}) const;

 private:
  std::string dialect_;
  std::string system_;
  std::string think_on_;
  std::string think_off_;
};

}  // namespace rcdl::llm
