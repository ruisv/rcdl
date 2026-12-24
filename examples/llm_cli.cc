// SPDX-License-Identifier: Apache-2.0
//
// rcdl-cli — run a converted language model from the command line, in C++
// only (no Python): tokenizer, chat template, NPU inference, streaming text
// out. The user-facing counterpart of llm_run (which works on token ids):
//
//   rcdl-cli -m qwen3.5-0.8b-w8 -p "用两句话介绍一下长江。"
//   rcdl-cli -m qwen3.5-0.8b-w8 -i                  # chat, one line a turn
//   rcdl-cli -m qwen3.5-0.8b-w8 -p "..." -n 128 --temp 0.7 --top-p 0.9
//   rcdl-cli -m qwen3.5-0.8b-w8 --raw -p "The capital of France is"
//
// Chat mode renders the conversation with the model's own dialect (model.json
// tokenizer.chat_dialect: qwen3.5, qwen3, lfm3, paddleocr_vl, ...). --raw
// feeds the prompt text as written (completion mode). Streaming is on; the
// reply goes to stdout, diagnostics and timings to stderr.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

#include "rcdl/llm/chat_format.h"
#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/llm/tokenizer.h"

using rcdl::llm::ChatFormat;
using rcdl::llm::ChatMessage;
using rcdl::llm::LoadOptions;
using rcdl::llm::Model;
using rcdl::llm::Sampler;
using rcdl::llm::SamplingParams;
using rcdl::llm::Tokenizer;

namespace {

struct Options {
  std::string model, prompt, system, front;
  bool has_prompt = false, interactive = false, raw = false;
  bool think = false, no_spec = false, no_overlap = false, cpu_attention = false;
  bool no_stats = false, verbose = false, tokenize = false, show_prompt = false;
  int max_new = 256, ctx = 8192, threads = 4, chunk = 64, core = -1;
  int top_k = 0, repeat_last_n = -1;
  float temp = 0.0f, top_p = 1.0f, min_p = 0.0f, typ_p = 1.0f;
  float repeat_penalty = 1.0f, presence_penalty = 0.0f, frequency_penalty = 0.0f;
  uint64_t seed = rcdl::llm::kSeedRandom;
  bool has_seed = false;
};

[[noreturn]] void usage_error(const std::string& msg) {
  std::fprintf(stderr, "rcdl-cli: %s (try --help)\n", msg.c_str());
  std::exit(2);
}

long parse_long(const std::string& s, const std::string& opt) {
  char* end = nullptr;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (s.empty() || *end != '\0') usage_error(opt + ": not an integer: " + s);
  return v;
}

double parse_double(const std::string& s, const std::string& opt) {
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || *end != '\0' || std::isnan(v)) usage_error(opt + ": not a number: " + s);
  return v;
}

void print_help() {
  std::printf(
      "usage: rcdl-cli -m MODEL_DIR [options]\n"
      "\n"
      "Runs a converted RCDL language model (a directory made by\n"
      "`python -m rcdl.llm.convert`) on the board, C++ only.\n"
      "\n"
      "Prompt and mode:\n"
      "  -m, --model DIR        converted model directory (required)\n"
      "  -p, --prompt TEXT      the prompt; one turn and exit\n"
      "  -i, --interactive      chat on stdin, one message per line\n"
      "                         (/exit to quit, /reset to clear the conversation)\n"
      "  -s, --system TEXT      system prompt (chat mode)\n"
      "  --raw                  completion mode: the prompt as written, no chat template\n"
      "  --think                let a thinking model think (default: off, like rcdl.llm)\n"
      "  --no-think             thinking off (the default)\n"
      "  --show-prompt          print the rendered prompt (stdout) and exit; no model load\n"
      "  --tokenize             print the prompt's token ids and exit; no model load\n"
      "\n"
      "Generation:\n"
      "  -n, --predict N        tokens to generate (default 256; -1: until EOS / context full)\n"
      "  --temp, --temperature X   sampling temperature (default 0: greedy)\n"
      "  --top-k N              top-k sampling (default 0: off)\n"
      "  --top-p X              nucleus sampling (default 1.0: off)\n"
      "  --min-p X              min-p sampling (default 0.0: off)\n"
      "  --typical-p X          locally typical sampling (default 1.0: off)\n"
      "  --repeat-penalty X     repetition penalty (default 1.0: off)\n"
      "  --repeat-last-n N      tokens the penalties look back over (default -1: all generated)\n"
      "  --presence-penalty X   presence penalty (default 0)\n"
      "  --frequency-penalty X  frequency penalty (default 0)\n"
      "  --seed N               sampling seed (default: a fresh random one)\n"
      "  --no-spec              disable speculative decoding (the model's MTP layer)\n"
      "\n"
      "Model / runtime:\n"
      "  -c, --ctx-size N       context length in tokens (default 8192; --max-context too)\n"
      "  -t, --threads N        CPU worker threads (default 4)\n"
      "  --chunk N              prefill chunk of tokens (default 64)\n"
      "  --core N               NPU core to use: 0..2 (default: all)\n"
      "  --cpu-attention        compute every attention on the CPU\n"
      "  --no-overlap           prefill one block at a time\n"
      "  --front HOST:PORT      the model's first layers run on another board\n"
      "                         (rcdl-cli -m DIR --front HOST:PORT ... there)\n"
      "  --no-stats             do not print the timing line on stderr\n"
      "  -v, --verbose          print the prompt and the time breakdown on stderr\n"
      "  -h, --help             this help\n");
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    std::string key = a, inline_val;
    bool has_inline = false;
    if (a.rfind("--", 0) == 0) {
      const size_t eq = a.find('=');
      if (eq != std::string::npos) {
        key = a.substr(0, eq);
        inline_val = a.substr(eq + 1);
        has_inline = true;
      }
    }
    auto val = [&]() -> std::string {
      if (has_inline) return inline_val;
      if (i + 1 >= argc) usage_error(key + " needs a value");
      return argv[++i];
    };
    if (key == "-h" || key == "--help") {
      print_help();
      std::exit(0);
    } else if (key == "-m" || key == "--model") o.model = val();
    else if (key == "-p" || key == "--prompt") { o.prompt = val(); o.has_prompt = true; }
    else if (key == "-s" || key == "--system" || key == "--system-prompt") o.system = val();
    else if (key == "-i" || key == "--interactive") o.interactive = true;
    else if (key == "--raw" || key == "-r") o.raw = true;
    else if (key == "--think") o.think = true;
    else if (key == "--no-think") o.think = false;
    else if (key == "--tokenize") o.tokenize = true;
    else if (key == "--show-prompt") o.show_prompt = true;
    else if (key == "--no-spec") o.no_spec = true;
    else if (key == "--no-overlap") o.no_overlap = true;
    else if (key == "--cpu-attention") o.cpu_attention = true;
    else if (key == "--no-stats") o.no_stats = true;
    else if (key == "-v" || key == "--verbose") o.verbose = true;
    else if (key == "--front") o.front = val();
    else if (key == "-n" || key == "--predict" || key == "--max-tokens" || key == "--max-new-tokens")
      o.max_new = int(parse_long(val(), key));
    else if (key == "-c" || key == "--ctx-size" || key == "--max-context" || key == "--ctx")
      o.ctx = int(parse_long(val(), key));
    else if (key == "-t" || key == "--threads") o.threads = int(parse_long(val(), key));
    else if (key == "--chunk" || key == "--prefill-chunk") o.chunk = int(parse_long(val(), key));
    else if (key == "--core") o.core = int(parse_long(val(), key));
    else if (key == "--temp" || key == "--temperature") o.temp = float(parse_double(val(), key));
    else if (key == "--top-k") o.top_k = int(parse_long(val(), key));
    else if (key == "--top-p") o.top_p = float(parse_double(val(), key));
    else if (key == "--min-p") o.min_p = float(parse_double(val(), key));
    else if (key == "--typical-p" || key == "--typ-p") o.typ_p = float(parse_double(val(), key));
    else if (key == "--repeat-penalty" || key == "--repetition-penalty")
      o.repeat_penalty = float(parse_double(val(), key));
    else if (key == "--repeat-last-n" || key == "--penalty-last-n") o.repeat_last_n = int(parse_long(val(), key));
    else if (key == "--presence-penalty") o.presence_penalty = float(parse_double(val(), key));
    else if (key == "--frequency-penalty") o.frequency_penalty = float(parse_double(val(), key));
    else if (key == "--seed") { o.seed = uint64_t(parse_long(val(), key)); o.has_seed = true; }
    else if (a.rfind("-", 0) == 0) usage_error("unknown option " + a);
    else if (!o.has_prompt) { o.prompt = a; o.has_prompt = true; }
    else usage_error("unexpected argument " + a);
  }
  if (o.model.empty()) usage_error("--model MODEL_DIR is required");
  if (o.interactive && o.has_prompt) usage_error("--interactive and --prompt: one or the other");
  if ((o.tokenize || o.show_prompt) && o.interactive) usage_error("--tokenize / --show-prompt need --prompt");
  return o;
}

std::string render_prompt(const Options& o, const ChatFormat& fmt, const std::vector<ChatMessage>& messages) {
  if (o.raw) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it)
      if (it->role == "user") return it->content;
    return "";
  }
  return fmt.render(messages, o.think, {});
}

bool ends_with_fffd(const std::string& s) {
  return s.size() >= 3 && s.compare(s.size() - 3, 3, "\xEF\xBF\xBD") == 0;
}

// One generation: prompt -> streamed text on stdout; returns the reply text.
std::string generate(Model& m, const Tokenizer& tok, const std::string& prompt_text, const Options& o) {
  const std::vector<int> ids = tok.encode(prompt_text);
  if (ids.empty()) throw std::runtime_error("empty prompt (no tokens)");
  const int ctx = m.info().max_context;
  int limit;
  if (o.max_new < 0) {
    limit = ctx - int(ids.size());
    if (limit <= 0) throw std::runtime_error("prompt (" + std::to_string(ids.size()) + " tokens) fills the context (" +
                                             std::to_string(ctx) + ")");
  } else {
    limit = o.max_new;
    if (int(ids.size()) + limit > ctx)
      throw std::runtime_error("prompt (" + std::to_string(ids.size()) + ") + max_new_tokens (" +
                               std::to_string(limit) + ") exceed the context (" + std::to_string(ctx) +
                               "): raise --ctx-size");
  }
  if (o.verbose) {
    std::fprintf(stderr, "--- prompt (%zu tokens) ---\n%s\n--- end prompt ---\n", ids.size(), prompt_text.c_str());
  }
  m.reset();
  m.resetTiming();
  SamplingParams sp;
  sp.temp = o.temp;
  sp.top_p = o.top_p;
  sp.top_k = o.top_k;
  sp.min_p = o.min_p;
  sp.typ_p = o.typ_p;
  sp.rep_pen = o.repeat_penalty;
  sp.penalty_last_n = o.repeat_last_n;
  sp.penalty_freq = o.frequency_penalty;
  sp.penalty_present = o.presence_penalty;
  if (o.has_seed) sp.seed = o.seed;
  sp.eos = m.info().stop_ids;
  Sampler sampler(sp);
  const int V = m.info().vocab;
  const std::vector<int>& stops = m.info().stop_ids;
  auto is_stop = [&](int id) { return std::find(stops.begin(), stops.end(), id) != stops.end(); };

  const auto t0 = std::chrono::steady_clock::now();
  const float* logits = m.feed(ids.data(), int(ids.size()));
  const double prefill_wall =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  int nxt = sampler.pick([logits](int i) { return logits[i]; }, V);
  if (nxt >= 0) sampler.record(nxt);

  std::vector<int> gen;
  gen.reserve(size_t(std::max(0, std::min(limit, ctx))));
  std::string sent;
  bool printed = false;
  char last_char = '\n';
  auto emit = [&](int id) {
    gen.push_back(id);
    const std::string text = tok.decode(gen, false);
    if (ends_with_fffd(text)) return;
    if (text.size() > sent.size()) {
      const std::string piece = text.substr(sent.size());
      std::fwrite(piece.data(), 1, piece.size(), stdout);
      std::fflush(stdout);
      sent = text;
      printed = true;
      last_char = piece.back();
    }
  };

  const bool spec = m.info().speculative && !o.no_spec;
  int emitted = 0;
  while (emitted < limit) {
    if (nxt < 0 || is_stop(nxt)) break;
    emit(nxt);
    ++emitted;
    if (emitted >= limit) break;
    const int cur = nxt;
    if (spec) {
      int32_t out2[2];
      const int n = m.speculativeStep(cur, sampler, out2);
      if (n == 2) {
        if (is_stop(out2[0])) break;
        emit(out2[0]);
        ++emitted;
        if (emitted >= limit) break;
        nxt = out2[1];
      } else {
        nxt = out2[0];
      }
    } else {
      logits = m.feed(&cur, 1);
      nxt = sampler.pick([logits](int i) { return logits[i]; }, V);
      if (nxt >= 0) sampler.record(nxt);
    }
  }
  // The reply's whole text (as Python's _text finishes: what the held-back
  // bytes decode to once the last token is in).
  const std::string full = tok.decode(gen, false);
  if (full.size() > sent.size()) {
    const std::string piece = full.substr(sent.size());
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    std::fflush(stdout);
    sent = full;
    printed = true;
    last_char = piece.back();
  }
  if (printed && last_char != '\n') std::fputc('\n', stdout);
  if (printed || !gen.empty()) std::fflush(stdout);

  if (!o.no_stats) {
    const rcdl::llm::Timing t = m.timing();
    const double prefill_tps = prefill_wall > 0 ? double(ids.size()) / prefill_wall * 1e3 : 0.0;
    const double decode_tps = t.decode_ms > 0 ? double(t.decode_tokens) / t.decode_ms * 1e3 : 0.0;
    std::fprintf(stderr,
                 "rcdl-cli: prompt %zu tokens, %zu generated | prefill %.1f tok/s (%.1f ms) | "
                 "decode %.2f tok/s (%d tokens, %.1f ms)",
                 ids.size(), gen.size(), prefill_tps, prefill_wall, decode_tps, t.decode_tokens, t.decode_ms);
    if (t.spec_steps)
      std::fprintf(stderr, " | speculative: %d steps, draft taken %d (%.2f)", t.spec_steps, t.spec_accepted,
                   double(t.spec_accepted) / t.spec_steps);
    std::fprintf(stderr, "\n");
    if (o.verbose)
      std::fprintf(stderr, "rcdl-cli: NPU %.1f ms over %d submissions; GDN %.1f ms; attention %.1f ms; I/O %.1f ms\n",
                   t.npu_ms, t.npu_submissions, t.gdn_ms, t.attention_ms, t.io_ms);
  }
  return full;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse_args(argc, argv);
    const Tokenizer tok = Tokenizer::load_model(o.model);
    const ChatFormat fmt = ChatFormat::load_model(o.model);

    // --show-prompt / --tokenize: text-level checks, no model load (no NPU needed).
    if (o.show_prompt || o.tokenize) {
      std::vector<ChatMessage> msgs;
      if (!o.system.empty()) msgs.push_back({"system", o.system, false, "", {}});
      msgs.push_back({"user", o.prompt, false, "", {}});
      const std::string text = render_prompt(o, fmt, msgs);
      if (o.show_prompt) {
        std::fwrite(text.data(), 1, text.size(), stdout);
        if (text.empty() || text.back() != '\n') std::fputc('\n', stdout);
      }
      if (o.tokenize) {
        const std::vector<int> ids = tok.encode(text);
        for (size_t i = 0; i < ids.size(); ++i)
          std::printf("%s%d", i ? " " : "", ids[i]);
        std::printf("\n");
      }
      return 0;
    }

    LoadOptions lo;
    lo.max_context = o.ctx;
    lo.prefill_chunk = o.chunk;
    lo.threads = o.threads;
    lo.speculative = !o.no_spec;
    lo.npu_core = o.core;
    lo.npu_attention = !o.cpu_attention;
    lo.overlap = !o.no_overlap;
    lo.front = o.front;
    const auto t_load = std::chrono::steady_clock::now();
    Model m = Model::load(o.model, lo);
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    const auto& info = m.info();
    std::fprintf(stderr, "rcdl-cli: loaded %s (%s, %d layers, vocab %d, context %d) in %.1f s\n",
                 o.model.c_str(), info.precision.c_str(), info.layers, info.vocab, info.max_context, load_s);

    if (o.interactive || !o.has_prompt) {
      const bool tty = isatty(STDIN_FILENO) != 0;
      std::vector<ChatMessage> history;
      if (!o.system.empty()) history.push_back({"system", o.system, false, "", {}});
      if (tty)
        std::fprintf(stderr, "rcdl-cli: %s%s. /exit to quit%s.\n", o.raw ? "raw completion" : "chat",
                     (!o.raw && fmt.thinks()) ? (o.think ? ", thinking on" : ", thinking off") : "",
                     o.raw ? "" : ", /reset to clear");
      std::string line;
      for (;;) {
        if (tty) {
          std::fputs("> ", stderr);
          std::fflush(stderr);
        }
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset" || line == "/clear") {
          history.clear();
          if (!o.system.empty()) history.push_back({"system", o.system, false, "", {}});
          std::fprintf(stderr, "rcdl-cli: conversation cleared\n");
          continue;
        }
        if (line.empty()) continue;
        try {
          if (o.raw) {
            generate(m, tok, line, o);
          } else {
            history.push_back({"user", line, false, "", {}});
            const std::string reply = generate(m, tok, fmt.render(history, o.think, {}), o);
            if (!reply.empty()) history.push_back({"assistant", reply, false, "", {}});
          }
        } catch (const std::exception& e) {
          std::fprintf(stderr, "rcdl-cli: %s\n", e.what());
        }
      }
      return 0;
    }

    std::vector<ChatMessage> msgs;
    if (!o.system.empty()) msgs.push_back({"system", o.system, false, "", {}});
    msgs.push_back({"user", o.prompt, false, "", {}});
    generate(m, tok, render_prompt(o, fmt, msgs), o);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rcdl-cli: %s\n", e.what());
    return 1;
  }
}
