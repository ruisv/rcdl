// SPDX-License-Identifier: Apache-2.0
//
// rcdl-cli — run a converted language model from the command line, in C++
// only (no Python): tokenizer, chat template, NPU inference, streaming text
// out. Installed with the library; llm_run (an example) works on token ids:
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
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "rcdl/llm/chat_format.h"
#include "rcdl/llm/jev.h"
#include "rcdl/llm/model.h"
#include "rcdl/llm/sage.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/llm/startlux.h"
#include "rcdl/llm/tokenizer.h"
#include "rcdl/llm/unlimited_svg.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/vision.h"
#include "rcdl/version.h"

using rcdl::llm::ChatFormat;
using rcdl::llm::ChatMessage;
using rcdl::llm::JevDecider;
using rcdl::llm::UnlimitedSvgGenerator;
using rcdl::llm::LoadOptions;
using rcdl::llm::Model;
using rcdl::llm::Sampler;
using rcdl::llm::SamplingParams;
using rcdl::llm::SageDecider;
using rcdl::llm::StartLuxDecider;
using rcdl::llm::isJevDecisionModel;
using rcdl::llm::isSageDecisionModel;
using rcdl::llm::Tokenizer;
using rcdl::llm::VisionEncoder;
using rcdl::llm::RgbImage;
using rcdl::llm::loadImage;
using rcdl::llm::resizeBicubic;

namespace {

struct Options {
  std::string model, prompt, system, front, decide;
  std::vector<std::string> images;
  bool has_prompt = false, interactive = false, raw = false;
  bool think = false, no_spec = false, no_overlap = false, cpu_attention = false;
  bool no_stats = false, verbose = false, tokenize = false, show_prompt = false;
  int max_new = 256, ctx = 8192, threads = 4, chunk = 64, core = -1, space_split = 0;
  bool max_new_set = false;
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

int parse_int(const std::string& s, const std::string& opt) {
  const long v = parse_long(s, opt);
  if (v < -1 || v > (1 << 24)) usage_error(opt + ": out of range: " + s);
  return int(v);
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
      "Chats with a language model on the board's NPU, without Python. MODEL_DIR is a\n"
      "directory with model.json: a ready one from https://huggingface.co/ruisv, or\n"
      "one you made with `python -m rcdl.llm.convert`.\n"
      "\n"
      "  rcdl-cli -m qwen3.5-0.8b-w8 -p \"Why is the sky blue?\"    one question\n"
      "  rcdl-cli -m qwen3.5-0.8b-w8                               a conversation\n"
      "  rcdl-cli -m rcdl-unlimited-svg-w8 --image pic.png -p \"SVG:\"   image to SVG (CPU)\n"
      "\n"
      "Prompt and mode:\n"
      "  -m, --model DIR        converted model directory (required)\n"
      "  -p, --prompt TEXT      the prompt; one turn and exit\n"
      "  -i, --interactive      chat on stdin, one message per line (without --prompt too)\n"
      "                         (/exit to quit, /reset to clear the conversation)\n"
      "  -s, --system TEXT      system prompt (chat mode)\n"
      "  --image PATH           image for a vision model (repeatable, before the prompt;\n"
      "                         needs --prompt; the model folder's vision encoder).\n"
      "                         Unlimited-SVG takes exactly one image, e.g. -p \"SVG:\";\n"
      "                         vision runs on CPU + NPU when available (1024x1024 input;\n"
      "                         default 4096 tokens; RCDL_UNLIMITED_SVG_CPU=1 forces CPU)\n"
      "  --raw                  completion mode: the prompt as written, no chat template\n"
      "  --decide FILE          decision model (StartLux-Decision, Sage-Decision-1.5 or\n"
      "                         Qwen-Audio-Jev): a request JSON in FILE (or - for stdin);\n"
      "                         prints the response JSON and exits. A request may carry\n"
      "                         base64 images (\"images\") when the model folder has a\n"
      "                         vision encoder; Qwen-Audio-Jev requests take audio paths\n"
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
      "  --space-split L        layers from L on in a second NPU address space (big models)\n"
      "  --front HOST:PORT      the model's first layers run on another board\n"
      "                         (python -m rcdl.llm.front runs there)\n"
      "  --no-stats             do not print the timing line on stderr\n"
      "  -v, --verbose          print the prompt and the time breakdown on stderr\n"
      "  --version              print RCDL's version and exit\n"
      "  -h, --help             this help\n"
      "\n"
      "The reply goes to stdout, everything else to stderr. Exit status: 0 fine, 1 an error\n"
      "while running, 2 wrong options.\n");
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
    } else if (key == "--version") {
      std::printf("rcdl-cli %s\n", RCDL_VERSION_STRING);
      std::exit(0);
    } else if (key == "-m" || key == "--model") o.model = val();
    else if (key == "-p" || key == "--prompt") { o.prompt = val(); o.has_prompt = true; }
    else if (key == "-s" || key == "--system" || key == "--system-prompt") o.system = val();
    else if (key == "-i" || key == "--interactive") o.interactive = true;
    else if (key == "--image") o.images.push_back(val());
    else if (key == "--decide") o.decide = val();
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
    else if (key == "-n" || key == "--predict" || key == "--max-tokens" || key == "--max-new-tokens") {
      o.max_new = parse_int(val(), key);
      o.max_new_set = true;
    }
    else if (key == "-c" || key == "--ctx-size" || key == "--max-context" || key == "--ctx")
      o.ctx = parse_int(val(), key);
    else if (key == "-t" || key == "--threads") o.threads = parse_int(val(), key);
    else if (key == "--chunk" || key == "--prefill-chunk") o.chunk = parse_int(val(), key);
    else if (key == "--core") o.core = parse_int(val(), key);
    else if (key == "--space-split") o.space_split = parse_int(val(), key);
    else if (key == "--temp" || key == "--temperature") o.temp = float(parse_double(val(), key));
    else if (key == "--top-k") o.top_k = parse_int(val(), key);
    else if (key == "--top-p") o.top_p = float(parse_double(val(), key));
    else if (key == "--min-p") o.min_p = float(parse_double(val(), key));
    else if (key == "--typical-p" || key == "--typ-p") o.typ_p = float(parse_double(val(), key));
    else if (key == "--repeat-penalty" || key == "--repetition-penalty")
      o.repeat_penalty = float(parse_double(val(), key));
    else if (key == "--repeat-last-n" || key == "--penalty-last-n") o.repeat_last_n = parse_int(val(), key);
    else if (key == "--presence-penalty") o.presence_penalty = float(parse_double(val(), key));
    else if (key == "--frequency-penalty") o.frequency_penalty = float(parse_double(val(), key));
    else if (key == "--seed") { o.seed = uint64_t(parse_long(val(), key)); o.has_seed = true; }
    else if (a.rfind("-", 0) == 0) usage_error("unknown option " + a);
    else if (!o.has_prompt) { o.prompt = a; o.has_prompt = true; }
    else usage_error("unexpected argument " + a);
  }
  if (o.model.empty()) usage_error("--model MODEL_DIR is required");
  if (o.max_new == 0) usage_error("--predict: 1 or more tokens, or -1 for no limit");
  if (o.ctx < 1) usage_error("--ctx-size: 1 or more tokens");
  if (o.threads < 1) usage_error("--threads: 1 or more");
  if (o.chunk < 3 || o.chunk > 512) usage_error("--chunk: 3 to 512 tokens");
  if (o.space_split < 0) usage_error("--space-split: a layer's number");
  if (o.temp < 0) usage_error("--temp: 0 (greedy) or more");
  if (o.top_k < 0) usage_error("--top-k: 0 (off) or more");
  if (o.top_p <= 0 || o.top_p > 1) usage_error("--top-p: above 0, at most 1");
  if (o.min_p < 0 || o.min_p > 1) usage_error("--min-p: 0 to 1");
  if (o.typ_p <= 0 || o.typ_p > 1) usage_error("--typical-p: above 0, at most 1");
  if (o.repeat_penalty <= 0) usage_error("--repeat-penalty: above 0");
  if (o.interactive && o.has_prompt) usage_error("--interactive and --prompt: one or the other");
  if ((o.tokenize || o.show_prompt) && !o.has_prompt) usage_error("--tokenize / --show-prompt need --prompt");
  if (!o.images.empty()) {
    if (o.interactive || !o.has_prompt) usage_error("--image needs --prompt (single-turn)");
    if (o.raw) usage_error("--image cannot be combined with --raw");
  }
  if (!o.decide.empty()) {
    if (o.has_prompt || o.interactive || !o.images.empty() || o.tokenize || o.show_prompt || o.raw)
      usage_error("--decide takes a request file; it cannot be combined with prompt / chat options");
  }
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

struct PreparedPrompt {
  std::string text;
  std::vector<int> ids;
  std::vector<float> rows;     // image rows, for feedMixed
  std::vector<int32_t> pos3;   // (t, h, w) per position, for feedMixed
  bool mixed = false;
  int32_t placeholder = 0;
  size_t image_rows = 0;
  int deepstack_count = 0;
  std::vector<float> deepstack;
};

PreparedPrompt prepare_text(const Tokenizer& tok, std::string text) {
  PreparedPrompt p;
  p.text = std::move(text);
  p.ids = tok.encode(p.text);
  return p;
}

struct PreparedImage {
  int height = 0, width = 0, tokens = 0;
  std::vector<float> rows;
  std::vector<std::vector<float>> deepstack;
};

PreparedImage prepare_image(const VisionEncoder& vis, const std::string& path, int hidden, bool verbose) {
  const auto t0 = std::chrono::steady_clock::now();
  const RgbImage img = loadImage(path);
  int th = 0, tw = 0;
  vis.targetSize(img.height, img.width, &th, &tw);
  const RgbImage prep = resizeBicubic(img, th, tw);
  PreparedImage out;
  out.height = th;
  out.width = tw;
  out.tokens = vis.tokens(th, tw);
  out.rows = vis.embedWithDeepStack(prep.rgb.data(), th, tw, out.deepstack);
  if (out.rows.size() != size_t(out.tokens) * size_t(hidden))
    throw std::runtime_error("the vision encoder's rows are not of this language model's width");
  if (verbose) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "rcdl-cli: image %s: %dx%d -> %dx%d, %d tokens (%.0f ms)\n", path.c_str(), img.width,
                 img.height, tw, th, out.tokens, ms);
  }
  return out;
}

// The chat prompt's placeholder tokens replaced by one negative id per row of the image's
// rows (what Python's Model.chat_ids does for the language model's feedMixed).
PreparedPrompt prepare_with_images(const Tokenizer& tok, const VisionEncoder& vis,
                                   const std::vector<std::string>& image_paths, std::string prompt_text,
                                   int hidden, bool verbose) {
  PreparedPrompt p;
  p.text = std::move(prompt_text);
  if (p.text.empty()) p.text = " ";
  const int pad = vis.imageToken();
  const std::vector<int> raw = tok.encode(p.text);
  std::vector<PreparedImage> images;
  images.reserve(image_paths.size());
  for (const std::string& path : image_paths) images.push_back(prepare_image(vis, path, hidden, verbose));
  int cur = 0;                // rotary position; the context starts empty (m.reset() per turn)
  size_t k = 0;               // next image
  for (const int t : raw) {
    if (t != pad) {
      p.ids.push_back(t);
      p.pos3.push_back(cur);
      p.pos3.push_back(cur);
      p.pos3.push_back(cur);
      ++cur;
      continue;
    }
    if (k >= images.size())
      throw std::runtime_error("the prompt has more image markers than --image arguments");
    const PreparedImage& im = images[k];
    const int32_t key = int32_t(-1 - int(k));
    for (int i = 0; i < im.tokens; ++i) p.ids.push_back(key);
    p.rows.insert(p.rows.end(), im.rows.begin(), im.rows.end());
    const std::vector<int32_t> pos = vis.positions(im.height, im.width, cur);
    p.pos3.insert(p.pos3.end(), pos.begin(), pos.end());
    int32_t mx = cur - 1;
    for (const int32_t v : pos) mx = std::max(mx, v);
    cur = mx + 1;
    p.image_rows += size_t(im.tokens);
    ++k;
  }
  if (k != images.size())
    throw std::runtime_error("the prompt holds " + std::to_string(k) + " image marker(s) for " +
                             std::to_string(images.size()) + " --image argument(s)");
  // The language model consumes [layer, all image tokens, hidden], in prompt order.
  p.deepstack_count = images.empty() ? 0 : int(images.front().deepstack.size());
  for (const auto& im : images)
    if (int(im.deepstack.size()) != p.deepstack_count)
      throw std::runtime_error("inconsistent number of DeepStack layers");
  for (int layer = 0; layer < p.deepstack_count; ++layer)
    for (const auto& im : images) {
      const auto& rows = im.deepstack[size_t(layer)];
      p.deepstack.insert(p.deepstack.end(), rows.begin(), rows.end());
    }
  p.mixed = true;
  p.placeholder = pad;
  return p;
}

// One generation: prompt -> streamed text on stdout; returns the reply text.
std::string generate(Model& m, const Tokenizer& tok, const PreparedPrompt& p, const Options& o) {
  const std::vector<int>& ids = p.ids;
  if (ids.empty()) throw std::runtime_error("empty prompt (no tokens)");
  const int ctx = m.info().max_context;
  int limit;
  if (o.max_new < 0) {
    limit = ctx - int(ids.size());
    if (limit <= 0) throw std::runtime_error("prompt (" + std::to_string(ids.size()) + " tokens) fills the context (" +
                                             std::to_string(ctx) + ")");
  } else {
    limit = o.max_new;
    if (int64_t(ids.size()) + limit > ctx)
      throw std::runtime_error("prompt (" + std::to_string(ids.size()) + ") + max_new_tokens (" +
                               std::to_string(limit) + ") exceed the context (" + std::to_string(ctx) +
                               "): raise --ctx-size");
  }
  if (o.verbose) {
    std::fprintf(stderr, "--- prompt (%zu tokens%s) ---\n%s\n--- end prompt ---\n", ids.size(),
                 p.mixed ? (", " + std::to_string(p.image_rows) + " image rows").c_str() : "", p.text.c_str());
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
  const float* logits =
      p.mixed ? m.feedMixedDeepStack(ids.data(), int(ids.size()), p.rows.data(), p.pos3.data(),
                                    p.placeholder, p.deepstack.data(), p.deepstack_count)
              : m.feed(ids.data(), int(ids.size()));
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

// What people get wrong most, said before the library's own message would be about a file.
void check_model_dir(const std::string& dir) {
  struct stat st{};
  if (::stat(dir.c_str(), &st) != 0)
    throw std::runtime_error("no model directory " + dir + (errno == ENOENT ? "" : std::string(": ") + std::strerror(errno)) +
                             " (ready ones: https://huggingface.co/ruisv)");
  if (!S_ISDIR(st.st_mode))
    throw std::runtime_error(dir + " is a file: --model takes the directory that holds model.json");
  if (::access((dir + "/model.json").c_str(), F_OK) != 0)
    throw std::runtime_error(dir + " has no model.json, so it is not a converted model: take a ready one "
                             "(https://huggingface.co/ruisv) or convert the checkpoint with python -m rcdl.llm.convert");
}

LoadOptions make_load_options(const Options& o) {
  LoadOptions lo;
  lo.max_context = o.ctx;
  lo.prefill_chunk = o.chunk;
  lo.threads = o.threads;
  lo.speculative = !o.no_spec;
  lo.npu_core = o.core;
  lo.npu_attention = !o.cpu_attention;
  lo.overlap = !o.no_overlap;
  lo.address_space_split = o.space_split;
  lo.front = o.front;
  return lo;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse_args(argc, argv);
    check_model_dir(o.model);
    if (rcdl::llm::isUnlimitedSvgModel(o.model)) {
      if (!o.decide.empty()) throw std::runtime_error("Unlimited-SVG does not take --decide");
      if (o.show_prompt || o.tokenize)
        throw std::runtime_error("Unlimited-SVG does not support --show-prompt / --tokenize");
      if (o.has_prompt == false)
        throw std::runtime_error("Unlimited-SVG needs -p/--prompt TEXT (for example -p \"SVG:\") and one --image PATH");
      if (o.images.size() != 1)
        throw std::runtime_error("Unlimited-SVG needs exactly one --image PATH");
      auto gen = UnlimitedSvgGenerator::load(o.model, o.threads);
      const int max_new = o.max_new_set ? o.max_new : 4096;
      const auto t0 = std::chrono::steady_clock::now();
      const std::string out = gen.generate(o.images[0], o.prompt, max_new, o.ctx, [](const std::string& piece) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
      });
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (out.empty() || out.back() != '\n') std::fputc('\n', stdout);
      std::fflush(stdout);
      std::string accel;
      if (gen.usingNpuVision()) accel += ", NPU vision";
      if (gen.usingNpuText()) accel += ", NPU text";
      if (accel.empty()) accel = " vision";
      std::fprintf(stderr, "rcdl-cli: Unlimited-SVG generated %zu bytes in %.1f s (CPU%s)\n", out.size(), sec,
                   accel.c_str());
      return 0;
    }
    if (!o.decide.empty()) {
      std::string req;
      std::string base_dir;
      if (o.decide == "-") {
        req.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
      } else {
        std::ifstream f(o.decide, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open request file " + o.decide);
        req.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        const size_t slash = o.decide.find_last_of('/');
        if (slash != std::string::npos) base_dir = slash == 0 ? "/" : o.decide.substr(0, slash);
      }
      std::string resp;
      if (isJevDecisionModel(o.model)) {
        JevDecider dec = JevDecider::load(o.model, make_load_options(o));
        resp = dec.decide(req, base_dir);
      } else if (isSageDecisionModel(o.model)) {
        SageDecider dec = SageDecider::load(o.model, make_load_options(o));
        resp = dec.decide(req);
      } else {
        StartLuxDecider dec = StartLuxDecider::load(o.model, make_load_options(o));
        resp = dec.decide(req);
      }
      std::fwrite(resp.data(), 1, resp.size(), stdout);
      std::fputc('\n', stdout);
      return 0;
    }
    const Tokenizer tok = Tokenizer::loadModel(o.model);
    const ChatFormat fmt = ChatFormat::loadModel(o.model);

    // --show-prompt / --tokenize: text-level checks, no model load (no NPU needed).
    if (o.show_prompt || o.tokenize) {
      std::string user_content = o.prompt;
      if (!o.images.empty()) {
        const VisionEncoder vis = VisionEncoder::load(o.model, o.core);
        user_content.clear();
        for (size_t i = 0; i < o.images.size(); ++i) user_content += vis.placeholder();
        user_content += o.prompt;
      }
      std::vector<ChatMessage> msgs;
      if (!o.system.empty()) msgs.push_back({"system", o.system, false, "", {}});
      msgs.push_back({"user", user_content, false, "", {}});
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

    const LoadOptions lo = make_load_options(o);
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
        const size_t turns = history.size();
        try {
          if (o.raw) {
            generate(m, tok, prepare_text(tok, line), o);
          } else {
            history.push_back({"user", line, false, "", {}});
            const std::string reply =
                generate(m, tok, prepare_text(tok, fmt.render(history, o.think, {})), o);
            if (!reply.empty()) history.push_back({"assistant", reply, false, "", {}});
          }
        } catch (const std::exception& e) {
          history.resize(turns);  // the failed turn is not part of the conversation
          std::fprintf(stderr, "rcdl-cli: %s\n", e.what());
        }
      }
      return 0;
    }

    if (!o.images.empty()) {
      const VisionEncoder vis = VisionEncoder::load(o.model, o.core);
      std::string user_content;
      for (size_t i = 0; i < o.images.size(); ++i) user_content += vis.placeholder();
      user_content += o.prompt;
      std::vector<ChatMessage> msgs;
      if (!o.system.empty()) msgs.push_back({"system", o.system, false, "", {}});
      msgs.push_back({"user", user_content, false, "", {}});
      generate(m, tok, prepare_with_images(tok, vis, o.images, render_prompt(o, fmt, msgs), info.hidden, o.verbose), o);
      return 0;
    }
    std::vector<ChatMessage> msgs;
    if (!o.system.empty()) msgs.push_back({"system", o.system, false, "", {}});
    msgs.push_back({"user", o.prompt, false, "", {}});
    generate(m, tok, prepare_text(tok, render_prompt(o, fmt, msgs)), o);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rcdl-cli: %s\n", e.what());
    return 1;
  }
}
