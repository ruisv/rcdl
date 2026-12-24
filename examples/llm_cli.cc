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
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

#include "rcdl/llm/chat_format.h"
#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/llm/startlux.h"
#include "rcdl/llm/tokenizer.h"
#include "rcdl/llm/vision.h"

#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
#include "rcdl/media/jpeg_codec.h"
#include "rcdl/media/video_frame.h"
#endif

using rcdl::llm::ChatFormat;
using rcdl::llm::ChatMessage;
using rcdl::llm::LoadOptions;
using rcdl::llm::Model;
using rcdl::llm::Sampler;
using rcdl::llm::SamplingParams;
using rcdl::llm::StartLuxDecider;
using rcdl::llm::Tokenizer;
using rcdl::llm::VisionEncoder;

namespace {

// ── images: decode (JPEG on the VPU / PPM), smart-resize, PIL-like bicubic ──────────────

struct RgbImage {
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgb;  // H x W x 3
};

RgbImage load_ppm(const std::string& path, const std::string& data) {
  size_t p = 2;
  auto token = [&]() -> std::string {
    for (;;) {
      while (p < data.size() && (data[p] == ' ' || data[p] == '\t' || data[p] == '\n' || data[p] == '\r')) ++p;
      if (p < data.size() && data[p] == '#') {
        while (p < data.size() && data[p] != '\n') ++p;
        continue;
      }
      break;
    }
    const size_t s = p;
    while (p < data.size() && data[p] != ' ' && data[p] != '\t' && data[p] != '\n' && data[p] != '\r') ++p;
    return data.substr(s, p - s);
  };
  const int w = std::atoi(token().c_str()), h = std::atoi(token().c_str());
  const int maxv = std::atoi(token().c_str());
  if (p < data.size()) ++p;  // the single whitespace after maxval
  if (w <= 0 || h <= 0 || maxv != 255 || data.size() - p < size_t(w) * size_t(h) * 3)
    throw std::runtime_error("cannot read PPM image " + path);
  RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.assign(data.begin() + long(p), data.begin() + long(p + size_t(w) * size_t(h) * 3));
  return img;
}

RgbImage load_image(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open image " + path);
  const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (data.size() >= 2 && data[0] == 'P' && data[1] == '6') return load_ppm(path, data);
#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
  if (data.size() >= 2 && static_cast<unsigned char>(data[0]) == 0xFF &&
      static_cast<unsigned char>(data[1]) == 0xD8) {
    rcdl::JpegDecoder dec(rcdl::PixelFormat::RGB888);
    rcdl::VideoFrame frame;
    if (!dec.decodeFile(path, frame))
      throw std::runtime_error("cannot decode JPEG " + path + ": " + dec.lastError());
    if (frame.format() != rcdl::PixelFormat::RGB888)
      throw std::runtime_error("JPEG decoder did not give RGB888 for " + path);
    const int w = frame.width(), h = frame.height();
    const int stride = frame.view().effWStride();  // pixels
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(size_t(w) * size_t(h) * 3);
    const std::uint8_t* px = frame.beginCpuRead();
    for (int y = 0; y < h; ++y)
      std::memcpy(img.rgb.data() + size_t(y) * size_t(w) * 3, px + size_t(y) * size_t(stride) * 3, size_t(w) * 3);
    frame.endCpuRead();
    return img;
  }
#endif
  throw std::runtime_error("unsupported image format for " + path +
                           " (JPEG needs a build with MPP; PPM P6 is always readable)");
}

// PIL's Image.BICUBIC (a = -0.5, support 2.0, antialiased when downscaling, fixed point 22 bits).
RgbImage resize_bicubic(const RgbImage& src, int out_h, int out_w) {
  if (src.height == out_h && src.width == out_w) return src;
  struct Coeff {
    int start;
    std::vector<long long> k;
  };
  auto build = [](int in_size, int out_size) {
    std::vector<Coeff> cs;
    cs.resize(size_t(out_size));
    const double scale = double(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    auto bicubic = [](double x) {
      const double a = -0.5;
      x = std::fabs(x);
      if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
      if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
      return 0.0;
    };
    for (int xx = 0; xx < out_size; ++xx) {
      const double center = (xx + 0.5) * scale;
      int xmin = int(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      int xmax = int(center + support + 0.5);
      if (xmax > in_size) xmax = in_size;
      std::vector<double> w(size_t(xmax - xmin));
      double ww = 0.0;
      for (int x = xmin; x < xmax; ++x) {
        w[size_t(x - xmin)] = bicubic((x - center + 0.5) / filterscale);
        ww += w[size_t(x - xmin)];
      }
      struct C { int start; std::vector<long long> k; } c;
      c.start = xmin;
      c.k.resize(w.size());
      for (size_t i = 0; i < w.size(); ++i) {
        const double v = ww != 0.0 ? w[i] / ww * (1 << 22) : 0.0;
        c.k[i] = v >= 0.0 ? (long long)(v + 0.5) : -(long long)(-v + 0.5);
      }
      cs[size_t(xx)] = Coeff{c.start, std::move(c.k)};
    }
    return cs;
  };
  auto clip8 = [](long long s) -> std::uint8_t {
    const long long v = (s + (1LL << 21)) >> 22;
    return std::uint8_t(v <= 0 ? 0 : (v >= 255 ? 255 : v));
  };
  RgbImage cur = src;
  if (cur.width != out_w) {
    const auto cs = build(cur.width, out_w);
    RgbImage tmp;
    tmp.width = out_w;
    tmp.height = cur.height;
    tmp.rgb.resize(size_t(out_w) * size_t(cur.height) * 3);
    for (int y = 0; y < cur.height; ++y) {
      const std::uint8_t* row = cur.rgb.data() + size_t(y) * size_t(cur.width) * 3;
      std::uint8_t* dst = tmp.rgb.data() + size_t(y) * size_t(out_w) * 3;
      for (int x = 0; x < out_w; ++x) {
        const Coeff& c = cs[size_t(x)];
        long long s0 = 0, s1 = 0, s2 = 0;
        for (size_t k = 0; k < c.k.size(); ++k) {
          const std::uint8_t* px = row + size_t(c.start + int(k)) * 3;
          s0 += px[0] * c.k[k];
          s1 += px[1] * c.k[k];
          s2 += px[2] * c.k[k];
        }
        dst[size_t(x) * 3] = clip8(s0);
        dst[size_t(x) * 3 + 1] = clip8(s1);
        dst[size_t(x) * 3 + 2] = clip8(s2);
      }
    }
    cur = std::move(tmp);
  }
  if (cur.height != out_h) {
    const auto cs = build(cur.height, out_h);
    RgbImage tmp;
    tmp.width = cur.width;
    tmp.height = out_h;
    tmp.rgb.resize(size_t(cur.width) * size_t(out_h) * 3);
    for (int y = 0; y < out_h; ++y) {
      const Coeff& c = cs[size_t(y)];
      std::uint8_t* dst = tmp.rgb.data() + size_t(y) * size_t(cur.width) * 3;
      for (int x = 0; x < cur.width; ++x) {
        long long s0 = 0, s1 = 0, s2 = 0;
        for (size_t k = 0; k < c.k.size(); ++k) {
          const std::uint8_t* px = cur.rgb.data() + (size_t(c.start + int(k)) * size_t(cur.width) + size_t(x)) * 3;
          s0 += px[0] * c.k[k];
          s1 += px[1] * c.k[k];
          s2 += px[2] * c.k[k];
        }
        dst[size_t(x) * 3] = clip8(s0);
        dst[size_t(x) * 3 + 1] = clip8(s1);
        dst[size_t(x) * 3 + 2] = clip8(s2);
      }
    }
    cur = std::move(tmp);
  }
  return cur;
}


struct Options {
  std::string model, prompt, system, front, decide;
  std::vector<std::string> images;
  bool has_prompt = false, interactive = false, raw = false;
  bool think = false, no_spec = false, no_overlap = false, cpu_attention = false;
  bool no_stats = false, verbose = false, tokenize = false, show_prompt = false;
  int max_new = 256, ctx = 8192, threads = 4, chunk = 64, core = -1, space_split = 0;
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
      "  --image PATH           image for a vision model (repeatable, before the prompt;\n"
      "                         needs --prompt; Qwen3.5's image encoder in this build)\n"
      "  --raw                  completion mode: the prompt as written, no chat template\n"
      "  --decide FILE          StartLux-Decision model: a /v1/systemone request JSON in FILE\n"
      "                         (or - for stdin); prints the response JSON and exits\n"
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
    else if (key == "-n" || key == "--predict" || key == "--max-tokens" || key == "--max-new-tokens")
      o.max_new = int(parse_long(val(), key));
    else if (key == "-c" || key == "--ctx-size" || key == "--max-context" || key == "--ctx")
      o.ctx = int(parse_long(val(), key));
    else if (key == "-t" || key == "--threads") o.threads = int(parse_long(val(), key));
    else if (key == "--chunk" || key == "--prefill-chunk") o.chunk = int(parse_long(val(), key));
    else if (key == "--core") o.core = int(parse_long(val(), key));
    else if (key == "--space-split") o.space_split = int(parse_long(val(), key));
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
};

PreparedImage prepare_image(const VisionEncoder& vis, const std::string& path, bool verbose) {
  const auto t0 = std::chrono::steady_clock::now();
  const RgbImage img = load_image(path);
  int th = 0, tw = 0;
  vis.target_size(img.height, img.width, &th, &tw);
  const RgbImage prep = resize_bicubic(img, th, tw);
  PreparedImage out;
  out.height = th;
  out.width = tw;
  out.tokens = vis.tokens(th, tw);
  out.rows = vis.embed(prep.rgb.data(), th, tw);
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
                                   bool verbose) {
  PreparedPrompt p;
  p.text = std::move(prompt_text);
  if (p.text.empty()) p.text = " ";
  const int pad = vis.image_token();
  const std::vector<int> raw = tok.encode(p.text);
  std::vector<PreparedImage> images;
  images.reserve(image_paths.size());
  for (const std::string& path : image_paths) images.push_back(prepare_image(vis, path, verbose));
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
    if (int(ids.size()) + limit > ctx)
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
  const float* logits = p.mixed ? m.feedMixed(ids.data(), int(ids.size()), p.rows.data(), p.pos3.data(), p.placeholder)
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
    if (!o.decide.empty()) {
      const StartLuxDecider dec = StartLuxDecider::load(o.model, make_load_options(o));
      std::string req;
      if (o.decide == "-") {
        req.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
      } else {
        std::ifstream f(o.decide, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open request file " + o.decide);
        req.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
      }
      const std::string resp = dec.decide(req);
      std::fwrite(resp.data(), 1, resp.size(), stdout);
      std::fputc('\n', stdout);
      return 0;
    }
    const Tokenizer tok = Tokenizer::load_model(o.model);
    const ChatFormat fmt = ChatFormat::load_model(o.model);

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
      generate(m, tok, prepare_with_images(tok, vis, o.images, render_prompt(o, fmt, msgs), o.verbose), o);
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
