// SPDX-License-Identifier: Apache-2.0
//
// A converted language model (python -m rcdl.llm.convert) on the board, token
// ids in and out: perplexity, greedy generation, the layers' outputs, timing.
//
//   llm_run MODEL_DIR ppl WINDOWS.npy [--from P] [--windows N] [--out NLL.npy] [--top1 IDS.npy]
//       windows int32 [n][L]; each fed from an empty context, the logits at
//       positions P .. L-2 (default L/2) score the tokens after them.
//   llm_run MODEL_DIR greedy IDS [--tokens N] [--decode-only] [--logits OUT.f32]
//       IDS: a file of token ids (whitespace separated) or a comma list; N
//       greedy tokens (stop ids ignored). --decode-only feeds the prompt a
//       token at a time; --logits writes the logits after the prompt;
//       --suppress a,b never picks those ids (a reference generated with its
//       end-of-text token masked, as Hugging Face's min_new_tokens does);
//       --spec decodes speculatively with the model's MTP layer.
//   llm_run MODEL_DIR layers WINDOWS.npy OUT_PREFIX [--decode] [--pos a,b,..]
//       window 0: OUT_PREFIXlayers.f32 [layers][L][hidden] and
//       OUT_PREFIXlogits.f32 [positions][vocab] at --pos.
//   llm_run MODEL_DIR mc TASKS.txt [--out PRED.txt]
//       multiple choice: each line "<set> <answer> <id A> <id B> <id C> <id D> :
//       <prompt ids>"; the option whose token has the largest logit after
//       the prompt is the answer. Accuracy per set.
//   llm_run MODEL_DIR bench [--prompt N] [--tokens N] [--repeat R] [--spec]
//       prefill N tokens of a fixed text, then N greedy tokens; times.
//
// Common: --chunk C (prefill block), --ctx N (max context), --threads N,
// --core C (the NPU core it runs on, 0..2; default all of them), --cpu-attention
// (every attention on the CPU, LoadOptions::npu_attention off), --no-overlap (a prompt one
// block at a time, LoadOptions::overlap off), --space-split L (the layers from L on in a second
// NPU address space, LoadOptions::address_space_split), --front HOST:PORT (the first layers run
// on another board, LoadOptions::front).
//
//   llm_run MODEL_DIR front --front-layers N [--port 8001]
//       the front board of a model over two boards: serves its first N layers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"

using rcdl::llm::LoadOptions;
using rcdl::llm::Model;
using Clock = std::chrono::steady_clock;

namespace {

struct Npy {
  std::vector<int32_t> data;
  int rows = 0, cols = 0;
};

Npy loadNpyI32(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[10];
  if (std::fread(magic, 1, 10, f) != 10) throw std::runtime_error("short npy");
  const int hl = (unsigned char)magic[8] | ((unsigned char)magic[9] << 8);
  std::string h(size_t(hl), ' ');
  if (std::fread(&h[0], 1, size_t(hl), f) != size_t(hl)) throw std::runtime_error("short npy header");
  if (h.find("<i4") == std::string::npos) throw std::runtime_error(path + ": int32 expected");
  const size_t a = h.find('(');
  Npy n;
  n.rows = std::atoi(h.c_str() + a + 1);
  const size_t c = h.find(',', a);
  n.cols = std::atoi(h.c_str() + c + 1);
  if (n.cols <= 0) n.cols = n.rows, n.rows = 1;
  n.data.resize(size_t(n.rows) * n.cols);
  if (std::fread(n.data.data(), 4, n.data.size(), f) != n.data.size()) throw std::runtime_error("short npy data");
  std::fclose(f);
  return n;
}

void saveNpyF64(const std::string& path, const std::vector<double>& v) {
  FILE* f = std::fopen(path.c_str(), "wb");
  char hdr[128];
  const int hl = std::snprintf(hdr, sizeof hdr, "{'descr': '<f8', 'fortran_order': False, 'shape': (%zu,), }", v.size());
  std::string head(hdr, size_t(hl));
  head.append(size_t(64 - (10 + hl + 1) % 64), ' ');
  head += '\n';
  const unsigned short L = (unsigned short)head.size();
  std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  std::fwrite(&L, 2, 1, f);
  std::fwrite(head.data(), 1, head.size(), f);
  std::fwrite(v.data(), 8, v.size(), f);
  std::fclose(f);
}

std::vector<int32_t> readIds(const std::string& s) {
  std::string text = s;
  std::ifstream f(s);
  if (f) {
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  for (char& c : text)
    if (c == ',') c = ' ';
  std::vector<int32_t> ids;
  std::istringstream is(text);
  for (long v; is >> v;) ids.push_back(int32_t(v));
  return ids;
}

/// -log softmax(l)[target], float64.
double nll(const float* l, int V, int target) {
  double m = l[0];
  for (int i = 1; i < V; ++i) m = std::max(m, double(l[i]));
  double s = 0;
  for (int i = 0; i < V; ++i) s += std::exp(double(l[i]) - m);
  return -(double(l[target]) - m - std::log(s));
}

int argmax(const float* l, int V) { return int(std::max_element(l, l + V) - l); }

double msSince(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

void printTiming(const Model& m) {
  const rcdl::llm::Timing t = m.timing();
  std::printf("  prefill %d tok in %.1f ms (%.1f tok/s); decode %d tok in %.1f ms (%.2f tok/s, %.1f ms/tok)\n",
              t.prefill_tokens, t.prefill_ms, t.prefill_tokens ? t.prefill_tokens / t.prefill_ms * 1e3 : 0.0,
              t.decode_tokens, t.decode_ms, t.decode_tokens ? t.decode_tokens / t.decode_ms * 1e3 : 0.0,
              t.decode_tokens ? t.decode_ms / t.decode_tokens : 0.0);
  std::printf("  NPU %.1f ms over %d submissions; GDN %.1f ms; attention %.1f ms; NPU in/out %.1f ms\n", t.npu_ms,
              t.npu_submissions, t.gdn_ms, t.attention_ms, t.io_ms);
  if (t.front_ms > 0) std::printf("  waiting for the front board %.1f ms\n", t.front_ms);
  if (t.spec_steps)
    std::printf("  speculative: %d steps, draft taken %d (%.3f), %.2f tokens a step\n", t.spec_steps, t.spec_accepted,
                double(t.spec_accepted) / t.spec_steps, double(t.decode_tokens) / t.spec_steps);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s MODEL_DIR ppl|greedy|layers|bench ... (see the source)\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1], mode = argv[2];
  std::vector<std::string> pos_args;
  LoadOptions o;
  int from = -1, nwin = -1, tokens = 64, prompt_len = 512, repeat = 1, port = 8001;
  bool decode_only = false, spec = false;
  std::string out, logits_out, pos_list = "0,1,63,64,255,256,400,511", suppress, top1_out;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--chunk") o.prefill_chunk = std::atoi(val().c_str());
    else if (a == "--ctx") o.max_context = std::atoi(val().c_str());
    else if (a == "--threads") o.threads = std::atoi(val().c_str());
    else if (a == "--core") o.npu_core = std::atoi(val().c_str());
    else if (a == "--cpu-attention") o.npu_attention = false;
    else if (a == "--no-overlap") o.overlap = false;
    else if (a == "--space-split") o.address_space_split = std::atoi(val().c_str());
    else if (a == "--front") o.front = val();
    else if (a == "--front-layers") o.front_layers = std::atoi(val().c_str());
    else if (a == "--port") port = std::atoi(val().c_str());
    else if (a == "--from") from = std::atoi(val().c_str());
    else if (a == "--windows") nwin = std::atoi(val().c_str());
    else if (a == "--out") out = val();
    else if (a == "--tokens") tokens = std::atoi(val().c_str());
    else if (a == "--prompt") prompt_len = std::atoi(val().c_str());
    else if (a == "--repeat") repeat = std::atoi(val().c_str());
    else if (a == "--decode-only" || a == "--decode") decode_only = true;
    else if (a == "--spec") spec = true;
    else if (a == "--logits") logits_out = val();
    else if (a == "--pos") pos_list = val();
    else if (a == "--suppress") suppress = val();
    else if (a == "--top1") top1_out = val();
    else if (a.rfind("--", 0) == 0) {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    } else pos_args.push_back(a);
  }
  if (mode == "ppl" || mode == "layers") o.all_logits = true;
  if (mode == "ppl" || mode == "layers") o.max_context = std::max(o.max_context, 4096);
  o.speculative = spec || mode == "front";
  const auto t_load = Clock::now();
  Model m = Model::load(dir, o);
  const auto& info = m.info();
  std::fprintf(stderr, "loaded %s (%s, %d layers, vocab %d) in %.1f s; %.1f MB of weights per token\n", dir.c_str(),
               info.precision.c_str(), info.layers, info.vocab, msSince(t_load) / 1e3, info.decode_weight_bytes / 1e6);
  const int V = info.vocab;
  if (mode == "front") {
    std::fprintf(stderr, "layers 0..%d for the board that connects to port %d\n", info.last_layer - 1, port);
    m.serveFront("0.0.0.0", port);
  }

  if (mode == "ppl") {
    const Npy w = loadNpyI32(pos_args.at(0));
    const int n = nwin > 0 ? std::min(nwin, w.rows) : w.rows, L = w.cols, lo = from >= 0 ? from : L / 2;
    if (L > o.max_context) throw std::runtime_error("windows longer than the context");
    std::vector<float> lg(size_t(o.prefill_chunk) * V);
    std::vector<double> per, top1;
    double sum = 0;
    for (int k = 0; k < n; ++k) {
      m.reset();
      const int32_t* t = &w.data[size_t(k) * L];
      for (int p0 = 0; p0 < L; p0 += o.prefill_chunk) {
        const int rows = std::min(o.prefill_chunk, L - p0);
        m.feedAll(t + p0, rows, lg.data());
        for (int r = 0; r < rows; ++r) {
          const int p = p0 + r;
          if (p < lo || p >= L - 1) continue;
          const double x = nll(&lg[size_t(r) * V], V, t[p + 1]);
          per.push_back(x);
          top1.push_back(argmax(&lg[size_t(r) * V], V));
          sum += x;
        }
      }
      std::fprintf(stderr, "\rwindow %d/%d  running PPL %.4f", k + 1, n, std::exp(sum / double(per.size())));
    }
    std::printf("\nPPL %.6f over %zu targets\n", std::exp(sum / double(per.size())), per.size());
    printTiming(m);
    if (!out.empty()) saveNpyF64(out, per);
    if (!top1_out.empty()) saveNpyF64(top1_out, top1);
  } else if (mode == "greedy") {
    const std::vector<int32_t> ids = readIds(pos_args.at(0));
    std::vector<int32_t> gen;
    const auto t0 = Clock::now();
    const float* l = nullptr;
    if (decode_only)
      for (int32_t id : ids) l = m.feed(&id, 1);
    else
      l = m.feed(ids.data(), int(ids.size()));
    const double t_prompt = msSince(t0);
    if (!logits_out.empty()) {
      FILE* f = std::fopen(logits_out.c_str(), "wb");
      std::fwrite(l, 4, size_t(V), f);
      std::fclose(f);
    }
    m.resetTiming();
    const std::vector<int32_t> masked = suppress.empty() ? std::vector<int32_t>() : readIds(suppress);
    if (spec) {
      rcdl::llm::SamplingParams sp;  // greedy
      for (int32_t id : masked) sp.logit_bias[id] = -1e4f;
      rcdl::llm::Sampler s(sp);
      int32_t x = s.pick([l](int i) { return l[i]; }, V);
      s.record(x);
      gen.push_back(x);
      while (int(gen.size()) < tokens) {
        int32_t out2[2];
        const int n = m.speculativeStep(x, s, out2);
        for (int i = 0; i < n && int(gen.size()) < tokens; ++i) gen.push_back(out2[i]);
        x = out2[n - 1];
      }
      for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? " " : "", gen[i]);
      std::printf("\n");
      std::fprintf(stderr, "prompt %zu tokens %.1f ms\n", ids.size(), t_prompt);
      printTiming(m);
      return 0;
    }
    std::vector<float> lm(static_cast<size_t>(V));
    for (int i = 0; i < tokens; ++i) {
      if (!masked.empty()) {
        std::copy(l, l + V, lm.begin());
        for (int32_t id : masked) lm[size_t(id)] = -1e30f;
        l = lm.data();
      }
      const int32_t next = argmax(l, V);
      gen.push_back(next);
      if (i + 1 < tokens) l = m.feed(&next, 1);
    }
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? " " : "", gen[i]);
    std::printf("\n");
    std::fprintf(stderr, "prompt %zu tokens %.1f ms\n", ids.size(), t_prompt);
    printTiming(m);
  } else if (mode == "layers") {
    const Npy w = loadNpyI32(pos_args.at(0));
    const std::string prefix = pos_args.at(1);
    const int L = w.cols;
    std::vector<int> pos;
    for (const int32_t p : readIds(pos_list)) pos.push_back(p);
    std::vector<float> keep(pos.size() * size_t(V));
    std::vector<float> lg(size_t(o.prefill_chunk) * V);
    m.captureLayers(true);
    const int32_t* t = w.data.data();
    for (int p0 = 0; p0 < L;) {
      const int rows = decode_only ? 1 : std::min(o.prefill_chunk, L - p0);
      const float* rowp;
      if (rows == 1) {
        rowp = m.feed(t + p0, 1);
        for (size_t j = 0; j < pos.size(); ++j)
          if (pos[j] == p0) std::copy(rowp, rowp + V, keep.begin() + long(j) * V);
      } else {
        m.feedAll(t + p0, rows, lg.data());
        for (size_t j = 0; j < pos.size(); ++j)
          if (pos[j] >= p0 && pos[j] < p0 + rows)
            std::copy(&lg[size_t(pos[j] - p0) * V], &lg[size_t(pos[j] - p0 + 1) * V], keep.begin() + long(j) * V);
      }
      p0 += rows;
    }
    const std::vector<float>& lay = m.layerOutputs();
    FILE* f = std::fopen((prefix + "layers.f32").c_str(), "wb");
    std::fwrite(lay.data(), 4, lay.size(), f);
    std::fclose(f);
    f = std::fopen((prefix + "logits.f32").c_str(), "wb");
    std::fwrite(keep.data(), 4, keep.size(), f);
    std::fclose(f);
    std::printf("%d tokens x %d layers -> %slayers.f32, %zu positions -> %slogits.f32\n", m.capturedTokens(),
                info.layers, prefix.c_str(), pos.size(), prefix.c_str());
    printTiming(m);
  } else if (mode == "mc") {
    std::ifstream f(pos_args.at(0));
    if (!f) throw std::runtime_error("cannot open " + pos_args.at(0));
    std::map<std::string, std::pair<int, int>> acc;  // set -> (correct, count)
    std::FILE* po = out.empty() ? nullptr : std::fopen(out.c_str(), "w");
    int n = 0;
    for (std::string line; std::getline(f, line);) {
      std::istringstream is(line);
      std::string set, colon;
      int answer, opt[4];
      is >> set >> answer >> opt[0] >> opt[1] >> opt[2] >> opt[3] >> colon;
      std::vector<int32_t> ids;
      for (long v; is >> v;) ids.push_back(int32_t(v));
      if (ids.empty()) continue;
      m.reset();
      const float* l = m.feed(ids.data(), int(ids.size()));
      int pred = 0;
      for (int k = 1; k < 4; ++k)
        if (l[opt[k]] > l[opt[pred]]) pred = k;
      auto& a = acc[set];
      a.first += pred == answer;
      ++a.second;
      if (po) std::fprintf(po, "%s %d %d %.5f %.5f %.5f %.5f\n", set.c_str(), answer, pred, l[opt[0]], l[opt[1]],
                           l[opt[2]], l[opt[3]]);
      if (++n % 50 == 0) std::fprintf(stderr, "\r%d items", n);
    }
    if (po) std::fclose(po);
    std::fprintf(stderr, "\n");
    for (const auto& [set, a] : acc)
      std::printf("%s: %d / %d = %.2f%%\n", set.c_str(), a.first, a.second, 100.0 * a.first / a.second);
    printTiming(m);
  } else if (mode == "bench") {
    // A fixed pseudo-text: ids spread over the common part of the vocabulary.
    std::vector<int32_t> p(static_cast<size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) p[size_t(i)] = int32_t(1000 + (i * 7919) % 50000);
    for (int r = 0; r < repeat; ++r) {
      m.reset();
      m.resetTiming();
      const float* l = m.feed(p.data(), prompt_len);
      uint32_t hash = 2166136261u;  // (of the tokens generated: the same on one board and on two)
      if (spec) {
        rcdl::llm::Sampler s{rcdl::llm::SamplingParams()};
        int32_t x = argmax(l, V);
        for (int done = 1; done < tokens;) {
          int32_t out2[2];
          const int n = m.speculativeStep(x, s, out2);
          done += n;
          for (int i = 0; i < n; ++i) hash = (hash ^ uint32_t(out2[i])) * 16777619u;
          x = out2[n - 1];
        }
      } else {
        for (int i = 0; i < tokens; ++i) {
          const int32_t next = argmax(l, V);
          hash = (hash ^ uint32_t(next)) * 16777619u;
          l = m.feed(&next, 1);
        }
      }
      std::printf("run %d: prompt %d, %d tokens, token hash %08x\n", r, prompt_len, tokens, hash);
      printTiming(m);
    }
  } else {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "llm_run: %s\n", e.what());
  return 1;
}
