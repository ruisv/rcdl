// SPDX-License-Identifier: Apache-2.0
//
// baidu/Unlimited-SVG, C++: DeepEncoder (SAM ViT-B with windowed/global attention and
// relative position bias, then CLIP ViT-L/14 over the SAM patch tokens) and the linear
// projector produce 273 image rows; the 12-layer DeepSeek-V2-style MoE text model consumes
// them with a greedy decoder. With vision_npu assets the NPU runs the SAM pre/post graphs,
// full CLIP blocks and projector in float16 (rcdl::Engine); the CPU keeps SAM attention,
// neck and patch extraction. Text prefill can offload its projections and shared/dense
// layers. The CPU fallback uses float32 vision and dequantized prefill weights. Decode
// uses int8 dot products on the CPU.
#include "rcdl/llm/unlimited_svg.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#endif

#include "../npu/cpu_ops.h"
#include "../npu/vexp.h"
#include "json.h"
#include "rcdl/core/status.h"
#include "rcdl/backend/engine.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/model.h"
#include "rcdl/npu/program.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/tokenizer.h"
#include "weights.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(-1, "RCDL unlimited-svg: " + what); }

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

using json::Value;

bool enabled(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::strcmp(v, "0") != 0;
}

bool profiling() {
  static const bool on = enabled("RCDL_UNLIMITED_SVG_PROFILE");
  return on;
}
double nowSec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int fieldInt(const Value& obj, const char* key, int def) {
  const Value* v = obj.find(key);
  if (!v) return def;
  if (v->type != Value::kNumber || v->num != std::floor(v->num) || v->num < 0 || v->num > 1e9)
    fail(std::string("model.json: unlimited_svg.") + key + " must be a non-negative integer");
  return int(v->num);
}
std::string fieldStr(const Value& obj, const char* key, const std::string& def = "") {
  const Value* v = obj.find(key);
  if (!v) {
    if (!def.empty()) return def;
    fail(std::string("model.json: unlimited_svg.") + key + " missing");
  }
  if (v->type != Value::kString || v->str.empty() || v->str.find('\0') != std::string::npos)
    fail(std::string("model.json: unlimited_svg.") + key + " must be a nonempty string");
  return v->str;
}

constexpr int kMaxContext = 32768;
constexpr int kImageRows = 273;

void checkConfig(const Value& m, const Value& u) {
  // Constants are fixed by convert_unlimited_svg. Check them before loading
  // the tokenizer, mapping tensors, creating a thread pool or opening devices.
  auto number = [](const Value& object, const char* key, double expected) {
    const Value* v = object.find(key);
    if (v && (v->type != Value::kNumber || v->num != expected))
      fail(std::string("model.json: unsupported ") + key);
  };
  auto name = [](const Value& object, const char* key, const char* expected) {
    if (fieldStr(object, key, expected) != expected)
      fail(std::string("model.json: unsupported ") + key);
  };
  auto section = [&](const char* key) {
    const Value* v = u.find(key);
    if (v && v->type != Value::kObject) fail(std::string("model.json: expected object ") + key);
    return v;
  };
  name(m, "format", "rcdl-llm");
  name(m, "arch", "unlimited_svg");
  name(m, "precision", "w8");
  number(m, "version", 1);
  number(u, "image_size", 1024);
  if (const Value* t = section("text")) {
    number(*t, "hidden", 1280);
    number(*t, "layers", 12);
    number(*t, "vocab", 129280);
    number(*t, "heads", 10);
    number(*t, "kv_heads", 10);
    number(*t, "head_dim", 128);
    number(*t, "dense_layers", 1);
    number(*t, "dense_intermediate", 6848);
    number(*t, "moe_intermediate", 896);
    number(*t, "n_experts", 64);
    number(*t, "top_k", 6);
    number(*t, "shared_experts", 2);
    number(*t, "shared_intermediate", 1792);
    number(*t, "routed_scaling_factor", 1);
    number(*t, "rms_eps", 1e-6);
    number(*t, "rope_theta", 10000);
    name(*t, "scoring_func", "softmax");
    name(*t, "hidden_act", "silu");
    name(*t, "topk_method", "greedy");
    if (const Value* norm = t->find("norm_topk_prob"); norm && (norm->type != Value::kBool || norm->b))
      fail("model.json: unsupported norm_topk_prob");
  }
  if (const Value* sam = section("sam")) {
    number(*sam, "image_size", 1024);
    number(*sam, "depth", 12);
    number(*sam, "embed_dim", 768);
    number(*sam, "window_size", 14);
    number(*sam, "patch_size", 16);
    number(*sam, "heads", 12);
    if (const Value* indices = sam->find("global_attn_indexes")) {
      if (indices->type != Value::kArray || indices->arr.size() != 4)
        fail("model.json: unsupported global_attn_indexes");
      for (int i = 0; i < 4; ++i)
        if ((*indices)[i].integer() != 2 + i * 3) fail("model.json: unsupported global_attn_indexes");
    }
  }
  if (const Value* clip = section("clip")) {
    number(*clip, "hidden", 1024);
    number(*clip, "layers", 24);
    number(*clip, "heads", 16);
    number(*clip, "intermediate", 4096);
    number(*clip, "layernorm_eps", 1e-5);
    number(*clip, "pre_layernorm_eps", 1e-5);
  }
  if (const Value* proj = section("projector")) {
    name(*proj, "type", "linear");
    number(*proj, "input_dim", 2048);
    number(*proj, "n_embed", 1280);
  }
  const int image = fieldInt(u, "image_token_id", 128815);
  const int bos = fieldInt(u, "bos_id", 0), eos = fieldInt(u, "eos_id", 1);
  if (std::max({image, bos, eos}) >= 129280 || image == bos || image == eos || bos == eos)
    fail("model.json: invalid image, BOS or EOS token id");
}

int generationLimit(size_t tokens, int requested, int context) {
  if (context <= 0 || context > kMaxContext) fail("max_context must be in 1..32768");
  if (requested != -1 && requested <= 0) fail("max_new_tokens must be positive or -1");
  if (tokens >= size_t(context)) fail("prompt leaves no room for generated tokens in this context");
  const int room = context - int(tokens);
  if (requested > room)
    fail("prompt (" + std::to_string(tokens) + ") + max_new_tokens (" + std::to_string(requested) +
         ") exceeds context " + std::to_string(context) + "; raise --ctx-size");
  return requested == -1 ? room : requested;
}

void emitAvailable(const std::string& text, size_t& emitted, bool final,
                   const std::function<void(const std::string&)>& onText) {
  if (!onText || text.size() <= emitted) return;
  // Tokenizer::decode replaces an incomplete byte-level sequence with
  // U+FFFD. Emitting that placeholder would consume three bytes of the
  // real character when the next token supplies the remaining bytes.
  if (!final && text.size() >= 3 && text.compare(text.size() - 3, 3, "\xef\xbf\xbd") == 0) return;
  onText(text.substr(emitted));
  emitted = text.size();
}

float bf16ToF32(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<float> bf16TensorToF32(const Tensor& t) {
  const size_t n = size_t(t.numel());
  const uint16_t* p = t.as<uint16_t>();
  std::vector<float> out(n);
  if (n >= (size_t(1) << 20)) {
    rcdl::npu::cpu::parallelFor(int64_t(n), [&](int64_t b, int64_t e) {
      for (int64_t i = b; i < e; ++i) out[i] = bf16ToF32(p[i]);
    }, 4096);
  } else {
    for (size_t i = 0; i < n; ++i) out[i] = bf16ToF32(p[i]);
  }
  return out;
}

std::vector<float> loadF32(WeightFile& wf, const std::string& name, const std::vector<int64_t>& shape) {
  const Tensor* tp = nullptr;
  try {
    tp = &wf.get(name, "BF16", shape);
  } catch (const Error&) {
    tp = &wf.get(name, "F32", shape);
  }
  if (tp->dtype == "F32") {
    const float* p = tp->as<float>();
    return std::vector<float>(p, p + tp->numel());
  }
  return bf16TensorToF32(*tp);
}

struct Mat {
  int in = 0, out = 0;
  std::vector<float> w;  // [in][out]
  std::vector<float> b;  // [out], optional
};

void transposeToColMajor(const std::vector<float>& raw, int out, int K, std::vector<float>& w) {
  w.resize(size_t(K) * out);
  const int B = 64;
  for (int o0 = 0; o0 < out; o0 += B) {
    const int ob = std::min(B, out - o0);
    for (int p0 = 0; p0 < K; p0 += B) {
      const int pb = std::min(B, K - p0);
      for (int p = 0; p < pb; ++p) {
        float* dst = &w[size_t(p0 + p) * out + o0];
        const int col = p0 + p;
        for (int o = 0; o < ob; ++o) dst[o] = raw[size_t(o0 + o) * K + col];
      }
    }
  }
}

Mat loadMat(WeightFile& wf, const std::string& wname, const std::string& bname, int out, int in,
            bool hasBias = true) {
  const std::vector<float> raw = loadF32(wf, wname, {out, in});
  Mat m;
  m.in = in;
  m.out = out;
  transposeToColMajor(raw, out, in, m.w);
  if (hasBias) m.b = loadF32(wf, bname, {out});
  return m;
}

struct Conv {
  int in = 0, out = 0, k = 0;
  std::vector<float> w;  // [(in*k*k)][out]
};

Conv loadConv(WeightFile& wf, const std::string& name, int out, int in, int k) {
  const std::vector<float> raw = loadF32(wf, name, {out, in, k, k});
  Conv c;
  c.in = in;
  c.out = out;
  c.k = k;
  transposeToColMajor(raw, out, in * k * k, c.w);
  return c;
}

void linearMat(const Mat& m, const float* x, int M, float* y) {
  rcdl::npu::cpu::sgemm(M, m.out, m.in, x, m.in, m.w.data(), m.out, y, m.out, false);
  if (!m.b.empty()) {
    for (int t = 0; t < M; ++t) {
      float* row = y + size_t(t) * m.out;
      for (int j = 0; j < m.out; ++j) row[j] += m.b[j];
    }
  }
}

void layernormRows(const float* x, int M, int C, const float* w, const float* b, float eps, float* y) {
  auto work = [&](int64_t rb, int64_t re) {
    for (int64_t r = rb; r < re; ++r) {
      const float* xr = x + r * C;
      float* yr = y + r * C;
      float mean = 0.f;
      for (int i = 0; i < C; ++i) mean += xr[i];
      mean /= float(C);
      float var = 0.f;
      for (int i = 0; i < C; ++i) {
        const float d = xr[i] - mean;
        var += d * d;
      }
      var /= float(C);
      const float inv = 1.0f / std::sqrt(var + eps);
      for (int i = 0; i < C; ++i) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
  };
  if (M >= 256) {
    rcdl::npu::cpu::parallelFor(M, work, 64);
  } else {
    work(0, M);
  }
}

void rmsnormRows(const float* x, int M, int H, const float* w, float eps, float* y) {
  auto work = [&](int64_t rb, int64_t re) {
    for (int64_t r = rb; r < re; ++r) {
      const float* xr = x + r * H;
      float* yr = y + r * H;
      float ss = 0.f;
      for (int i = 0; i < H; ++i) ss += xr[i] * xr[i];
      const float inv = 1.0f / std::sqrt(ss / float(H) + eps);
      for (int i = 0; i < H; ++i) yr[i] = xr[i] * inv * w[i];
    }
  };
  if (M >= 256) {
    rcdl::npu::cpu::parallelFor(M, work, 64);
  } else {
    work(0, M);
  }
}

std::vector<float> conv2dNhwc(const std::vector<float>& x, int H, int W, const Conv& c, int stride, int pad,
                              int& outH, int& outW) {
  const int k = c.k;
  outH = (H + 2 * pad - k) / stride + 1;
  outW = (W + 2 * pad - k) / stride + 1;
  const int M = outH * outW;
  const int K = c.in * k * k;
  if (k == 1 && stride == 1 && pad == 0) {
    std::vector<float> y(size_t(M) * c.out);
    rcdl::npu::cpu::sgemm(M, c.out, K, x.data(), K, c.w.data(), c.out, y.data(), c.out, false);
    return y;
  }
  std::vector<float> col(size_t(M) * K, 0.0f);
  auto work = [&](int64_t mb, int64_t me) {
    for (int64_t m = mb; m < me; ++m) {
      const int oy = int(m / outW), ox = int(m % outW);
      float* dst = &col[size_t(m) * K];
      for (int kh = 0; kh < k; ++kh) {
        const int iy = oy * stride + kh - pad;
        if (iy < 0 || iy >= H) continue;
        for (int kw = 0; kw < k; ++kw) {
          const int ix = ox * stride + kw - pad;
          if (ix < 0 || ix >= W) continue;
          const float* src = &x[(size_t(iy) * W + ix) * c.in];
          for (int ci = 0; ci < c.in; ++ci)
            dst[ci * k * k + (kh * k + kw)] = src[ci];
        }
      }
    }
  };
  rcdl::npu::cpu::parallelFor(M, work, 64);
  std::vector<float> y(size_t(M) * c.out);
  rcdl::npu::cpu::sgemm(M, c.out, K, col.data(), K, c.w.data(), c.out, y.data(), c.out, false);
  return y;
}

// ---------------------------------------------------------------------------
// DeepEncoder: SAM ViT-B + neck + CLIP ViT-L/14 + linear projector.

struct SamBlock {
  bool global = false;
  int relLen = 27;
  std::vector<float> n1w, n1b, n2w, n2b;
  std::vector<float> relH, relW;
  std::vector<float> qkvBias;  // [2304], for padded window tokens in samWindowAttention()
  Mat qkv, proj, lin1, lin2;
};

struct ClipLayer {
  std::vector<float> n1w, n1b, n2w, n2b;
  Mat qkv, out, fc1, fc2;
};

std::vector<float> buildPatchRows(const RgbImage& img) {
  constexpr int S = 1024, P = 16, G = S / P;
  if (img.width != S || img.height != S || img.rgb.size() != size_t(S) * S * 3)
    fail("prepared image must be 1024x1024 RGB");
  std::vector<float> patchRows(size_t(G * G) * 768);
  for (int y = 0; y < G; ++y) {
    for (int x = 0; x < G; ++x) {
      float* row = &patchRows[(size_t(y) * G + x) * 768];
      for (int c = 0; c < 3; ++c) {
        for (int kh = 0; kh < P; ++kh) {
          const int py = y * P + kh;
          for (int kw = 0; kw < P; ++kw) {
            const int px = x * P + kw;
            const uint8_t v = img.rgb[(size_t(py) * S + px) * 3 + c];
            row[(c * P + kh) * P + kw] = float(v) / 127.5f - 1.0f;
          }
        }
      }
    }
  }
  return patchRows;
}

// Window attention of one SAM block from per-token qkv projections [4096][2304].
// Tokens are partitioned into 5x5 windows of 14x14; the padding of the 64x64 grid to
// 70x70 is zero in normalized-activation space, so its qkv is the projection bias.
std::vector<float> samWindowAttention(const std::vector<float>& qkvTokens, const std::vector<float>& qkvBias,
                                      const SamBlock& B) {
  constexpr int HT = 64, WT = 64, C = 768, NH = 12, D = 64, WS = 14;
  constexpr int T = HT * WT;          // 4096
  constexpr int NW = 5;               // 5x5 windows
  constexpr int WT_T = WS * WS;       // 196 tokens per window
  constexpr int NWIN = NW * NW;       // 25
  constexpr int NTOK = NWIN * WT_T;   // 4900
  if (qkvTokens.size() != size_t(T) * 3 * C) fail("internal: SAM qkv token count");
  if (qkvBias.size() != size_t(3 * C)) fail("internal: SAM qkv bias size");
  std::vector<float> qkv(size_t(NTOK) * (3 * C));
  for (int wr = 0; wr < NW; ++wr) {
    for (int wc = 0; wc < NW; ++wc) {
      const int widx = wr * NW + wc;
      for (int rh = 0; rh < WS; ++rh) {
        const int y = wr * WS + rh;
        for (int rw = 0; rw < WS; ++rw) {
          const int xx = wc * WS + rw;
          float* dst = &qkv[(size_t(widx) * WT_T + rh * WS + rw) * (3 * C)];
          if (y < HT && xx < WT)
            std::memcpy(dst, &qkvTokens[(size_t(y) * WT + xx) * (3 * C)], sizeof(float) * (3 * C));
          else
            std::memcpy(dst, qkvBias.data(), sizeof(float) * (3 * C));
        }
      }
    }
  }
  // All query-to-relative-position dots in one sgemm: [NWIN*NH*196, 64] x [64, 54].
  constexpr int NREL = 2 * (2 * WS - 1);  // 54
  constexpr int NQ = NWIN * NH * WT_T;    // 58800
  std::vector<float> relT(size_t(D) * NREL);
  for (int l = 0; l < 2 * WS - 1; ++l) {
    for (int d = 0; d < D; ++d) {
      relT[size_t(d) * NREL + l] = B.relH[size_t(l) * D + d];
      relT[size_t(d) * NREL + (2 * WS - 1) + l] = B.relW[size_t(l) * D + d];
    }
  }
  std::vector<float> qall(size_t(NQ) * D);
  for (int w = 0; w < NWIN; ++w)
    for (int h = 0; h < NH; ++h)
      for (int t = 0; t < WT_T; ++t)
        std::memcpy(&qall[(size_t(w * NH + h) * WT_T + t) * D],
                    &qkv[(size_t(w) * WT_T + t) * (3 * C) + h * D], sizeof(float) * D);
  std::vector<float> relDot(size_t(NQ) * NREL);
  rcdl::npu::cpu::sgemm(NQ, NREL, D, qall.data(), D, relT.data(), NREL, relDot.data(), NREL, false);

  std::vector<float> mix(size_t(NTOK) * C, 0.0f);
  std::vector<float> qbuf(WT_T * D), kbuf(WT_T * D), vbuf(WT_T * D);
  std::vector<float> kt(D * WT_T);
  std::vector<float> scores(WT_T * WT_T);
  std::vector<float> outw(WT_T * D);
  const float scale = 1.0f / std::sqrt(float(D));
  for (int w = 0; w < NWIN; ++w) {
    const size_t base = size_t(w) * WT_T;
    for (int h = 0; h < NH; ++h) {
      const int off = h * D;
      for (int t = 0; t < WT_T; ++t) {
        const float* row = &qkv[(base + t) * (3 * C)];
        std::memcpy(&qbuf[t * D], row + off, sizeof(float) * D);
        std::memcpy(&kbuf[t * D], row + C + off, sizeof(float) * D);
        std::memcpy(&vbuf[t * D], row + 2 * C + off, sizeof(float) * D);
      }
      for (int t = 0; t < WT_T; ++t)
        for (int d = 0; d < D; ++d) kt[d * WT_T + t] = kbuf[t * D + d];
      rcdl::npu::cpu::sgemm(WT_T, WT_T, D, qbuf.data(), D, kt.data(), WT_T, scores.data(), WT_T, false);
      for (int i = 0; i < WT_T; ++i) {
        const int hq = i / WS, wq = i % WS;
        const float* rd = &relDot[(size_t(w * NH + h) * WT_T + i) * NREL];
        float relh[WS], relw[WS];
        for (int kh = 0; kh < WS; ++kh) relh[kh] = rd[WS - 1 + hq - kh];
        for (int kw = 0; kw < WS; ++kw) relw[kw] = rd[(2 * WS - 1) + WS - 1 + wq - kw];
        float* sr = &scores[i * WT_T];
        for (int kh = 0; kh < WS; ++kh) {
          const float rh = relh[kh];
          float* sub = sr + kh * WS;
          for (int kw = 0; kw < WS; ++kw) sub[kw] = sub[kw] * scale + rh + relw[kw];
        }
        const float mx = rcdl::npu::maxRun(sr, WT_T);
        rcdl::npu::expRun(sr, mx, sr, WT_T);
        float sum = 0.f;
        for (int j = 0; j < WT_T; ++j) sum += sr[j];
        const float inv = 1.0f / sum;
        for (int j = 0; j < WT_T; ++j) sr[j] *= inv;
      }
      rcdl::npu::cpu::sgemm(WT_T, D, WT_T, scores.data(), WT_T, vbuf.data(), D, outw.data(), D, false);
      for (int t = 0; t < WT_T; ++t)
        std::memcpy(&mix[(base + t) * C + off], &outw[t * D], sizeof(float) * D);
    }
  }
  std::vector<float> attn(size_t(T) * C);
  for (int y = 0; y < HT; ++y) {
    for (int xx = 0; xx < WT; ++xx) {
      const int wr = y / WS, wc = xx / WS, rh = y % WS, rw = xx % WS;
      const size_t src = (size_t(wr * NW + wc) * WT_T + rh * WS + rw) * C;
      std::memcpy(&attn[(size_t(y) * WT + xx) * C], &mix[src], sizeof(float) * C);
    }
  }
  return attn;
}

std::vector<float> samGlobalAttention(const std::vector<float>& qkv, const SamBlock& B) {
  constexpr int HT = 64, WT = 64, C = 768, NH = 12, D = 64;
  constexpr int T = HT * WT;  // 4096
  if (qkv.size() != size_t(T) * 3 * C) fail("internal: SAM qkv token count");
  constexpr int NREL = 2 * (2 * HT - 1);  // 254
  std::vector<float> relT(size_t(D) * NREL);
  for (int l = 0; l < 2 * HT - 1; ++l) {
    for (int d = 0; d < D; ++d) {
      relT[size_t(d) * NREL + l] = B.relH[size_t(l) * D + d];
      relT[size_t(d) * NREL + (2 * HT - 1) + l] = B.relW[size_t(l) * D + d];
    }
  }
  std::vector<float> mix(size_t(T) * C, 0.0f);
  std::vector<float> qbuf(size_t(T) * D), kbuf(size_t(T) * D), vbuf(size_t(T) * D);
  std::vector<float> relDot(size_t(T) * NREL);
  std::vector<float> kt(size_t(D) * T);
  std::vector<float> scores(size_t(T) * T);
  std::vector<float> outw(size_t(T) * D);
  const float scale = 1.0f / std::sqrt(float(D));
  for (int h = 0; h < NH; ++h) {
    const int off = h * D;
    for (int t = 0; t < T; ++t) {
      const float* row = &qkv[size_t(t) * (3 * C)];
      std::memcpy(&qbuf[size_t(t) * D], row + off, sizeof(float) * D);
      std::memcpy(&kbuf[size_t(t) * D], row + C + off, sizeof(float) * D);
      std::memcpy(&vbuf[size_t(t) * D], row + 2 * C + off, sizeof(float) * D);
    }
    const int Bsz = 64;
    for (int t0 = 0; t0 < T; t0 += Bsz) {
      const int tb = std::min(Bsz, T - t0);
      for (int d0 = 0; d0 < D; d0 += Bsz) {
        const int db = std::min(Bsz, D - d0);
        for (int d = 0; d < db; ++d) {
          float* dst = &kt[size_t(d0 + d) * T + t0];
          for (int t = 0; t < tb; ++t) dst[t] = kbuf[size_t(t0 + t) * D + (d0 + d)];
        }
      }
    }
    rcdl::npu::cpu::sgemm(T, T, D, qbuf.data(), D, kt.data(), T, scores.data(), T, false);
    rcdl::npu::cpu::sgemm(T, NREL, D, qbuf.data(), D, relT.data(), NREL, relDot.data(), NREL, false);
    rcdl::npu::cpu::parallelFor(T, [&](int64_t rb, int64_t re) {
      for (int64_t i = rb; i < re; ++i) {
        const int hq = int(i / WT), wq = int(i % WT);
        const float* rd = &relDot[size_t(i) * NREL];
        float relh[HT], relw[WT];
        for (int kh = 0; kh < HT; ++kh) relh[kh] = rd[HT - 1 + hq - kh];
        for (int kw = 0; kw < WT; ++kw) relw[kw] = rd[(2 * HT - 1) + WT - 1 + wq - kw];
        float* sr = &scores[size_t(i) * T];
        for (int kh = 0; kh < HT; ++kh) {
          const float rh = relh[kh];
          float* sub = sr + size_t(kh) * WT;
          for (int kw = 0; kw < WT; ++kw) sub[kw] = sub[kw] * scale + rh + relw[kw];
        }
        const float mx = rcdl::npu::maxRun(sr, T);
        rcdl::npu::expRun(sr, mx, sr, T);
        float sum = 0.f;
        for (int j = 0; j < T; ++j) sum += sr[j];
        const float inv = 1.0f / sum;
        for (int j = 0; j < T; ++j) sr[j] *= inv;
      }
    }, 8);
    rcdl::npu::cpu::sgemm(T, D, T, scores.data(), T, vbuf.data(), D, outw.data(), D, false);
    for (int t = 0; t < T; ++t)
      std::memcpy(&mix[size_t(t) * C + off], &outw[size_t(t) * D], sizeof(float) * D);
  }
  return mix;
}

std::vector<float> clipAttention(const std::vector<float>& qkv) {
  constexpr int SCL = 257, CC = 1024, CH = 16, CD = 64;
  if (qkv.size() != size_t(SCL) * 3072) fail("internal: CLIP qkv size");
  std::vector<float> mix(size_t(SCL) * CC);
  std::vector<float> qbuf(SCL * CD), kbuf(SCL * CD), vbuf(SCL * CD);
  std::vector<float> kt(CD * SCL), scores(SCL * SCL), outw(SCL * CD);
  const float clipScale = 1.0f / std::sqrt(float(CD));
  for (int h = 0; h < CH; ++h) {
    const int off = h * CD;
    for (int t = 0; t < SCL; ++t) {
      const float* row = &qkv[size_t(t) * 3072];
      std::memcpy(&qbuf[t * CD], row + off, sizeof(float) * CD);
      std::memcpy(&kbuf[t * CD], row + 1024 + off, sizeof(float) * CD);
      std::memcpy(&vbuf[t * CD], row + 2048 + off, sizeof(float) * CD);
    }
    for (int t = 0; t < SCL; ++t)
      for (int d = 0; d < CD; ++d) kt[d * SCL + t] = kbuf[t * CD + d];
    rcdl::npu::cpu::sgemm(SCL, SCL, CD, qbuf.data(), CD, kt.data(), SCL, scores.data(), SCL, false);
    for (int i = 0; i < SCL; ++i) {
      float* sr = &scores[i * SCL];
      for (int j = 0; j < SCL; ++j) sr[j] *= clipScale;
      const float mx = rcdl::npu::maxRun(sr, SCL);
      rcdl::npu::expRun(sr, mx, sr, SCL);
      float sum = 0.f;
      for (int j = 0; j < SCL; ++j) sum += sr[j];
      const float inv = 1.0f / sum;
      for (int j = 0; j < SCL; ++j) sr[j] *= inv;
    }
    rcdl::npu::cpu::sgemm(SCL, CD, SCL, scores.data(), SCL, vbuf.data(), CD, outw.data(), CD, false);
    for (int t = 0; t < SCL; ++t)
      std::memcpy(&mix[size_t(t) * CC + off], &outw[t * CD], sizeof(float) * CD);
  }
  return mix;
}

std::vector<float> clipEmbed(const std::vector<float>& samTokens, const std::vector<float>& clsEmbed,
                             const std::vector<float>& clipPos, const std::vector<float>& preW,
                             const std::vector<float>& preB) {
  constexpr int SCL = 257, CC = 1024;
  std::vector<float> seq(size_t(SCL) * CC);
  for (int c = 0; c < CC; ++c) seq[c] = clsEmbed[c] + clipPos[c];
  for (int t = 0; t < 256; ++t)
    for (int c = 0; c < CC; ++c)
      seq[size_t(t + 1) * CC + c] = samTokens[size_t(t) * CC + c] + clipPos[size_t(t + 1) * CC + c];
  std::vector<float> out(size_t(SCL) * CC);
  layernormRows(seq.data(), SCL, CC, preW.data(), preB.data(), 1e-5f, out.data());
  return out;
}

void loadNeckWeights(WeightFile& wf, Conv& neck0, std::vector<float>& neck1w, std::vector<float>& neck1b, Conv& neck2,
                     std::vector<float>& neck3w, std::vector<float>& neck3b, Conv& net2, Conv& net3) {
  neck0 = loadConv(wf, "model.sam_model.neck.0.weight", 256, 768, 1);
  neck1w = loadF32(wf, "model.sam_model.neck.1.weight", {256});
  neck1b = loadF32(wf, "model.sam_model.neck.1.bias", {256});
  neck2 = loadConv(wf, "model.sam_model.neck.2.weight", 256, 256, 3);
  neck3w = loadF32(wf, "model.sam_model.neck.3.weight", {256});
  neck3b = loadF32(wf, "model.sam_model.neck.3.bias", {256});
  net2 = loadConv(wf, "model.sam_model.net_2.weight", 512, 256, 3);
  net3 = loadConv(wf, "model.sam_model.net_3.weight", 1024, 512, 3);
}

std::vector<float> samNeckForward(const std::vector<float>& x, const Conv& neck0, const std::vector<float>& neck1w,
                                  const std::vector<float>& neck1b, const Conv& neck2,
                                  const std::vector<float>& neck3w, const std::vector<float>& neck3b,
                                  const Conv& net2, const Conv& net3) {
  int oh = 0, ow = 0;
  std::vector<float> y = conv2dNhwc(x, 64, 64, neck0, 1, 0, oh, ow);
  layernormRows(y.data(), 64 * 64, 256, neck1w.data(), neck1b.data(), 1e-6f, y.data());
  std::vector<float> z = conv2dNhwc(y, 64, 64, neck2, 1, 1, oh, ow);
  layernormRows(z.data(), 64 * 64, 256, neck3w.data(), neck3b.data(), 1e-6f, z.data());
  std::vector<float> g32 = conv2dNhwc(z, 64, 64, net2, 2, 1, oh, ow);
  if (oh != 32 || ow != 32) fail("SAM neck net_2 output grid is not 32x32");
  std::vector<float> tok = conv2dNhwc(g32, 32, 32, net3, 2, 1, oh, ow);
  if (oh != 16 || ow != 16) fail("SAM neck net_3 output grid is not 16x16");
  return tok;
}

std::vector<float> assembleImageRows(const std::vector<float>& proj, const std::vector<float>& imageNewline,
                                     const std::vector<float>& viewSeparator) {
  if (proj.size() != size_t(256) * 1280 || imageNewline.size() != 1280 || viewSeparator.size() != 1280)
    fail("internal: projector output or separator size");
  std::vector<float> rows(size_t(273) * 1280);
  size_t dst = 0;
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 16; ++c) {
      std::memcpy(&rows[dst * 1280], &proj[size_t(r * 16 + c) * 1280], sizeof(float) * 1280);
      ++dst;
    }
    std::memcpy(&rows[dst * 1280], imageNewline.data(), sizeof(float) * 1280);
    ++dst;
  }
  std::memcpy(&rows[dst * 1280], viewSeparator.data(), sizeof(float) * 1280);
  ++dst;
  if (dst != 273) fail("internal: image row count is not 273");
  return rows;
}

struct VisionNet {
  Mat patch;                 // 768 -> 768
  std::vector<float> posEmbed;  // [4096][768]
  std::vector<SamBlock> sam;
  Conv neck0, neck2, net2, net3;
  std::vector<float> neck1w, neck1b, neck3w, neck3b;

  std::vector<float> clsEmbed;   // [1024]
  std::vector<float> clipPos;    // [257][1024]
  std::vector<float> preW, preB; // [1024]
  std::vector<ClipLayer> clip;
  Mat projector;                 // 2048 -> 1280
  std::vector<float> imageNewline, viewSeparator;

  void load(WeightFile& wf);
  void samWindowBlock(std::vector<float>& x, const SamBlock& B) const;
  void samGlobalBlock(std::vector<float>& x, const SamBlock& B) const;
  std::vector<float> forward(const RgbImage& img) const;  // img 1024x1024 RGB -> [273][1280]
};

void VisionNet::load(WeightFile& wf) {
  {
    const std::vector<float> raw = loadF32(wf, "model.sam_model.patch_embed.proj.weight", {768, 3, 16, 16});
    patch.in = 768;
    patch.out = 768;
    transposeToColMajor(raw, 768, 768, patch.w);
    patch.b = loadF32(wf, "model.sam_model.patch_embed.proj.bias", {768});
  }
  posEmbed = loadF32(wf, "model.sam_model.pos_embed", {1, 64, 64, 768});
  sam.resize(12);
  for (int i = 0; i < 12; ++i) {
    SamBlock& B = sam[i];
    B.global = (i == 2 || i == 5 || i == 8 || i == 11);
    B.relLen = B.global ? 127 : 27;
    const std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
    B.n1w = loadF32(wf, p + "norm1.weight", {768});
    B.n1b = loadF32(wf, p + "norm1.bias", {768});
    B.n2w = loadF32(wf, p + "norm2.weight", {768});
    B.n2b = loadF32(wf, p + "norm2.bias", {768});
    B.qkv = loadMat(wf, p + "attn.qkv.weight", p + "attn.qkv.bias", 2304, 768);
    B.qkvBias = B.qkv.b;
    B.proj = loadMat(wf, p + "attn.proj.weight", p + "attn.proj.bias", 768, 768);
    B.relH = loadF32(wf, p + "attn.rel_pos_h", {B.relLen, 64});
    B.relW = loadF32(wf, p + "attn.rel_pos_w", {B.relLen, 64});
    B.lin1 = loadMat(wf, p + "mlp.lin1.weight", p + "mlp.lin1.bias", 3072, 768);
    B.lin2 = loadMat(wf, p + "mlp.lin2.weight", p + "mlp.lin2.bias", 768, 3072);
  }
  loadNeckWeights(wf, neck0, neck1w, neck1b, neck2, neck3w, neck3b, net2, net3);

  clsEmbed = loadF32(wf, "model.vision_model.embeddings.class_embedding", {1024});
  clipPos = loadF32(wf, "model.vision_model.embeddings.position_embedding.weight", {257, 1024});
  preW = loadF32(wf, "model.vision_model.pre_layrnorm.weight", {1024});
  preB = loadF32(wf, "model.vision_model.pre_layrnorm.bias", {1024});
  clip.resize(24);
  for (int i = 0; i < 24; ++i) {
    ClipLayer& L = clip[i];
    const std::string p = "model.vision_model.transformer.layers." + std::to_string(i) + ".";
    L.n1w = loadF32(wf, p + "layer_norm1.weight", {1024});
    L.n1b = loadF32(wf, p + "layer_norm1.bias", {1024});
    L.n2w = loadF32(wf, p + "layer_norm2.weight", {1024});
    L.n2b = loadF32(wf, p + "layer_norm2.bias", {1024});
    L.qkv = loadMat(wf, p + "self_attn.qkv_proj.weight", p + "self_attn.qkv_proj.bias", 3072, 1024);
    L.out = loadMat(wf, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias", 1024, 1024);
    L.fc1 = loadMat(wf, p + "mlp.fc1.weight", p + "mlp.fc1.bias", 4096, 1024);
    L.fc2 = loadMat(wf, p + "mlp.fc2.weight", p + "mlp.fc2.bias", 1024, 4096);
  }
  projector = loadMat(wf, "model.projector.layers.weight", "model.projector.layers.bias", 1280, 2048);
  imageNewline = loadF32(wf, "model.image_newline", {1280});
  viewSeparator = loadF32(wf, "model.view_seperator", {1280});
}

void VisionNet::samWindowBlock(std::vector<float>& x, const SamBlock& B) const {
  constexpr int T = 4096, C = 768;
  std::vector<float> xn(size_t(T) * C);
  layernormRows(x.data(), T, C, B.n1w.data(), B.n1b.data(), 1e-6f, xn.data());
  std::vector<float> qkv(size_t(T) * (3 * C));
  linearMat(B.qkv, xn.data(), T, qkv.data());
  std::vector<float> mix = samWindowAttention(qkv, B.qkvBias, B);
  std::vector<float> proj(size_t(T) * C);
  linearMat(B.proj, mix.data(), T, proj.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

  layernormRows(x.data(), T, C, B.n2w.data(), B.n2b.data(), 1e-6f, xn.data());
  std::vector<float> mid(size_t(T) * 3072);
  linearMat(B.lin1, xn.data(), T, mid.data());
  for (size_t i = 0; i < mid.size(); ++i) {
    const float v = mid[i];
    mid[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
  }
  std::vector<float> mlp(size_t(T) * C);
  linearMat(B.lin2, mid.data(), T, mlp.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += mlp[i];
}

void VisionNet::samGlobalBlock(std::vector<float>& x, const SamBlock& B) const {
  constexpr int T = 4096, C = 768;
  std::vector<float> xn(size_t(T) * C);
  layernormRows(x.data(), T, C, B.n1w.data(), B.n1b.data(), 1e-6f, xn.data());
  std::vector<float> qkv(size_t(T) * (3 * C));
  linearMat(B.qkv, xn.data(), T, qkv.data());
  std::vector<float> mix = samGlobalAttention(qkv, B);
  std::vector<float> proj(size_t(T) * C);
  linearMat(B.proj, mix.data(), T, proj.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

  layernormRows(x.data(), T, C, B.n2w.data(), B.n2b.data(), 1e-6f, xn.data());
  std::vector<float> mid(size_t(T) * 3072);
  linearMat(B.lin1, xn.data(), T, mid.data());
  for (size_t i = 0; i < mid.size(); ++i) {
    const float v = mid[i];
    mid[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
  }
  std::vector<float> mlp(size_t(T) * C);
  linearMat(B.lin2, mid.data(), T, mlp.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += mlp[i];
}

std::vector<float> VisionNet::forward(const RgbImage& img) const {
  const std::vector<float> patchRows = buildPatchRows(img);
  std::vector<float> x(size_t(4096) * 768);
  linearMat(patch, patchRows.data(), 4096, x.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += posEmbed[i];

  for (const SamBlock& B : sam) {
    if (B.global) samGlobalBlock(x, B);
    else samWindowBlock(x, B);
  }

  const std::vector<float> samTokens = samNeckForward(x, neck0, neck1w, neck1b, neck2, neck3w, neck3b, net2, net3);
  constexpr int SCL = 257, CC = 1024;
  std::vector<float> seq = clipEmbed(samTokens, clsEmbed, clipPos, preW, preB);

  std::vector<float> qkv(size_t(SCL) * 3072);
  std::vector<float> tmp(size_t(SCL) * CC);
  std::vector<float> mid(size_t(SCL) * 4096);
  for (const ClipLayer& L : clip) {
    // The CPU path uses the block's pre-norm graph equivalent in float32.
    std::vector<float> xnClip(size_t(SCL) * CC);
    layernormRows(seq.data(), SCL, CC, L.n1w.data(), L.n1b.data(), 1e-5f, xnClip.data());
    linearMat(L.qkv, xnClip.data(), SCL, qkv.data());
    std::vector<float> mix = clipAttention(qkv);
    linearMat(L.out, mix.data(), SCL, tmp.data());
    for (size_t i = 0; i < seq.size(); ++i) seq[i] += tmp[i];

    layernormRows(seq.data(), SCL, CC, L.n2w.data(), L.n2b.data(), 1e-5f, xnClip.data());
    linearMat(L.fc1, xnClip.data(), SCL, mid.data());
    for (float& v : mid) v = v / (1.0f + std::exp(-1.702f * v));  // quick_gelu
    linearMat(L.fc2, mid.data(), SCL, tmp.data());
    for (size_t i = 0; i < seq.size(); ++i) seq[i] += tmp[i];
  }

  std::vector<float> cat(size_t(256) * 2048);
  for (int t = 0; t < 256; ++t) {
    std::memcpy(&cat[size_t(t) * 2048], &seq[size_t(t + 1) * CC], sizeof(float) * CC);
    std::memcpy(&cat[size_t(t) * 2048 + CC], &samTokens[size_t(t) * CC], sizeof(float) * CC);
  }
  std::vector<float> proj(size_t(256) * 1280);
  linearMat(projector, cat.data(), 256, proj.data());
  return assembleImageRows(proj, imageNewline, viewSeparator);
}

// DeepEncoder with the linear/MLP/projector graphs on the RK3588 NPU (compiled by
// rcdl.llm.unlimited_svg_npu export-vision into <model>/vision_npu). The CPU keeps the
// patch extraction, window/global attention with relative position bias, neck and the
// final row assembly.
struct VisionNpu {
  std::vector<std::unique_ptr<Engine>> samPre, samPost, clipBlocks;
  std::unique_ptr<Engine> projEngine;
  Mat patch;
  std::vector<float> posEmbed;
  std::vector<SamBlock> sam;  // relH, relW, qkvBias, global, relLen
  Conv neck0, neck2, net2, net3;
  std::vector<float> neck1w, neck1b, neck3w, neck3b;
  std::vector<float> clsEmbed, clipPos, preW, preB, imageNewline, viewSeparator;

  static std::vector<std::string> manifestList(const Value& parent, const char* key, int expected) {
    const Value* v = parent.find(key);
    if (!v || v->type != Value::kArray || int(v->arr.size()) != expected)
      fail(std::string("vision_npu manifest: bad array ") + key);
    std::vector<std::string> out;
    out.reserve(size_t(expected));
    for (const Value& x : v->arr) {
      if (x.type != Value::kString || x.str.empty()) fail(std::string("vision_npu manifest: bad entry in ") + key);
      out.push_back(x.str);
    }
    return out;
  }

  static std::unique_ptr<Engine> openEngine(const std::string& path, const std::vector<std::vector<int>>& inShapes,
                                            const std::vector<int>& outShape) {
    EngineOptions o;
    o.core = NpuCore::All;
    auto e = std::make_unique<Engine>(path, o);
    if (e->numInputs() != int(inShapes.size()) || e->numOutputs() != 1)
      fail(path + ": unexpected NPU graph input/output count");
    for (size_t i = 0; i < inShapes.size(); ++i) {
      if (e->inputShape(int(i)) != inShapes[i]) fail(path + ": unexpected NPU graph input shape");
      if (e->inputType(int(i)) != TensorType::Float32) fail(path + ": NPU graph input is not float32");
    }
    if (e->outputShape(0) != outShape) fail(path + ": unexpected NPU graph output shape");
    for (size_t i = 0; i < inShapes.size(); ++i) {
      const auto bytes = std::accumulate(inShapes[i].begin(), inShapes[i].end(), sizeof(float),
                                         std::multiplies<size_t>());
      if (e->inputPackedBytes(int(i)) != bytes) fail(path + ": unexpected NPU graph input length");
    }
    return e;
  }

  void load(const std::string& model_dir, const std::string& dirname, WeightFile& wf) {
    const std::string npuDir = model_dir + "/" + dirname;
    const Value mf = json::parse(readFile(npuDir + "/manifest.json"));
    const Value* fmt = mf.find("format");
    if (!fmt || fmt->type != Value::kString || fmt->str != "rcdl-unlimited-svg-vision-npu" ||
        mf.at("version").integer() != 1 || mf.at("precision").string() != "fp16")
      fail(npuDir + "/manifest.json: not a vision NPU manifest");
    const Value* samV = mf.find("sam");
    const Value* clipV = mf.find("clip");
    const Value* projV = mf.find("projector");
    if (!samV || samV->type != Value::kObject || !clipV || clipV->type != Value::kObject || !projV ||
        projV->type != Value::kString)
      fail(npuDir + "/manifest.json: incomplete");
    const std::vector<std::string> samPreFiles = manifestList(*samV, "pre", 12);
    const std::vector<std::string> samPostFiles = manifestList(*samV, "post", 12);
    const std::vector<std::string> clipFiles = manifestList(*clipV, "files", 24);

    samPre.reserve(12);
    samPost.reserve(12);
    clipBlocks.reserve(24);
    for (int i = 0; i < 12; ++i) {
      samPre.push_back(openEngine(npuDir + "/" + samPreFiles[size_t(i)], {{4096, 768}}, {4096, 2304}));
      samPost.push_back(openEngine(npuDir + "/" + samPostFiles[size_t(i)], {{4096, 768}, {4096, 768}}, {4096, 768}));
    }
    for (int i = 0; i < 24; ++i) {
      clipBlocks.push_back(openEngine(npuDir + "/" + clipFiles[size_t(i)], {{1, 257, 1024}}, {1, 257, 1024}));
    }
    projEngine = openEngine(npuDir + "/" + projV->str, {{256, 2048}}, {256, 1280});

    const std::vector<float> rawPatch = loadF32(wf, "model.sam_model.patch_embed.proj.weight", {768, 3, 16, 16});
    patch.in = 768;
    patch.out = 768;
    transposeToColMajor(rawPatch, 768, 768, patch.w);
    patch.b = loadF32(wf, "model.sam_model.patch_embed.proj.bias", {768});
    posEmbed = loadF32(wf, "model.sam_model.pos_embed", {1, 64, 64, 768});
    sam.resize(12);
    for (int i = 0; i < 12; ++i) {
      SamBlock& B = sam[i];
      B.global = (i == 2 || i == 5 || i == 8 || i == 11);
      B.relLen = B.global ? 127 : 27;
      const std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
      B.relH = loadF32(wf, p + "attn.rel_pos_h", {B.relLen, 64});
      B.relW = loadF32(wf, p + "attn.rel_pos_w", {B.relLen, 64});
      B.qkvBias = loadF32(wf, p + "attn.qkv.bias", {2304});
    }
    loadNeckWeights(wf, neck0, neck1w, neck1b, neck2, neck3w, neck3b, net2, net3);
    clsEmbed = loadF32(wf, "model.vision_model.embeddings.class_embedding", {1024});
    clipPos = loadF32(wf, "model.vision_model.embeddings.position_embedding.weight", {257, 1024});
    preW = loadF32(wf, "model.vision_model.pre_layrnorm.weight", {1024});
    preB = loadF32(wf, "model.vision_model.pre_layrnorm.bias", {1024});
    imageNewline = loadF32(wf, "model.image_newline", {1280});
    viewSeparator = loadF32(wf, "model.view_seperator", {1280});
  }

  std::vector<float> run(Engine& e, const float* const* inputs, int nInputs) const {
    if (e.numInputs() != nInputs || e.numOutputs() != 1) fail("internal: NPU graph signature changed");
    for (int i = 0; i < nInputs; ++i) e.setInput(i, inputs[i], e.inputPackedBytes(i));
    e.infer();
    return e.outputAsFloat(0);
  }

  std::vector<float> forward(const RgbImage& img) const {
    const bool pf = profiling();
    const double t0 = pf ? nowSec() : 0.0;
    const std::vector<float> patchRows = buildPatchRows(img);
    std::vector<float> x(size_t(4096) * 768);
    linearMat(patch, patchRows.data(), 4096, x.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += posEmbed[i];
    const double t1 = pf ? nowSec() : 0.0;
    double tPre = 0, tPost = 0, tAttn = 0, tWin = 0, tGlob = 0;

    std::vector<float> qkv, mix, xNext;
    for (int i = 0; i < 12; ++i) {
      const double a0 = pf ? nowSec() : 0.0;
      const float* preIn[1] = {x.data()};
      qkv = run(*samPre[size_t(i)], preIn, 1);
      const double a1 = pf ? nowSec() : 0.0;
      if (qkv.size() != size_t(4096) * 2304) fail("internal: SAM pre output size");
      if (sam[size_t(i)].global) mix = samGlobalAttention(qkv, sam[size_t(i)]);
      else mix = samWindowAttention(qkv, sam[size_t(i)].qkvBias, sam[size_t(i)]);
      const double a2 = pf ? nowSec() : 0.0;
      const float* postIn[2] = {x.data(), mix.data()};
      auto& post = *samPost[size_t(i)];
      for (int k = 0; k < 2; ++k) post.setInput(k, postIn[k], post.inputPackedBytes(k));
      post.infer();
      xNext = post.outputAsFloat(0);
      const double a3 = pf ? nowSec() : 0.0;
      if (pf) {
        tPre += a1 - a0;
        tAttn += a2 - a1;
        if (sam[size_t(i)].global) tGlob += a2 - a1;
        else tWin += a2 - a1;
        tPost += a3 - a2;
      }
      if (xNext.size() != size_t(4096) * 768) fail("internal: SAM post output size");
      x.swap(xNext);
    }
    const double t2 = pf ? nowSec() : 0.0;

    const std::vector<float> samTokens = samNeckForward(x, neck0, neck1w, neck1b, neck2, neck3w, neck3b, net2, net3);
    std::vector<float> seq = clipEmbed(samTokens, clsEmbed, clipPos, preW, preB);
    const double t3 = pf ? nowSec() : 0.0;
    std::vector<float> seqNext;
    for (int i = 0; i < 24; ++i) {
      const float* in[1] = {seq.data()};
      seqNext = run(*clipBlocks[size_t(i)], in, 1);
      if (seqNext.size() != size_t(257) * 1024) fail("internal: CLIP block output size");
      seq.swap(seqNext);
    }
    const double t4 = pf ? nowSec() : 0.0;

    std::vector<float> cat(size_t(256) * 2048);
    for (int t = 0; t < 256; ++t) {
      std::memcpy(&cat[size_t(t) * 2048], &seq[size_t(t + 1) * 1024], sizeof(float) * 1024);
      std::memcpy(&cat[size_t(t) * 2048 + 1024], &samTokens[size_t(t) * 1024], sizeof(float) * 1024);
    }
    const float* pin[1] = {cat.data()};
    std::vector<float> proj = run(*projEngine, pin, 1);
    if (proj.size() != size_t(256) * 1280) fail("internal: projector output size");
    std::vector<float> out = assembleImageRows(proj, imageNewline, viewSeparator);
    if (pf)
      std::fprintf(stderr,
                   "[unlimited-svg] vision npu: patch %.2f sam pre %.2f post %.2f attn %.2f (win %.2f glob %.2f) "
                   "neck %.2f clip %.2f proj %.2f\n",
                   t1 - t0, tPre, tPost, tAttn, tWin, tGlob, t3 - t2, t4 - t3, nowSec() - t4);
    return out;
  }
};

// Text prefill NPU graphs: static token-wise qkv/o projections (12 layers), shared experts
// (11 layers) and the dense first-layer MLP, compiled for 276-token chunks. The CPU keeps
// routing, routed experts, RoPE/attention/KV cache, norms, decode and lm_head.
struct TextNpu {
  static constexpr int M = 276;
  std::unique_ptr<rcdl::npu::Device> device;
  std::vector<std::unique_ptr<rcdl::npu::Model>> qkv, o, shared;
  std::unique_ptr<rcdl::npu::Model> dense;

  static std::unique_ptr<rcdl::npu::Model> openModel(const rcdl::npu::Device& dev, const std::string& path,
                                                     const std::vector<int64_t>& inShape,
                                                     const std::vector<int64_t>& outShape) {
    auto m = std::make_unique<rcdl::npu::Model>(dev, path, rcdl::npu::kAllCores);
    if (m->inputCount() != 1 || m->outputCount() != 1) fail(path + ": unexpected NPU graph signature");
    if (m->inputInfo(0).shape != inShape) fail(path + ": unexpected NPU graph input shape");
    if (m->inputInfo(0).u8) fail(path + ": NPU graph input is not float32");
    if (m->outputInfo(0).shape != outShape) fail(path + ": unexpected NPU graph output shape");
    return m;
  }

  void load(const std::string& model_dir, const std::string& dirname) {
    const std::string npuDir = model_dir + "/" + dirname;
    const Value mf = json::parse(readFile(npuDir + "/manifest.json"));
    const Value* fmt = mf.find("format");
    if (!fmt || fmt->type != Value::kString || fmt->str != "rcdl-unlimited-svg-text-npu" ||
        mf.at("version").integer() != 1 || mf.at("precision").string() != "fp16")
      fail(npuDir + "/manifest.json: not a text NPU manifest");
    const Value* pt = mf.find("prefill_tokens");
    if (!pt || pt->type != Value::kNumber || pt->num != M)
      fail(npuDir + "/manifest.json: unsupported prefill_tokens");
    const Value* denseV = mf.find("dense");
    if (!denseV || denseV->type != Value::kString) fail(npuDir + "/manifest.json: missing dense");
    const std::vector<std::string> qkvFiles = VisionNpu::manifestList(mf, "attn_qkv", 12);
    const std::vector<std::string> oFiles = VisionNpu::manifestList(mf, "attn_o", 12);
    const std::vector<std::string> sharedFiles = VisionNpu::manifestList(mf, "shared", 11);
    // The vision graphs use most of address space 0; put the text prefill graphs in
    // address space 1 (the driver keeps up to 16, 4 GB each).
    device = std::make_unique<rcdl::npu::Device>(rcdl::npu::Device::open("", 1));
    qkv.reserve(12);
    o.reserve(12);
    shared.reserve(11);
    for (int i = 0; i < 12; ++i) {
      qkv.push_back(openModel(*device, npuDir + "/" + qkvFiles[size_t(i)], {M, 1280}, {M, 3840}));
      o.push_back(openModel(*device, npuDir + "/" + oFiles[size_t(i)], {M, 1280}, {M, 1280}));
    }
    for (int i = 0; i < 11; ++i)
      shared.push_back(openModel(*device, npuDir + "/" + sharedFiles[size_t(i)], {M, 1280}, {M, 1280}));
    dense = openModel(*device, npuDir + "/" + denseV->str, {M, 1280}, {M, 1280});
  }

  std::vector<float> runTokens(const rcdl::npu::Model& cm, const float* x, int T, int inDim, int outDim) const {
    rcdl::npu::Model& m = const_cast<rcdl::npu::Model&>(cm);
    std::vector<float> out(size_t(T) * outDim);
    std::vector<float> inbuf(size_t(M) * inDim);
    for (int t0 = 0; t0 < T; t0 += M) {
      const int n = std::min(M, T - t0);
      std::memcpy(inbuf.data(), x + size_t(t0) * inDim, sizeof(float) * size_t(n) * inDim);
      if (n < M) std::memset(inbuf.data() + size_t(n) * inDim, 0, sizeof(float) * size_t(M - n) * inDim);
      m.setInput(0, inbuf.data(), sizeof(float) * size_t(M) * inDim);
      m.run();
      const float* y = m.outputData(0);
      if (!y) fail("internal: text NPU output missing");
      std::memcpy(out.data() + size_t(t0) * outDim, y, sizeof(float) * size_t(n) * outDim);
    }
    return out;
  }
  std::vector<float> runQkv(int layer, const float* x, int T) const {
    return runTokens(*qkv[size_t(layer)], x, T, 1280, 3840);
  }
  std::vector<float> runO(int layer, const float* x, int T) const {
    return runTokens(*o[size_t(layer)], x, T, 1280, 1280);
  }
  std::vector<float> runShared(int layer, const float* x, int T) const {
    return runTokens(*shared[size_t(layer - 1)], x, T, 1280, 1280);
  }
  std::vector<float> runDense(const float* x, int T) const {
    return runTokens(*dense, x, T, 1280, 1280);
  }
};

RgbImage prepareImage(const std::string& path, int S) {
  RgbImage im = loadImage(path);
  if (im.width <= 0 || im.height <= 0) fail(path + ": empty image");
  int nw = im.width, nh = im.height;
  if (im.width > im.height) {
    nh = int(std::nearbyint(double(im.height) / double(im.width) * S));
    nw = S;
  } else if (im.width < im.height) {
    nw = int(std::nearbyint(double(im.width) / double(im.height) * S));
    nh = S;
  } else {
    nw = nh = S;
  }
  nh = std::max(1, nh);
  nw = std::max(1, nw);
  RgbImage res = resizeBicubic(im, nh, nw);
  if (nw == S && nh == S) return res;
  RgbImage canvas;
  canvas.width = S;
  canvas.height = S;
  canvas.rgb.assign(size_t(S) * S * 3, 127);
  int xoff = 0, yoff = 0;
  if (nw != S) xoff = int(std::nearbyint((S - nw) * 0.5));
  else yoff = int(std::nearbyint((S - nh) * 0.5));
  for (int y = 0; y < nh; ++y) {
    const uint8_t* src = &res.rgb[size_t(y) * nw * 3];
    uint8_t* dst = &canvas.rgb[(size_t(y + yoff) * S + xoff) * 3];
    std::memcpy(dst, src, size_t(nw) * 3);
  }
  return canvas;
}

// ---------------------------------------------------------------------------
// Text model: DeepSeek-V2-style MoE with int8 per-output-channel weights.

struct QMat {
  int out = 0, in = 0;
  const int8_t* w = nullptr;    // [out][in]
  const float* scale = nullptr; // [out]
};

QMat qmat(WeightFile& wf, const std::string& name, int out, int in, int experts = 1) {
  std::vector<int64_t> shape;
  if (experts != 1) shape.push_back(experts);
  shape.push_back(out);
  const Tensor& st = wf.get(name + ".scale", "F32", shape);
  shape.push_back(in);
  const Tensor& wt = wf.get(name, "I8", shape);
  QMat m;
  m.out = experts * out;
  m.in = in;
  m.w = wt.as<int8_t>();
  m.scale = st.as<float>();
  if (!std::all_of(m.scale, m.scale + m.out, [](float s) { return std::isfinite(s) && s > 0; }))
    fail(name + ": expected positive finite quantization scales");
  return m;
}

QMat sliceQMat(const QMat& m, int row0, int rows) {
  QMat s;
  s.out = rows;
  s.in = m.in;
  s.w = m.w + size_t(row0) * m.in;
  s.scale = m.scale + row0;
  return s;
}

#if defined(__aarch64__)
__attribute__((target("arch=armv8.2-a+dotprod"))) float dotI8Dot(const int8_t* w, const int8_t* x, int K) {
  int32x4_t acc = vdupq_n_s32(0);
  int k = 0;
  for (; k + 16 <= K; k += 16)
    acc = vdotq_s32(acc, vld1q_s8(w + k), vld1q_s8(x + k));
  int32_t s = vaddvq_s32(acc);
  for (; k < K; ++k) s += int32_t(w[k]) * int32_t(x[k]);
  return float(s);
}
#endif
float dotI8Scalar(const int8_t* w, const int8_t* x, int K) {
  int32_t s = 0;
  for (int k = 0; k < K; ++k) s += int32_t(w[k]) * int32_t(x[k]);
  return float(s);
}

bool cpuHasDotprod() {
#if defined(__aarch64__) && defined(__linux__)
  static const bool yes = (getauxval(AT_HWCAP) & (1ul << 20)) != 0;  // HWCAP_ASIMDDP
  return yes;
#else
  return false;
#endif
}

struct TextLayerW {
  const float* inNorm = nullptr;
  const float* postNorm = nullptr;
  QMat q, k, v, o;
  bool moe = false;
  QMat denseGate, denseUp, denseDown;
  std::vector<float> router;  // [64][H] f32
  QMat expertsGate, expertsUp, expertsDown;
  QMat sharedGate, sharedUp, sharedDown;
};

struct TextWeights {
  int H = 1280, V = 129280, L = 12, NH = 10, NKV = 10, HD = 128;
  int denseInter = 6848, moeInter = 896, nExperts = 64, topK = 6, sharedInter = 1792;
  float eps = 1e-6f;
  const uint16_t* embed = nullptr;  // [V][H] BF16
  QMat lmHead;
  const float* finalNorm = nullptr;
  std::vector<TextLayerW> layers;

  void load(WeightFile& wf) {
    const Tensor& et = wf.get("embed", "BF16", {V, H});
    embed = et.as<uint16_t>();
    lmHead = qmat(wf, "lm_head", V, H);
    finalNorm = wf.get("norm", "F32", {H}).as<float>();
    layers.resize(L);
    for (int i = 0; i < L; ++i) {
      TextLayerW& t = layers[i];
      const std::string p = "layers." + std::to_string(i) + ".";
      t.inNorm = wf.get(p + "in_norm", "F32", {H}).as<float>();
      t.postNorm = wf.get(p + "post_norm", "F32", {H}).as<float>();
      t.q = qmat(wf, p + "attn.q", H, H);
      t.k = qmat(wf, p + "attn.k", H, H);
      t.v = qmat(wf, p + "attn.v", H, H);
      t.o = qmat(wf, p + "attn.o", H, H);
      t.moe = i >= 1;
      if (!t.moe) {
        t.denseGate = qmat(wf, p + "dense.gate", denseInter, H);
        t.denseUp = qmat(wf, p + "dense.up", denseInter, H);
        t.denseDown = qmat(wf, p + "dense.down", H, denseInter);
      } else {
        const Tensor& rt = wf.get(p + "router", "BF16", {nExperts, H});
        t.router = bf16TensorToF32(rt);
        t.expertsGate = qmat(wf, p + "experts.gate", moeInter, H, nExperts);
        t.expertsUp = qmat(wf, p + "experts.up", moeInter, H, nExperts);
        t.expertsDown = qmat(wf, p + "experts.down", H, moeInter, nExperts);
        t.sharedGate = qmat(wf, p + "shared.gate", sharedInter, H);
        t.sharedUp = qmat(wf, p + "shared.up", sharedInter, H);
        t.sharedDown = qmat(wf, p + "shared.down", H, sharedInter);
      }
    }
  }
};

}  // namespace

struct UnlimitedSvgGenerator::Impl {
  std::string dir;
  Tokenizer tok;
  std::unique_ptr<WeightFile> textWf, visionWf;
  VisionNet vision;
  std::unique_ptr<VisionNpu> visionNpu;
  std::unique_ptr<TextNpu> textNpu;
  TextWeights tw;
  int threads = 4;
  int imageSize = 1024, imageTokenId = 128815, bosId = 0, eosId = 1;
  bool dot = false;
  mutable std::vector<std::vector<float>> kcache, vcache;

  Impl(Tokenizer&& t, std::unique_ptr<WeightFile> twf, std::unique_ptr<WeightFile> vwf)
      : tok(std::move(t)), textWf(std::move(twf)), visionWf(std::move(vwf)) {}

  void gemv(const QMat& M, const float* x, float* y, int8_t* xq, float* xs) const {
    *xs = quantize(x, M.in, xq);
    const int out = M.out;
    const int in = M.in;
    const int64_t chunk = std::max<int64_t>(16, int64_t(out) / (std::max(1, threads) * 4));
#if defined(__aarch64__)
    const bool dotp = dot;
#endif
    rcdl::npu::cpu::parallelFor(out, [&](int64_t rb, int64_t re) {
      for (int64_t r = rb; r < re; ++r) {
        const int8_t* wr = M.w + size_t(r) * in;
        float s;
#if defined(__aarch64__)
        if (dotp) s = dotI8Dot(wr, xq, in);
        else s = dotI8Scalar(wr, xq, in);
#else
        s = dotI8Scalar(wr, xq, in);
#endif
        y[r] = s * M.scale[r] * (*xs);
      }
    }, chunk);
  }
  void gemv(const QMat& M, const float* x, float* y) const {
    // Thread-local scratch is not needed: quantize() is cheap and the decode path is sequential.
    std::vector<int8_t> xq(size_t(M.in));
    float xs = 0.f;
    gemv(M, x, y, xq.data(), &xs);
  }
  void gemvQ(const QMat& M, const int8_t* xq, float xs, float* y) const {
    const int out = M.out;
    const int in = M.in;
    const int64_t chunk = std::max<int64_t>(16, int64_t(out) / (std::max(1, threads) * 4));
#if defined(__aarch64__)
    const bool dotp = dot;
#endif
    rcdl::npu::cpu::parallelFor(out, [&](int64_t rb, int64_t re) {
      for (int64_t r = rb; r < re; ++r) {
        const int8_t* wr = M.w + size_t(r) * in;
        float s;
#if defined(__aarch64__)
        if (dotp) s = dotI8Dot(wr, xq, in);
        else s = dotI8Scalar(wr, xq, in);
#else
        s = dotI8Scalar(wr, xq, in);
#endif
        y[r] = s * M.scale[r] * xs;
      }
    }, chunk);
  }
  static float quantize(const float* x, int K, int8_t* q) {
    float mx = 0.f;
    for (int i = 0; i < K; ++i) {
      const float a = std::fabs(x[i]);
      if (!std::isfinite(a)) fail("non-finite text activation");
      if (a > mx) mx = a;
    }
    const float scale = mx > 0.f ? std::max(mx / 127.0f, std::numeric_limits<float>::min()) : 1.0f;
    const float inv = 1.0f / scale;
    for (int i = 0; i < K; ++i) {
      float v = std::nearbyint(x[i] * inv);
      if (v > 127.f) v = 127.f;
      else if (v < -127.f) v = -127.f;
      q[i] = int8_t(v);
    }
    return scale;
  }

  void dequantTransposeRows(const QMat& M, int row0, int rows, std::vector<float>& wbuf) const {
    const int in = M.in;
    wbuf.resize(size_t(in) * rows);
    const int B = 64;
    const int cblocks = (in + B - 1) / B;
    auto work = [&](int64_t cb0, int64_t cb1) {
      for (int cbi = int(cb0); cbi < int(cb1); ++cbi) {
        const int c0 = cbi * B;
        const int cb = std::min(B, in - c0);
        for (int r0 = 0; r0 < rows; r0 += B) {
          const int rb = std::min(B, rows - r0);
          for (int c = 0; c < cb; ++c) {
            float* dst = &wbuf[size_t(c0 + c) * rows + r0];
            const int col = c0 + c;
            for (int r = 0; r < rb; ++r) {
              const int row = row0 + r0 + r;
              dst[r] = float(M.w[size_t(row) * in + col]) * M.scale[row];
            }
          }
        }
      }
    };
    if (cblocks >= 2) {
      rcdl::npu::cpu::parallelFor(cblocks, work, 1);
    } else {
      work(0, cblocks);
    }
  }

  void linearPrefillRows(const QMat& M, int row0, int rows, const float* x, int T, float* y,
                         std::vector<float>& wbuf) const {
    dequantTransposeRows(M, row0, rows, wbuf);
    rcdl::npu::cpu::sgemm(T, rows, M.in, x, M.in, wbuf.data(), rows, y, rows, false);
  }
  void linearPrefill(const QMat& M, const float* x, int T, float* y, std::vector<float>& wbuf) const {
    linearPrefillRows(M, 0, M.out, x, T, y, wbuf);
  }

  void embedRow(int id, float* out) const {
    if (id < 0 || id >= tw.V) fail("token id out of range: " + std::to_string(id));
    const uint16_t* row = tw.embed + size_t(id) * tw.H;
    for (int i = 0; i < tw.H; ++i) out[i] = bf16ToF32(row[i]);
  }

  std::vector<float> invFreq;
  void initRope() {
    invFreq.resize(tw.HD / 2);
    for (int j = 0; j < tw.HD / 2; ++j)
      invFreq[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(tw.HD));
  }
  void applyRopeToken(float* q, float* k, int pos) const {
    for (int j = 0; j < tw.HD / 2; ++j) {
      const float ang = float(pos) * invFreq[j];
      const float c = std::cos(ang), s = std::sin(ang);
      for (int h = 0; h < tw.NH; ++h) {
        float* qh = q + h * tw.HD;
        const float a = qh[j], b = qh[j + tw.HD / 2];
        qh[j] = a * c - b * s;
        qh[j + tw.HD / 2] = b * c + a * s;
      }
      for (int h = 0; h < tw.NKV; ++h) {
        float* kh = k + h * tw.HD;
        const float a = kh[j], b = kh[j + tw.HD / 2];
        kh[j] = a * c - b * s;
        kh[j + tw.HD / 2] = b * c + a * s;
      }
    }
  }
  void applyRopeRows(float* q, float* k, int T, int pos0) const {
    for (int t = 0; t < T; ++t) {
      const int pos = pos0 + t;
      applyRopeToken(q + size_t(t) * tw.H, k + size_t(t) * tw.H, pos);
    }
  }

  static std::vector<int> tokenizePrompt(const Tokenizer& tok, const std::string& prompt,
                                         int bosId, int imageTokenId, int* imageStartOut) {
    std::string full = prompt;
    const std::string marker = "<image>";
    if (full.find(marker) == std::string::npos) full = marker + " " + full;
    const size_t pos = full.find(marker);
    if (full.find(marker, pos + marker.size()) != std::string::npos)
      fail("prompt must contain exactly one <image> marker");
    const std::string before = full.substr(0, pos);
    const std::string after = full.substr(pos + marker.size());
    std::vector<int> ids;
    ids.push_back(bosId);
    if (!before.empty()) {
      const std::vector<int> b = tok.encode(before);
      ids.insert(ids.end(), b.begin(), b.end());
    }
    if (ids.size() > kMaxContext - kImageRows) fail("prompt exceeds model context");
    *imageStartOut = int(ids.size());
    ids.insert(ids.end(), kImageRows, imageTokenId);
    if (!after.empty()) {
      const std::vector<int> a = tok.encode(after);
      ids.insert(ids.end(), a.begin(), a.end());
    }
    return ids;
  }

  // Block the query rows, retaining the dot-product and reduction order
  // within every row. A 32768-token prompt would otherwise need a 4 GiB
  // score matrix, on top of the weights, KV cache and layer activations.
  static void causalHead(const float* q, const float* kt, const float* v, int T, int D,
                         float* out, std::vector<float>& scores) {
    constexpr int kBlock = 512;
    scores.resize(size_t(std::min(T, kBlock)) * T);
    const float scale = 1.0f / std::sqrt(float(D));
    for (int first = 0; first < T; first += kBlock) {
      const int rows = std::min(T - first, kBlock);
      rcdl::npu::cpu::sgemm(rows, T, D, q + size_t(first) * D, D, kt, T, scores.data(), T, false);
      for (int i = 0; i < rows; ++i) {
        float* sr = scores.data() + size_t(i) * T;
        for (int j = 0; j < T; ++j) sr[j] = (j <= first + i) ? sr[j] * scale : -1e30f;
        const float mx = rcdl::npu::maxRun(sr, T);
        rcdl::npu::expRun(sr, mx, sr, T);
        float sum = 0.f;
        for (int j = 0; j < T; ++j) sum += sr[j];
        const float inv = 1.0f / sum;
        for (int j = 0; j < T; ++j) sr[j] *= inv;
      }
      rcdl::npu::cpu::sgemm(rows, D, T, scores.data(), T, v, D, out + size_t(first) * D, D, false);
    }
  }

  // Attention over one prompt (T tokens) for one layer from precomputed q/k/v; fills KV
  // cache rows [0,T) and returns mix [T][H].
  std::vector<float> attentionWithKV(int layer, std::vector<float>& q, std::vector<float>& k,
                                     std::vector<float>& v, int T) const {
    const int H = tw.H, NH = tw.NH, D = tw.HD;
    applyRopeRows(q.data(), k.data(), T, 0);
    std::memcpy(kcache[layer].data(), k.data(), sizeof(float) * k.size());
    std::memcpy(vcache[layer].data(), v.data(), sizeof(float) * v.size());

    std::vector<float> mix(size_t(T) * H, 0.0f);
    std::vector<float> qh(size_t(T) * D), kh(size_t(T) * D), vh(size_t(T) * D);
    std::vector<float> kt(size_t(D) * T), scores, outw(size_t(T) * D);
    for (int h = 0; h < NH; ++h) {
      for (int t = 0; t < T; ++t) {
        std::memcpy(&qh[size_t(t) * D], &q[size_t(t) * H + h * D], sizeof(float) * D);
        std::memcpy(&kh[size_t(t) * D], &k[size_t(t) * H + h * D], sizeof(float) * D);
        std::memcpy(&vh[size_t(t) * D], &v[size_t(t) * H + h * D], sizeof(float) * D);
      }
      for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) kt[size_t(d) * T + t] = kh[size_t(t) * D + d];
      causalHead(qh.data(), kt.data(), vh.data(), T, D, outw.data(), scores);
      for (int t = 0; t < T; ++t)
        std::memcpy(&mix[size_t(t) * H + h * D], &outw[size_t(t) * D], sizeof(float) * D);
    }
    return mix;
  }

  std::vector<float> attentionPrefill(const TextLayerW& L, int layer, const float* xn, int T,
                                      std::vector<float>& wbuf) const {
    const int H = tw.H;
    std::vector<float> q(size_t(T) * H), k(size_t(T) * H), v(size_t(T) * H);
    linearPrefill(L.q, xn, T, q.data(), wbuf);
    linearPrefill(L.k, xn, T, k.data(), wbuf);
    linearPrefill(L.v, xn, T, v.data(), wbuf);
    return attentionWithKV(layer, q, k, v, T);
  }

  void densePrefill(const TextLayerW& L, const float* xn, int T, float* y, std::vector<float>& wbuf) const {
    std::vector<float> gate(size_t(T) * tw.denseInter), up(size_t(T) * tw.denseInter);
    linearPrefill(L.denseGate, xn, T, gate.data(), wbuf);
    linearPrefill(L.denseUp, xn, T, up.data(), wbuf);
    for (size_t i = 0; i < gate.size(); ++i) {
      const float g = gate[i];
      gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
    linearPrefill(L.denseDown, gate.data(), T, y, wbuf);
  }

  void moeRouter(const TextLayerW& L, const float* x, int pos, int* expertIdx, float* expertW) const {
    const int H = tw.H, E = tw.nExperts;
    float logits[64];
    float mx = -INFINITY;
    for (int e = 0; e < E; ++e) {
      const float* rw = &L.router[size_t(e) * H];
      float s = 0.f;
      for (int k = 0; k < H; ++k) s += x[pos * H + k] * rw[k];
      if (!std::isfinite(s)) fail("non-finite MoE router score");
      logits[e] = s;
      if (s > mx) mx = s;
    }
    float sum = 0.f;
    for (int e = 0; e < E; ++e) {
      logits[e] = std::exp(logits[e] - mx);
      sum += logits[e];
    }
    const float inv = 1.0f / sum;
    for (int e = 0; e < E; ++e) logits[e] *= inv;
    int ids[64];
    std::iota(ids, ids + E, 0);
    std::partial_sort(ids, ids + tw.topK, ids + E, [&](int a, int b) {
      if (logits[a] != logits[b]) return logits[a] > logits[b];
      return a < b;
    });
    for (int k = 0; k < tw.topK; ++k) {
      expertIdx[k] = ids[k];
      expertW[k] = logits[ids[k]];
    }
  }

  void moePrefill(const TextLayerW& L, const float* xn, int T, float* y, std::vector<float>& wbuf,
                  const float* sharedOut = nullptr) const {
    const int H = tw.H, MI = tw.moeInter, SI = tw.sharedInter;
    std::vector<std::vector<std::pair<int, float>>> byExpert(tw.nExperts);
    for (int t = 0; t < T; ++t) {
      int idx[6];
      float w[6];
      moeRouter(L, xn, t, idx, w);
      for (int k = 0; k < 6; ++k) {
        byExpert[idx[k]].push_back({t, w[k]});
      }
    }
    std::fill(y, y + size_t(T) * H, 0.0f);
    for (int e = 0; e < tw.nExperts; ++e) {
      const auto& list = byExpert[e];
      if (list.empty()) continue;
      const int n = int(list.size());
      std::vector<float> xe(size_t(n) * H), outE(size_t(n) * H);
      for (int k = 0; k < n; ++k)
        std::memcpy(&xe[size_t(k) * H], &xn[size_t(list[k].first) * H], sizeof(float) * H);
      const QMat g = sliceQMat(L.expertsGate, e * MI, MI);
      const QMat u = sliceQMat(L.expertsUp, e * MI, MI);
      const QMat d = sliceQMat(L.expertsDown, e * H, H);
      std::vector<float> gate(size_t(n) * MI), up(size_t(n) * MI);
      linearPrefill(g, xe.data(), n, gate.data(), wbuf);
      linearPrefill(u, xe.data(), n, up.data(), wbuf);
      for (size_t i = 0; i < gate.size(); ++i) {
        const float gv = gate[i];
        gate[i] = (gv / (1.0f + std::exp(-gv))) * up[i];
      }
      linearPrefill(d, gate.data(), n, outE.data(), wbuf);
      for (int k = 0; k < n; ++k) {
        const float wt = list[k].second;
        float* dst = y + size_t(list[k].first) * H;
        const float* src = &outE[size_t(k) * H];
        for (int i = 0; i < H; ++i) dst[i] += wt * src[i];
      }
    }
    // Shared experts over all tokens (from the NPU graph when sharedOut is given).
    if (sharedOut) {
      for (size_t i = 0; i < size_t(T) * H; ++i) y[i] += sharedOut[i];
    } else {
      std::vector<float> sg(size_t(T) * SI), su(size_t(T) * SI), so(size_t(T) * H);
      linearPrefill(L.sharedGate, xn, T, sg.data(), wbuf);
      linearPrefill(L.sharedUp, xn, T, su.data(), wbuf);
      for (size_t i = 0; i < sg.size(); ++i) {
        const float g = sg[i];
        sg[i] = (g / (1.0f + std::exp(-g))) * su[i];
      }
      linearPrefill(L.sharedDown, sg.data(), T, so.data(), wbuf);
      for (size_t i = 0; i < size_t(T) * H; ++i) y[i] += so[i];
    }
  }

  // One-token decode for a layer: updates KV cache at position pos, modifies h in place.
  void decodeLayer(const TextLayerW& L, int layer, const float* h, int pos, float* out) const {
    const int H = tw.H, NH = tw.NH, D = tw.HD;
    std::vector<float> xn(H), q(H), k(H), v(H), mix(H), o(H), tmp(H);
    rmsnormRows(h, 1, H, L.inNorm, tw.eps, xn.data());
    std::vector<int8_t> xq(H);
    float xs = 0.f;
    xs = quantize(xn.data(), H, xq.data());
    gemvQ(L.q, xq.data(), xs, q.data());
    gemvQ(L.k, xq.data(), xs, k.data());
    gemvQ(L.v, xq.data(), xs, v.data());
    applyRopeToken(q.data(), k.data(), pos);
    std::memcpy(&kcache[layer][size_t(pos) * H], k.data(), sizeof(float) * H);
    std::memcpy(&vcache[layer][size_t(pos) * H], v.data(), sizeof(float) * H);
    const float scale = 1.0f / std::sqrt(float(D));
    const float* kc = kcache[layer].data();
    const float* vc = vcache[layer].data();
    std::vector<float> scores(size_t(pos + 1));
    for (int hd = 0; hd < NH; ++hd) {
      const float* qh = &q[hd * D];
      for (int j = 0; j <= pos; ++j) {
        const float* kh = &kc[size_t(j) * H + hd * D];
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += qh[d] * kh[d];
        scores[j] = s * scale;
      }
      const float mx = rcdl::npu::maxRun(scores.data(), pos + 1);
      rcdl::npu::expRun(scores.data(), mx, scores.data(), pos + 1);
      float sum = 0.f;
      for (int j = 0; j <= pos; ++j) sum += scores[j];
      const float inv = 1.0f / sum;
      float* om = &mix[hd * D];
      for (int d = 0; d < D; ++d) om[d] = 0.f;
      for (int j = 0; j <= pos; ++j) {
        const float p = scores[j] * inv;
        const float* vh = &vc[size_t(j) * H + hd * D];
        for (int d = 0; d < D; ++d) om[d] += p * vh[d];
      }
    }
    xs = quantize(mix.data(), H, xq.data());
    gemvQ(L.o, xq.data(), xs, o.data());
    for (int i = 0; i < H; ++i) tmp[i] = h[i] + o[i];

    std::vector<float> xn2(H), y(H);
    rmsnormRows(tmp.data(), 1, H, L.postNorm, tw.eps, xn2.data());
    if (!L.moe) {
      const int DI = tw.denseInter;
      std::vector<float> gate(DI), up(DI), mid(DI);
      std::vector<int8_t> qx(H);
      float qs = quantize(xn2.data(), H, qx.data());
      gemvQ(L.denseGate, qx.data(), qs, gate.data());
      gemvQ(L.denseUp, qx.data(), qs, up.data());
      for (int i = 0; i < DI; ++i) {
        const float g = gate[i];
        mid[i] = (g / (1.0f + std::exp(-g))) * up[i];
      }
      std::vector<int8_t> qm(DI);
      float ms = quantize(mid.data(), DI, qm.data());
      gemvQ(L.denseDown, qm.data(), ms, y.data());
    } else {
      const int MI = tw.moeInter, SI = tw.sharedInter;
      int idx[6];
      float w[6];
      moeRouter(L, xn2.data(), 0, idx, w);
      std::fill(y.begin(), y.end(), 0.f);
      std::vector<int8_t> qx(H);
      const float qs = quantize(xn2.data(), H, qx.data());
      std::vector<float> gate(MI), up(MI), mid(MI), outv(H);
      for (int k = 0; k < 6; ++k) {
        const int e = idx[k];
        const QMat g = sliceQMat(L.expertsGate, e * MI, MI);
        const QMat u = sliceQMat(L.expertsUp, e * MI, MI);
        const QMat d = sliceQMat(L.expertsDown, e * H, H);
        gemvQ(g, qx.data(), qs, gate.data());
        gemvQ(u, qx.data(), qs, up.data());
        for (int i = 0; i < MI; ++i) {
          const float gv = gate[i];
          mid[i] = (gv / (1.0f + std::exp(-gv))) * up[i];
        }
        std::vector<int8_t> qm(MI);
        const float ms = quantize(mid.data(), MI, qm.data());
        gemvQ(d, qm.data(), ms, outv.data());
        const float wt = w[k];
        for (int i = 0; i < H; ++i) y[i] += wt * outv[i];
      }
      // Shared experts.
      std::vector<float> sg(SI), su(SI), smid(SI), sout(H);
      gemvQ(L.sharedGate, qx.data(), qs, sg.data());
      gemvQ(L.sharedUp, qx.data(), qs, su.data());
      for (int i = 0; i < SI; ++i) {
        const float g = sg[i];
        smid[i] = (g / (1.0f + std::exp(-g))) * su[i];
      }
      std::vector<int8_t> qm(SI);
      const float ms = quantize(smid.data(), SI, qm.data());
      gemvQ(L.sharedDown, qm.data(), ms, sout.data());
      for (int i = 0; i < H; ++i) y[i] += sout[i];
    }
    for (int i = 0; i < H; ++i) out[i] = tmp[i] + y[i];
  }

  void prefill(const std::vector<int>& ids, const std::vector<float>& imageRows, int imageStart, int T,
               float* lastHidden) const {
    const int H = tw.H;
    std::vector<float> h(size_t(T) * H);
    for (int t = 0; t < T; ++t) {
      if (t >= imageStart && t < imageStart + 273)
        std::memcpy(&h[size_t(t) * H], &imageRows[size_t(t - imageStart) * H], sizeof(float) * H);
      else
        embedRow(ids[t], &h[size_t(t) * H]);
    }
    std::vector<float> wbuf;
    std::vector<float> xn(size_t(T) * H), mix, proj(size_t(T) * H), mlp(size_t(T) * H);
    for (int l = 0; l < tw.L; ++l) {
      const TextLayerW& L = tw.layers[l];
      rmsnormRows(h.data(), T, H, L.inNorm, tw.eps, xn.data());
      if (textNpu) {
        const std::vector<float> qkv = textNpu->runQkv(l, xn.data(), T);
        std::vector<float> q(size_t(T) * H), k(size_t(T) * H), v(size_t(T) * H);
        for (int t = 0; t < T; ++t) {
          const float* row = &qkv[size_t(t) * (3 * H)];
          std::memcpy(&q[size_t(t) * H], row, sizeof(float) * H);
          std::memcpy(&k[size_t(t) * H], row + H, sizeof(float) * H);
          std::memcpy(&v[size_t(t) * H], row + 2 * H, sizeof(float) * H);
        }
        mix = attentionWithKV(l, q, k, v, T);
      } else {
        mix = attentionPrefill(L, l, xn.data(), T, wbuf);
      }
      if (textNpu) {
        const std::vector<float> o = textNpu->runO(l, mix.data(), T);
        if (o.size() != size_t(T) * H) fail("internal: text NPU o output size");
        for (size_t i = 0; i < h.size(); ++i) h[i] += o[i];
      } else {
        linearPrefill(L.o, mix.data(), T, proj.data(), wbuf);
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];
      }

      rmsnormRows(h.data(), T, H, L.postNorm, tw.eps, xn.data());
      if (!L.moe) {
        if (textNpu) {
          const std::vector<float> denseOut = textNpu->runDense(xn.data(), T);
          if (denseOut.size() != size_t(T) * H) fail("internal: text NPU dense output size");
          for (size_t i = 0; i < h.size(); ++i) h[i] += denseOut[i];
        } else {
          densePrefill(L, xn.data(), T, mlp.data(), wbuf);
          for (size_t i = 0; i < h.size(); ++i) h[i] += mlp[i];
        }
      } else {
        if (textNpu) {
          const std::vector<float> sharedOut = textNpu->runShared(l, xn.data(), T);
          if (sharedOut.size() != size_t(T) * H) fail("internal: text NPU shared output size");
          moePrefill(L, xn.data(), T, mlp.data(), wbuf, sharedOut.data());
        } else {
          moePrefill(L, xn.data(), T, mlp.data(), wbuf);
        }
        for (size_t i = 0; i < h.size(); ++i) h[i] += mlp[i];
      }
    }
    rmsnormRows(&h[size_t(T - 1) * H], 1, H, tw.finalNorm, tw.eps, lastHidden);
  }

  void decodeToken(int tokenId, int pos, float* lastHidden) const {
    const int H = tw.H;
    std::vector<float> h(H), h2(H);
    embedRow(tokenId, h.data());
    for (int l = 0; l < tw.L; ++l) {
      decodeLayer(tw.layers[l], l, h.data(), pos, h2.data());
      h.swap(h2);
    }
    rmsnormRows(h.data(), 1, H, tw.finalNorm, tw.eps, lastHidden);
  }

  int argmaxLogits(const float* hidden, std::vector<float>& logits) const {
    logits.resize(tw.V);
    gemv(tw.lmHead, hidden, logits.data());
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < tw.V; ++i) {
      if (logits[i] > bv) {
        bv = logits[i];
        best = i;
      }
    }
    return best;
  }
};



bool isUnlimitedSvgModel(const std::string& model_dir) {
  try {
    const Value m = json::parse(readFile(model_dir + "/model.json"));
    const Value* u = m.find("unlimited_svg");
    return u && u->type == Value::kObject;
  } catch (...) {
    return false;
  }
}

UnlimitedSvgGenerator::UnlimitedSvgGenerator(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
UnlimitedSvgGenerator::UnlimitedSvgGenerator(UnlimitedSvgGenerator&&) noexcept = default;
UnlimitedSvgGenerator& UnlimitedSvgGenerator::operator=(UnlimitedSvgGenerator&&) noexcept = default;
UnlimitedSvgGenerator::~UnlimitedSvgGenerator() = default;

bool UnlimitedSvgGenerator::usingNpuVision() const { return p_ && p_->visionNpu != nullptr; }
bool UnlimitedSvgGenerator::usingNpuText() const { return p_ && p_->textNpu != nullptr; }

UnlimitedSvgGenerator UnlimitedSvgGenerator::load(const std::string& model_dir, int threads) {
  const Value m = json::parse(readFile(model_dir + "/model.json"));
  const Value* u = m.find("unlimited_svg");
  if (!u || u->type != Value::kObject)
    fail(model_dir + ": model.json has no \"unlimited_svg\" block");
  checkConfig(m, *u);
  const int imageSize = fieldInt(*u, "image_size", 1024);
  const int imageTok = fieldInt(*u, "image_token_id", 128815);
  const int bosId = fieldInt(*u, "bos_id", 0);
  const int eosId = fieldInt(*u, "eos_id", 1);
  const std::string textFile = fieldStr(*u, "text_weights", "text.safetensors");
  const std::string visionFile = fieldStr(*u, "vision_weights", "vision.safetensors");
  Tokenizer tok = Tokenizer::loadModel(model_dir);
  if (tok.tokenToId("<image>") != imageTok) fail("model.json: image_token_id disagrees with tokenizer");
  auto twf = std::make_unique<WeightFile>(model_dir + "/" + textFile);
  auto vwf = std::make_unique<WeightFile>(model_dir + "/" + visionFile);
  auto impl = std::make_unique<Impl>(std::move(tok), std::move(twf), std::move(vwf));
  impl->dir = model_dir;
  impl->threads = std::min(std::max(1, threads), std::max(1, int(std::thread::hardware_concurrency())));
  rcdl::npu::cpu::setThreads(impl->threads);
  impl->imageSize = imageSize;
  impl->imageTokenId = imageTok;
  impl->bosId = bosId;
  impl->eosId = eosId;
  impl->dot = cpuHasDotprod();
  const double tl0 = profiling() ? nowSec() : 0.0;
  if (const Value* vn = u->find("vision_npu"); vn && vn->type == Value::kObject &&
                                                   !enabled("RCDL_UNLIMITED_SVG_CPU")) {
    try {
      const std::string ndir = fieldStr(*vn, "dir", "vision_npu");
      auto npu = std::make_unique<VisionNpu>();
      npu->load(model_dir, ndir, *impl->visionWf);
      impl->visionNpu = std::move(npu);
    } catch (...) {
      impl->visionNpu.reset();  // no NPU here / assets unusable: fall back to the CPU towers
    }
  }
  const double tl1 = profiling() ? nowSec() : 0.0;
  if (!impl->visionNpu) impl->vision.load(*impl->visionWf);
  const double tl2 = profiling() ? nowSec() : 0.0;
  if (const Value* tn = u->find("text_npu"); tn && tn->type == Value::kObject &&
                                                    !enabled("RCDL_UNLIMITED_SVG_CPU") &&
                                                    !enabled("RCDL_UNLIMITED_SVG_TEXT_CPU")) {
    try {
      const std::string tdir = fieldStr(*tn, "dir", "text_npu");
      auto npu = std::make_unique<TextNpu>();
      npu->load(model_dir, tdir);
      impl->textNpu = std::move(npu);
    } catch (const std::exception& e) {
      if (profiling()) std::fprintf(stderr, "[unlimited-svg] text_npu load failed: %s\n", e.what());
      impl->textNpu.reset();
    } catch (...) {
      if (profiling()) std::fprintf(stderr, "[unlimited-svg] text_npu load failed\n");
      impl->textNpu.reset();
    }
  }
  const double tl3 = profiling() ? nowSec() : 0.0;
  impl->tw.load(*impl->textWf);
  impl->initRope();
  if (profiling())
    std::fprintf(stderr, "[unlimited-svg] load: vision %s %.2f s, text_npu %s %.2f s, text %.2f s\n",
                 impl->visionNpu ? "npu" : "cpu", impl->visionNpu ? (tl1 - tl0) : (tl2 - tl1),
                 impl->textNpu ? "npu" : "cpu", tl3 - tl2, nowSec() - tl3);
  return UnlimitedSvgGenerator(std::move(impl));
}

std::string UnlimitedSvgGenerator::generate(const std::string& image_path, const std::string& prompt,
                                            int max_new_tokens, int max_context,
                                            const std::function<void(const std::string&)>& on_text) {
  if (!p_) fail("generator has been moved");
  Impl& I = *p_;
  int imageStart = 1;
  const std::vector<int> ids = Impl::tokenizePrompt(I.tok, prompt, I.bosId, I.imageTokenId, &imageStart);
  const int limit = generationLimit(ids.size(), max_new_tokens, max_context);
  const int T = int(ids.size());
  const double tp0 = profiling() ? nowSec() : 0.0;
  RgbImage prep = prepareImage(image_path, I.imageSize);
  const std::vector<float> imageRows =
      I.visionNpu ? I.visionNpu->forward(prep) : I.vision.forward(prep);
  const double tp1 = profiling() ? nowSec() : 0.0;
  if (profiling()) std::fprintf(stderr, "[unlimited-svg] vision %.2f s\n", tp1 - tp0);
  const int maxSeq = T + limit;
  I.kcache.assign(I.tw.L, std::vector<float>(size_t(maxSeq) * I.tw.H));
  I.vcache.assign(I.tw.L, std::vector<float>(size_t(maxSeq) * I.tw.H));

  std::vector<float> hidden(I.tw.H);
  I.prefill(ids, imageRows, imageStart, T, hidden.data());
  const double tp2 = profiling() ? nowSec() : 0.0;
  if (profiling()) std::fprintf(stderr, "[unlimited-svg] prompt %d prefill %.2f s\n", T, tp2 - tp1);

  std::vector<float> logits;
  std::vector<int> generated;
  size_t emitted = 0;
  int next = I.argmaxLogits(hidden.data(), logits);
  int pos = T;
  while (int(generated.size()) < limit) {
    if (next == I.eosId) break;
    generated.push_back(next);
    if (on_text) emitAvailable(I.tok.decode(generated), emitted, false, on_text);
    if (int(generated.size()) >= limit) break;
    I.decodeToken(next, pos, hidden.data());
    ++pos;
    next = I.argmaxLogits(hidden.data(), logits);
  }
  const std::string text = I.tok.decode(generated);
  emitAvailable(text, emitted, true, on_text);
  if (profiling()) {
    const int n = int(generated.size());
    std::fprintf(stderr, "[unlimited-svg] decode %d tokens %.2f s (%.1f ms/token)\n", n, nowSec() - tp2,
                 n ? 1000.0 * (nowSec() - tp2) / n : 0.0);
  }
  return text;
}

}  // namespace rcdl::llm
