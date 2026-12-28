// SPDX-License-Identifier: Apache-2.0
//
// VisionEncoder: Qwen3.5's vision tower in C++ (the Python package's
// rcdl.llm.vision.Vision). Preprocessing follows vision.py: smart_resize, the
// 16 x 16 patches in 2 x 2 merge-block order, the learned position table
// resampled bilinear (aligned corners), the 2D rotary tables, the padding mask
// and the output reshape; the encoder itself is the model directory's .rnpu,
// run through rcdl::Engine.
#include "rcdl/llm/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"

namespace rcdl::llm {
namespace {

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  RCDL_REQUIRE(f.good(), ("cannot open " + path).c_str());
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

uint16_t u16le(const std::string& s, size_t i) {
  return uint16_t(uint8_t(s[i])) | (uint16_t(uint8_t(s[i + 1])) << 8);
}
uint32_t u32le(const std::string& s, size_t i) {
  return uint32_t(uint8_t(s[i])) | (uint32_t(uint8_t(s[i + 1])) << 8) | (uint32_t(uint8_t(s[i + 2])) << 16) |
         (uint32_t(uint8_t(s[i + 3])) << 24);
}

/// A .npy entry: its dtype descriptor, shape and raw bytes.
struct Npy {
  std::string descr;
  std::vector<int64_t> shape;
  std::string data;
};

Npy parseNpy(const std::string& raw, const std::string& name) {
  RCDL_REQUIRE(raw.size() >= 10 && raw.compare(0, 6, "\x93NUMPY") == 0, (name + ": not a .npy file").c_str());
  const int major = uint8_t(raw[6]);
  size_t hstart = 10;
  uint32_t hlen;
  if (major == 1) {
    hlen = u16le(raw, 8);
  } else {
    RCDL_REQUIRE(raw.size() >= 12, (name + ": short .npy header").c_str());
    hlen = u32le(raw, 8);
    hstart = 12;
  }
  RCDL_REQUIRE(hstart + hlen <= raw.size(), (name + ": truncated .npy header").c_str());
  const std::string h = raw.substr(hstart, hlen);
  Npy out;
  const size_t dpos = h.find("descr");
  RCDL_REQUIRE(dpos != std::string::npos, (name + ": no descr in .npy header").c_str());
  const size_t colon = h.find(':', dpos);
  RCDL_REQUIRE(colon != std::string::npos, (name + ": bad descr in .npy header").c_str());
  size_t q1 = colon + 1;
  while (q1 < h.size() && h[q1] != '\'' && h[q1] != '"') ++q1;
  RCDL_REQUIRE(q1 < h.size(), (name + ": bad descr in .npy header").c_str());
  const char quote = h[q1];
  const size_t q2 = h.find(quote, q1 + 1);
  RCDL_REQUIRE(q2 != std::string::npos, (name + ": bad descr in .npy header").c_str());
  out.descr = h.substr(q1 + 1, q2 - q1 - 1);
  const size_t spos = h.find("shape");
  RCDL_REQUIRE(spos != std::string::npos, (name + ": no shape in .npy header").c_str());
  const size_t lp = h.find('(', spos), rp = h.find(')', lp);
  RCDL_REQUIRE(lp != std::string::npos && rp != std::string::npos, (name + ": bad shape in .npy header").c_str());
  const std::string shape = h.substr(lp + 1, rp - lp - 1);
  for (size_t p = 0; p < shape.size();) {
    while (p < shape.size() && (shape[p] == ' ' || shape[p] == ',')) ++p;
    if (p >= shape.size()) break;
    char* end = nullptr;
    const long long v = std::strtoll(shape.c_str() + p, &end, 10);
    if (end == shape.c_str() + p) break;
    RCDL_REQUIRE(v >= 0 && v <= (1 << 24), (name + ": bad shape in .npy header").c_str());
    out.shape.push_back(int64_t(v));
    p = size_t(end - shape.c_str());
  }
  out.data = raw.substr(hstart + hlen);
  return out;
}

/// The .npz (a zip of .npy files) entries, read by their central directory; stored entries only
/// (np.savez's default — what the model builders write).
std::vector<std::pair<std::string, Npy>> readNpz(const std::string& path) {
  const std::string zip = readFile(path);
  RCDL_REQUIRE(zip.size() >= 22, "vision tables: not a .npz file");
  long eocd = -1;
  const long minp = std::max(0L, long(zip.size()) - 22 - 65535);
  for (long p = long(zip.size()) - 22; p >= minp; --p)
    if (u32le(zip, size_t(p)) == 0x06054b50u) {
      eocd = p;
      break;
    }
  RCDL_REQUIRE(eocd >= 0, "vision tables: no zip end-of-central-directory");
  const size_t entries = u16le(zip, size_t(eocd) + 10);
  size_t cd = u32le(zip, size_t(eocd) + 16);
  std::vector<std::pair<std::string, Npy>> out;
  for (size_t e = 0; e < entries; ++e) {
    RCDL_REQUIRE(cd + 46 <= zip.size() && u32le(zip, cd) == 0x02014b50u, "vision tables: bad zip central directory");
    const uint16_t method = u16le(zip, cd + 10);
    const uint32_t csize = u32le(zip, cd + 20);
    const uint16_t nlen = u16le(zip, cd + 28), elen = u16le(zip, cd + 30), clen = u16le(zip, cd + 32);
    const uint32_t loff = u32le(zip, cd + 42);
    const std::string name = zip.substr(cd + 46, nlen);
    cd += 46 + size_t(nlen) + elen + clen;
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) continue;
    RCDL_REQUIRE(method == 0, ("vision tables: " + name + " is compressed (only stored npz entries are read)").c_str());
    RCDL_REQUIRE(size_t(loff) + 30 <= zip.size() && u32le(zip, size_t(loff)) == 0x04034b50u, "vision tables: bad zip local header");
    const size_t lstart = size_t(loff) + 30 + u16le(zip, size_t(loff) + 26) + u16le(zip, size_t(loff) + 28);
    RCDL_REQUIRE(lstart + csize <= zip.size(), "vision tables: truncated zip entry");
    out.emplace_back(name.substr(0, name.size() - 4), parseNpy(zip.substr(lstart, csize), name));
  }
  return out;
}

/// Python's vision tower applies these tables to float32 queries and keys on the CPU,
/// before any rounding to fp16. A last-bit difference can change the next token. Use the
/// float32 coefficients of NumPy's vector sin/cos on AArch64 (see NOTICE).
std::pair<float, float> rotaryCosSin(float angle) {
  // Cody-Waite reduction to the quarter-turn nearest the angle. Vision angles are small.
  if (!(std::abs(angle) <= 71476.0625f)) return {std::cos(angle), std::sin(angle)};
  const float turn = float(std::nearbyint(double(angle) * 0x1.45f306p-1));
  float x = std::fma(-turn, 0x1.921fb0p+0f, angle);
  x = std::fma(-turn, 0x1.5110b4p-22f, x);
  x = std::fma(-turn, 0x1.846988p-48f, x);
  const float t = x * x;
  const float c4 = std::fma(t, std::fma(t, 0x1.98e616p-16f, -0x1.6c06dcp-10f), 0x1.55553cp-5f);
  const float c = std::fma(t, std::fma(t, c4, -0.5f), 1.0f);
  const float s5 = std::fma(t, std::fma(t, 0x1.7d3bbcp-19f, -0x1.a06bbap-13f), 0x1.11119ap-7f);
  const float s = std::fma(x, t * std::fma(t, s5, -0x1.555556p-3f), x);
  switch (static_cast<int>(turn) & 3) {
    case 0: return {c, s};
    case 1: return {-s, c};
    case 2: return {-c, -s};
    default: return {s, -c};
  }
}

int pyRound(double x) { return int(std::nearbyint(x)); }  // Python round(): ties to even

}  // namespace

struct VisionEncoder::Impl {
  std::string model_dir;
  std::string file, tables;
  int capacity = 0, patch = 16, merge = 2, temporal = 2;
  int min_pixels = 0, max_pixels = 0, image_token = 0;
  float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
  std::string placeholder = "<|vision_start|><|image_pad|><|vision_end|>";
  std::vector<float> pos_embed, inv_freq;
  int pos_rows = 0, pos_dim = 0, pos_side = 0;
  std::vector<int> indexes;
  int npu_core = -1;
  mutable std::unique_ptr<Engine> engine;

  void checkGrid(int h, int w, int* gh, int* gw) const {
    const int f = patch * merge;
    RCDL_REQUIRE(h > 0 && w > 0 && h % f == 0 && w % f == 0,
                 "vision image's sides must be positive multiples of 32");
    *gh = h / patch;
    *gw = w / patch;
    RCDL_REQUIRE(int64_t(*gh) * int64_t(*gw) <= capacity, "image is past the vision encoder's patch budget");
  }

  void targetSize(int height, int width, int* oh, int* ow) const {
    const int factor = patch * merge;
    RCDL_REQUIRE(height > 0 && width > 0 && height <= 32768 && width <= 32768,
                 "an image's sides must be 1 to 32768 pixels");  // (h * w below stays within int)
    RCDL_REQUIRE(max_pixels >= factor * factor, "max_pixels must be at least factor * factor");
    RCDL_REQUIRE(double(std::max(height, width)) / double(std::min(height, width)) <= 200.0,
                 "an image's aspect ratio must be under 200");
    const int lo = std::min(min_pixels, max_pixels);
    int h = pyRound(double(height) / factor) * factor;
    int w = pyRound(double(width) / factor) * factor;
    if (h * w > max_pixels) {
      const double beta = std::sqrt(double(height) * width / max_pixels);
      h = std::max(factor, int(std::floor(height / beta / factor)) * factor);
      w = std::max(factor, int(std::floor(width / beta / factor)) * factor);
    } else if (h * w < lo) {
      const double beta = std::sqrt(double(lo) / (double(height) * width));
      h = int(std::ceil(height * beta / factor)) * factor;
      w = int(std::ceil(width * beta / factor)) * factor;
    }
    if (h * w > max_pixels) {
      const int shorter = std::min({h, w, max_pixels / (factor * factor) * factor});
      const int longer = std::max(factor, max_pixels / (shorter * factor) * factor);
      if (h >= w) { h = longer; w = shorter; } else { h = shorter; w = longer; }
    }
    *oh = h;
    *ow = w;
  }

  Engine& getEngine() const {
    if (!engine) {
      EngineOptions o;
      switch (npu_core) {
        case 0: o.core = NpuCore::Core0; break;
        case 1: o.core = NpuCore::Core1; break;
        case 2: o.core = NpuCore::Core2; break;
        default: o.core = NpuCore::All; break;
      }
      engine = std::make_unique<Engine>(model_dir + "/" + file, o);
    }
    return *engine;
  }

  void loadTables() {
    const auto npz = readNpz(model_dir + "/" + tables);
    bool got_pos = false, got_inv = false, got_indexes = false;
    for (const auto& kv : npz) {
      if (kv.first == "pos_embed") {
        RCDL_REQUIRE(kv.second.descr == "<f4" || kv.second.descr == "=f4" || kv.second.descr == "|f4",
                     "vision tables: pos_embed is not float32");
        RCDL_REQUIRE(kv.second.shape.size() == 2, "vision tables: pos_embed is not 2-D");
        pos_rows = int(kv.second.shape[0]);
        pos_dim = int(kv.second.shape[1]);
        RCDL_REQUIRE(pos_rows > 0 && pos_dim > 0 && kv.second.data.size() == size_t(pos_rows) * size_t(pos_dim) * 4,
                     "vision tables: pos_embed size mismatch");
        pos_embed.resize(size_t(pos_rows) * size_t(pos_dim));
        std::memcpy(pos_embed.data(), kv.second.data.data(), kv.second.data.size());
        pos_side = int(std::lround(std::sqrt(double(pos_rows))));
        RCDL_REQUIRE(pos_side * pos_side == pos_rows, "vision tables: pos_embed is not a square grid");
        got_pos = true;
      } else if (kv.first == "deepstack_visual_indexes") {
        const auto& a = kv.second;
        RCDL_REQUIRE(!got_indexes && !indexes.empty() && a.descr == "<i8" && a.shape.size() == 1 &&
                         a.shape[0] == int64_t(indexes.size()) && a.data.size() == indexes.size() * sizeof(int64_t),
                     "vision tables: invalid DeepStack table");
        for (size_t i = 0; i < indexes.size(); ++i) {
          int64_t value = 0;
          std::memcpy(&value, a.data.data() + i * sizeof(value), sizeof(value));
          RCDL_REQUIRE(value == indexes[i], "vision tables: DeepStack index mismatch");
        }
        got_indexes = true;
      } else if (kv.first == "inv_freq") {
        RCDL_REQUIRE(kv.second.descr == "<f4" || kv.second.descr == "=f4" || kv.second.descr == "|f4",
                     "vision tables: inv_freq is not float32");
        RCDL_REQUIRE(!kv.second.shape.empty(), "vision tables: inv_freq is empty");
        const size_t n = kv.second.data.size() / 4;
        inv_freq.resize(n);
        std::memcpy(inv_freq.data(), kv.second.data.data(), n * 4);
        got_inv = true;
      }
    }
    RCDL_REQUIRE(indexes.empty() || got_indexes, "vision tables: missing DeepStack indexes");
    RCDL_REQUIRE(got_pos && got_inv, "vision tables: pos_embed / inv_freq missing");
    RCDL_REQUIRE(!inv_freq.empty(), "vision tables: inv_freq is empty");
  }

};

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
VisionEncoder::VisionEncoder(VisionEncoder&&) noexcept = default;
VisionEncoder& VisionEncoder::operator=(VisionEncoder&&) noexcept = default;
VisionEncoder::~VisionEncoder() = default;

VisionEncoder VisionEncoder::load(const std::string& model_dir, int npu_core) {
  const std::string mpath = model_dir + "/model.json";
  const std::string text = readFile(mpath);
  const json::Value root = json::parse(text);
  const json::Value* vis = root.find("vision");
  RCDL_REQUIRE(vis && vis->type == json::Value::kObject,
               "this model has no vision encoder (model.json has no \"vision\" block)");
  auto impl = std::make_unique<Impl>();
  impl->model_dir = model_dir;
  impl->npu_core = npu_core;
  if (vis->find("pieces"))
    RCDL_REQUIRE(false, "LFM3-VL vision encoders are not supported by rcdl::llm::VisionEncoder yet");
  if (vis->find("encoders"))
    RCDL_REQUIRE(false, "PaddleOCR-VL vision encoders are not supported by rcdl::llm::VisionEncoder yet");
  auto str = [&](const char* k, const std::string& def = "") -> std::string {
    const json::Value* v = vis->find(k);
    return v && v->type == json::Value::kString ? v->str : def;
  };
  auto num = [&](const char* k, int def = 0) -> int {
    const json::Value* v = vis->find(k);
    return v && v->type == json::Value::kNumber ? v->integer() : def;
  };
  const std::string kind = str("kind", "qwen3.5");
  RCDL_REQUIRE(kind == "qwen3.5" || kind == "qwen3_vl", "unsupported vision encoder kind");
  if (kind == "qwen3_vl") {
    const auto* indexes = vis->find("deepstack_visual_indexes");
    const int count = num("deepstack");
    RCDL_REQUIRE(count > 0 && count <= root.at("config").at("layers").integer() && indexes &&
                     indexes->type == json::Value::kArray && indexes->arr.size() == size_t(count),
                 "vision: missing or inconsistent DeepStack layers");
    for (const auto& entry : indexes->arr) {
      int i = entry.integer();
      RCDL_REQUIRE(i >= 0 && (impl->indexes.empty() || i > impl->indexes.back()), "invalid DeepStack layer order");
      impl->indexes.push_back(i);
    }
  } else {
    RCDL_REQUIRE(!vis->find("deepstack") && !vis->find("deepstack_visual_indexes"), "unexpected DeepStack metadata");
  }
  impl->file = str("file");
  impl->tables = str("tables");
  RCDL_REQUIRE(!impl->file.empty() && !impl->tables.empty(),
               "model.json's vision block names no encoder file / tables");
  impl->capacity = num("patches", 0);
  impl->patch = num("patch", 16);
  impl->merge = num("merge", 2);
  impl->temporal = num("temporal", 2);
  impl->min_pixels = num("min_pixels", 0);
  impl->max_pixels = num("max_pixels", 0);
  impl->image_token = num("image_token", -1);
  impl->placeholder = str("placeholder", impl->placeholder);
  RCDL_REQUIRE(impl->capacity > 0 && impl->capacity <= (1 << 16) && impl->image_token >= 0 && impl->max_pixels <= (1 << 28), "model.json's vision block is incomplete");
  RCDL_REQUIRE(impl->patch == 16 && impl->merge == 2 && impl->temporal == 2,
               "this vision encoder's patch geometry is not supported by rcdl::llm::VisionEncoder");
  if (const json::Value* m = vis->find("mean"))
    if (m->type == json::Value::kArray && m->arr.size() == 3)
      for (int i = 0; i < 3; ++i) impl->mean[i] = float(m->arr[size_t(i)].number());
  if (const json::Value* s = vis->find("std"))
    if (s->type == json::Value::kArray && s->arr.size() == 3)
      for (int i = 0; i < 3; ++i) impl->stdv[i] = float(s->arr[size_t(i)].number());
  impl->loadTables();
  return VisionEncoder(std::move(impl));
}

int VisionEncoder::imageToken() const { return p_->image_token; }
const std::string& VisionEncoder::placeholder() const { return p_->placeholder; }
int VisionEncoder::factor() const { return p_->patch * p_->merge; }
void VisionEncoder::targetSize(int height, int width, int* out_height, int* out_width) const {
  p_->targetSize(height, width, out_height, out_width);
}
int VisionEncoder::tokens(int height, int width) const {
  int gh = 0, gw = 0;
  p_->checkGrid(height, width, &gh, &gw);
  return gh * gw / (p_->merge * p_->merge);
}
std::vector<int32_t> VisionEncoder::positions(int height, int width, int start) const {
  int gh = 0, gw = 0;
  p_->checkGrid(height, width, &gh, &gw);
  const int rows = gh / p_->merge, cols = gw / p_->merge;
  std::vector<int32_t> out(size_t(rows) * size_t(cols) * 3);
  size_t k = 0;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      out[k++] = start;
      out[k++] = start + r;
      out[k++] = start + c;
    }
  return out;
}

std::vector<float> VisionEncoder::embed(const std::uint8_t* rgb, int h, int w) const {
  std::vector<std::vector<float>> extra;
  return embedWithDeepStack(rgb, h, w, extra);
}

std::vector<float> VisionEncoder::embedWithDeepStack(const std::uint8_t* rgb, int h, int w,
                                                      std::vector<std::vector<float>>& layers) const {
  layers.clear();
  const Impl& d = *p_;
  int gh = 0, gw = 0;
  d.checkGrid(h, w, &gh, &gw);
  const int n = gh * gw;
  const int cap = d.capacity;
  const int P = d.patch, M = d.merge, T = d.temporal;
  const int in_dim = 3 * T * P * P;
  const int dim = d.pos_dim;

  // ── patches ──
  std::vector<float> x(size_t(cap) * size_t(in_dim), 0.0f);
  const float inv255 = 1.0f / 255.0f;
  const int bw = gw / M, bh = gh / M;
  for (int br = 0; br < bh; ++br) {
    for (int bc = 0; bc < bw; ++bc) {
      for (int dr = 0; dr < M; ++dr) {
        for (int dc = 0; dc < M; ++dc) {
          const int p = ((br * bw + bc) * M * M) + dr * M + dc;
          const int row0 = (br * M + dr) * P, col0 = (bc * M + dc) * P;
          float* dst = x.data() + size_t(p) * size_t(in_dim);
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < T; ++t) {
              for (int pr = 0; pr < P; ++pr) {
                const std::uint8_t* src = rgb + (size_t(row0 + pr) * size_t(w) + size_t(col0)) * 3 + size_t(c);
                for (int pc = 0; pc < P; ++pc) {
                  const float v = (float(src[size_t(pc) * 3]) * inv255 - d.mean[c]) / d.stdv[c];
                  const size_t idx = size_t((((c * T + t) * P + pr) * P) + pc);
                  dst[idx] = v;
                }
              }
            }
          }
        }
      }
    }
  }

  // ── learned position table resampled bilinear (aligned corners), merge-block order ──
  struct Tap {
    int i0, i1;
    float w0, w1;
  };
  auto taps = [&](int index, int size) -> Tap {
    const int side = d.pos_side;
    const float src = float(index) * float(side - 1) / float(std::max(size - 1, 1));
    const float lo = std::floor(src);
    const float d = src - lo;  // float32, as NumPy computes it before subtracting the int off
    const int t0 = int(lo), t1 = int(lo) + 1;
    const float w0 = float(std::max(0.0, 1.0 - std::fabs(double(d))));
    const float w1 = float(std::max(0.0, 1.0 - std::fabs(double(d) - 1.0)));
    return {std::clamp(t0, 0, side - 1), std::clamp(t1, 0, side - 1), w0, w1};
  };
  std::vector<float> pos(size_t(cap) * size_t(dim), 0.0f);
  for (int br = 0; br < bh; ++br) {
    for (int bc = 0; bc < bw; ++bc) {
      for (int dr = 0; dr < M; ++dr) {
        for (int dc = 0; dc < M; ++dc) {
          const int p = ((br * bw + bc) * M * M) + dr * M + dc;
          const int r = br * M + dr, c = bc * M + dc;
          const Tap ty = taps(r, gh), tx = taps(c, gw);
          const int i00 = (ty.i0 * d.pos_side + tx.i0) * dim;
          const int i01 = (ty.i0 * d.pos_side + tx.i1) * dim;
          const int i10 = (ty.i1 * d.pos_side + tx.i0) * dim;
          const int i11 = (ty.i1 * d.pos_side + tx.i1) * dim;
          const float w00 = ty.w0 * tx.w0, w01 = ty.w0 * tx.w1, w10 = ty.w1 * tx.w0, w11 = ty.w1 * tx.w1;
          float* dst = pos.data() + size_t(p) * size_t(dim);
          for (int k = 0; k < dim; ++k) {
            float acc = d.pos_embed[size_t(i00 + k)] * w00;
            acc += d.pos_embed[size_t(i01 + k)] * w01;
            acc += d.pos_embed[size_t(i10 + k)] * w10;
            acc += d.pos_embed[size_t(i11 + k)] * w11;
            dst[k] = acc;
          }
        }
      }
    }
  }

  // ── rotary cos / sin (rows then columns, twice) ──
  const int inv_n = int(d.inv_freq.size());
  const int rot_dim = inv_n * 4;
  std::vector<float> cosb(size_t(cap) * size_t(rot_dim), 1.0f);
  std::vector<float> sinb(size_t(cap) * size_t(rot_dim), 0.0f);
  for (int br = 0; br < bh; ++br) {
    for (int bc = 0; bc < bw; ++bc) {
      for (int dr = 0; dr < M; ++dr) {
        for (int dc = 0; dc < M; ++dc) {
          const int p = ((br * bw + bc) * M * M) + dr * M + dc;
          const int r = br * M + dr, c = bc * M + dc;
          float* cs = cosb.data() + size_t(p) * size_t(rot_dim);
          float* sn = sinb.data() + size_t(p) * size_t(rot_dim);
          for (int j = 0; j < inv_n; ++j) {
            const float a = float(r) * d.inv_freq[size_t(j)];
            const float b = float(c) * d.inv_freq[size_t(j)];
            const auto [ca, sa] = rotaryCosSin(a);
            const auto [cb, sb] = rotaryCosSin(b);
            cs[j] = ca;
            cs[inv_n + j] = cb;
            cs[2 * inv_n + j] = ca;
            cs[3 * inv_n + j] = cb;
            sn[j] = sa;
            sn[inv_n + j] = sb;
            sn[2 * inv_n + j] = sa;
            sn[3 * inv_n + j] = sb;
          }
        }
      }
    }
  }
  // ── attention mask: 0 for the image's patches, MASKED for the padding ──
  std::vector<float> mask(size_t(cap), -30000.0f);
  for (int i = 0; i < n; ++i) mask[size_t(i)] = 0.0f;

  Engine& eng = d.getEngine();
  RCDL_REQUIRE(eng.numInputs() == 5 && eng.numOutputs() == 1 + int(d.indexes.size()),
               "vision encoder: unexpected input or output count");
  if (!d.indexes.empty()) {
    RCDL_REQUIRE(eng.outputName(0) == "embeds", "vision encoder: missing embedding output");
    for (int k = 1; k < eng.numOutputs(); ++k)
      RCDL_REQUIRE(eng.outputName(k) == "deepstack_" + std::to_string(k - 1),
                   "vision encoder: unexpected DeepStack output order");
  }
  // Python passes [x, pos, cos, sin, mask]; Engine input order is the model's.
  eng.setInput(0, x.data(), x.size() * sizeof(float));
  eng.setInput(1, pos.data(), pos.size() * sizeof(float));
  eng.setInput(2, cosb.data(), cosb.size() * sizeof(float));
  eng.setInput(3, sinb.data(), sinb.size() * sizeof(float));
  eng.setInput(4, mask.data(), mask.size() * sizeof(float));
  eng.infer();
  const std::vector<float> out = eng.outputAsFloat(0);
  const int out_rows = cap / (M * M);
  RCDL_REQUIRE(out.size() % size_t(out_rows) == 0, "vision encoder: unexpected output size");
  const int hidden = int(out.size() / size_t(out_rows));
  const int tokens = n / (M * M);
  RCDL_REQUIRE(hidden > 0, "vision encoder: empty embedding");
  const size_t live = size_t(tokens) * size_t(hidden);
  for (int k = 1; k < eng.numOutputs(); ++k) {
    const auto row = eng.outputAsFloat(k);
    RCDL_REQUIRE(row.size() == out.size(), "vision encoder: DeepStack layer width mismatch");
    layers.emplace_back(row.begin(), row.begin() + live);
  }
  return std::vector<float>(out.begin(), out.begin() + live);
}

}  // namespace rcdl::llm
