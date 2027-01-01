#include "rcdl/tasks/grounding_dino.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {

constexpr char kWho[] = "RCDL GroundingDinoDetector: ";
constexpr char kPromptWho[] = "RCDL GroundingDinoPrompt: ";

std::string trim(const std::string& s) {
  const char* ws = " \t\r\n";
  const std::size_t b = s.find_first_not_of(ws);
  if (b == std::string::npos) return std::string();
  const std::size_t e = s.find_last_not_of(ws);
  return s.substr(b, e - b + 1);
}

float sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}

// FNV-1a over the canonical phrase lines. The exporter computes the same
// bytes; it is an integrity check for the sidecar, not a signature.
std::uint64_t promptDigest(const std::vector<std::string>& labels, const std::vector<PhraseSpan>& spans) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::size_t i = 0; i < labels.size() && i < spans.size(); ++i) {
    const std::string line = std::to_string(spans[i].begin) + " " + std::to_string(spans[i].end) + " " + labels[i] + "\n";
    for (const unsigned char c : line) {
      h ^= c;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

}  // namespace

GroundingDinoPrompt GroundingDinoPrompt::fromFile(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw Error(-1, std::string(kPromptWho) + "cannot open prompt file: " + path);
  GroundingDinoPrompt p;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    const std::string s = trim(line);
    if (s.empty()) continue;
    if (s[0] == '#') {
      // Recognised headers bind the sidecar to the caption the model was
      // exported with. Other comments stay free-form.
      const std::string tokens_key = "# tokens:", digest_key = "# digest:";
      if (s.compare(0, tokens_key.size(), tokens_key) == 0) {
        std::istringstream ts(s.substr(tokens_key.size()));
        int n = 0;
        if (!(ts >> n) || n <= 0)
          throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) +
                              ": '# tokens:' needs a positive token count");
        if (p.tokens != 0 && p.tokens != n)
          throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) +
                              ": conflicting '# tokens:' headers");
        p.tokens = n;
      } else if (s.compare(0, digest_key.size(), digest_key) == 0) {
        const std::string hex = trim(s.substr(digest_key.size()));
        std::size_t used = 0;
        std::uint64_t d = 0;
        try {
          d = std::stoull(hex, &used, 16);
        } catch (const std::exception&) {
          used = 0;
        }
        if (hex.empty() || used != hex.size())
          throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) +
                              ": '# digest:' needs 64-bit hex");
        if (p.has_digest && p.digest != d)
          throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) +
                              ": conflicting '# digest:' headers");
        p.digest = d;
        p.has_digest = true;
      }
      continue;
    }
    std::istringstream ss(s);
    int begin = 0, end = 0;
    if (!(ss >> begin >> end))
      throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) +
                          ": expected '<begin> <end> <label>'");
    std::string label;
    std::getline(ss, label);
    label = trim(label);
    if (label.empty())
      throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) + ": the phrase has no label");
    if (begin < 0 || end <= begin)
      throw Error(-1, std::string(kPromptWho) + path + ":" + std::to_string(lineno) + ": bad token span " +
                          std::to_string(begin) + ".." + std::to_string(end));
    p.labels.push_back(label);
    p.spans.push_back({begin, end});
  }
  if (p.labels.empty()) throw Error(-1, std::string(kPromptWho) + "no phrases in " + path);
  if (p.has_digest && promptDigest(p.labels, p.spans) != p.digest)
    throw Error(-1, std::string(kPromptWho) + path + ": the prompt digest does not match its phrases — the sidecar was edited or is damaged");
  return p;
}

GroundingDinoPrompt GroundingDinoPrompt::fromList(std::vector<std::string> labels,
                                                  std::vector<PhraseSpan> spans) {
  GroundingDinoPrompt p;
  p.labels = std::move(labels);
  p.spans = std::move(spans);
  return p;
}

const std::string& GroundingDinoPrompt::label(int id) const {
  static const std::string kUnknown = "?";
  if (id < 0 || id >= static_cast<int>(labels.size())) return kUnknown;
  return labels[static_cast<std::size_t>(id)];
}

void GroundingDinoPrompt::requireWithin(int tokens) const {
  if (labels.empty())
    throw Error(-1, std::string(kWho) + "the prompt names no phrases — a prompt file holds one '<begin> <end> <label>' per phrase");
  if (labels.size() != spans.size())
    throw Error(-1, std::string(kWho) + std::to_string(labels.size()) + " labels but " + std::to_string(spans.size()) +
                        " token spans");
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const PhraseSpan& s = spans[i];
    if (s.begin < 0 || s.end <= s.begin || s.end > tokens)
      throw Error(-1, std::string(kWho) + "phrase '" + labels[i] + "' has token span " + std::to_string(s.begin) + ".." +
                          std::to_string(s.end) + " outside the model's " + std::to_string(tokens) +
                          " tokens — a prompt file from another prompt or build");
    if (this->tokens > 0 && s.end > this->tokens)
      throw Error(-1, std::string(kWho) + "phrase '" + labels[i] + "' has token span " + std::to_string(s.begin) + ".." +
                          std::to_string(s.end) + " outside the prompt's " + std::to_string(this->tokens) +
                          " caption tokens recorded in the sidecar");
  }
  if (this->tokens > tokens)
    throw Error(-1, std::string(kWho) + "the prompt sidecar records " + std::to_string(this->tokens) +
                        " caption tokens but the model has only " + std::to_string(tokens));
}

std::vector<Detection> decodeGroundingDino(const float* boxes, const float* logits, int queries, int tokens,
                                           const GroundingDinoPrompt& prompt, const GroundingDinoConfig& cfg,
                                           float img_w, float img_h) {
  std::vector<Detection> out;
  if (queries <= 0 || tokens <= 0 || img_w <= 0.0f || img_h <= 0.0f || cfg.max_dets <= 0) return out;
  const std::size_t phrases = prompt.labels.size();
  if (phrases == 0 || prompt.spans.size() != phrases) return out;
  for (int q = 0; q < queries; ++q) {
    const float* l = logits + static_cast<std::size_t>(q) * tokens;
    const float* b = boxes + static_cast<std::size_t>(q) * 4;
    for (std::size_t p = 0; p < phrases; ++p) {
      const int begin = std::min(std::max(prompt.spans[p].begin, 0), tokens);
      const int end = std::min(std::max(prompt.spans[p].end, 0), tokens);
      if (end <= begin) continue;
      float best = -std::numeric_limits<float>::infinity();
      for (int t = begin; t < end; ++t) {
        float v = l[t];
        if (cfg.apply_sigmoid) v = sigmoid(v);
        if (v > best) best = v;
      }
      // A token under text_thresh does not count for its phrase, and a phrase
      // under box_thresh is not a detection. Written with `>=` on purpose so
      // NaN never passes either.
      if (!(best >= cfg.text_thresh) || !(best >= cfg.box_thresh)) continue;
      const float cx = b[0] * img_w, cy = b[1] * img_h, hw = 0.5f * b[2] * img_w, hh = 0.5f * b[3] * img_h;
      Detection d;
      d.x1 = std::min(std::max(cx - hw, 0.0f), img_w);
      d.y1 = std::min(std::max(cy - hh, 0.0f), img_h);
      d.x2 = std::min(std::max(cx + hw, 0.0f), img_w);
      d.y2 = std::min(std::max(cy + hh, 0.0f), img_h);
      d.score = best;
      d.class_id = static_cast<int>(p);
      out.push_back(d);
    }
  }
  std::stable_sort(out.begin(), out.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
  if (out.size() > static_cast<std::size_t>(cfg.max_dets)) out.resize(static_cast<std::size_t>(cfg.max_dets));
  return out;
}

GroundingDinoDetector::GroundingDinoDetector(Engine& engine, GroundingDinoPrompt prompt, GroundingDinoConfig cfg)
    : engine_(engine), prompt_(std::move(prompt)), cfg_(cfg) {
  for (int i = 0; i < engine_.numOutputs(); ++i) {
    const std::vector<int> s = detail::logicalOutputShape(engine_, i);
    if (s.size() != 3 || s[0] != 1) continue;
    if (s[2] == 4 && boxes_out_ < 0)
      boxes_out_ = i;
    else if (logits_out_ < 0)
      logits_out_ = i;
  }
  if (boxes_out_ < 0 || logits_out_ < 0)
    throw Error(-1, std::string(kWho) +
                        "the model needs a [1, Q, 4] box output and a [1, Q, L] token-logit output");
  const std::vector<int> b = detail::logicalOutputShape(engine_, boxes_out_);
  const std::vector<int> l = detail::logicalOutputShape(engine_, logits_out_);
  if (b[1] != l[1])
    throw Error(-1, std::string(kWho) + "boxes " + detail::shapeStr(b) + " and logits " + detail::shapeStr(l) +
                        " answer different numbers of queries");
  queries_ = b[1];
  tokens_ = l[2];
  prompt_.requireWithin(tokens_);
}

std::vector<Detection> GroundingDinoDetector::postprocess(int src_w, int src_h) const {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL GroundingDinoDetector: the source image has no extent");
  std::vector<float> sb, sl;
  std::vector<int> shape;
  const float* b = detail::outputFloat(engine_, boxes_out_, sb, shape);
  const float* l = detail::outputFloat(engine_, logits_out_, sl, shape);
  if (prompt_.tokens > 0) {
    // The contrastive head fills padded tokens with a finite floor (-1e4) and
    // keeps real caption tokens in the model's normal logit range. Counting
    // the non-floor tokens of one query recovers the caption length baked into
    // this build, without needing metadata in the .rnpu file.
    int valid = 0;
    for (int t = 0; t < tokens_; ++t)
      if (std::isfinite(l[t]) && l[t] > -5000.0f) ++valid;
    if (valid != prompt_.tokens)
      throw Error(-1, std::string(kWho) + "the prompt sidecar records " + std::to_string(prompt_.tokens) +
                          " caption tokens but this model's logits have " + std::to_string(valid) +
                          " valid tokens — the sidecar belongs to another prompt or build");
  }
  return decodeGroundingDino(b, l, queries_, tokens_, prompt_, cfg_, static_cast<float>(src_w),
                             static_cast<float>(src_h));
}

}  // namespace rcdl
