// SPDX-License-Identifier: Apache-2.0
//
// Sage-Decision-1.5 models, C++: prompt format, answer-symbol codebook, marker logits and the
// request / response JSON of Shanghai AI Laboratory's Sage-Decision-1.5 inference.py.
//
// One prompt holds the state, the decision schema and an assistant JSON skeleton with one
// <decision> marker per field. The full-attention layers read the prompt without a causal mask
// (Model::encode's state -2: the Gated DeltaNet layers stay causal); the answer symbol's logits
// are read at the hidden position just before each marker, softmaxed over the field's candidate
// symbols, then temperature-scaled by the checkpoint's fitted temperature.
#include "rcdl/llm/sage.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json.h"
#include "json_text.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/tokenizer.h"
#include "rcdl/llm/vision.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(-1, "RCDL sage: " + what); }

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ── JSON values (json.h is read-only in spirit; these build the response) ──────────────

using json::Value;

Value jstr(std::string s) {
  Value v;
  v.type = Value::kString;
  v.str = std::move(s);
  return v;
}
Value jnum(double x, bool is_int = false) {
  Value v;
  v.type = Value::kNumber;
  v.num = x;
  v.is_int = is_int;
  return v;
}
Value jint(long long x) { return jnum(double(x), true); }
Value jobj() {
  Value v;
  v.type = Value::kObject;
  return v;
}

int whole(const Value& v, int lo, const std::string& what) {
  if (v.type != Value::kNumber || v.num < lo || v.num != std::floor(v.num) || v.num > 1e9)
    fail(what + " must be an integer >= " + std::to_string(lo));
  return int(v.num);
}

Value parse_json(const std::string& text, const std::string& what) {
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    fail(what + ": " + e.what());
  }
}

/// Python str() of a JSON scalar (what the reference's str(value) writes for string/number/
/// bool/null answers and option labels); containers keep their JSON text.
std::string py_scalar_string(const Value& v) {
  switch (v.type) {
    case Value::kString: return v.str;
    case Value::kNull: return "None";
    case Value::kBool: return v.b ? "True" : "False";
    case Value::kNumber: return json_text::pyNumber(v);
    default: return json_text::dumpJson(v);
  }
}

std::string lower_ascii(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  return s;
}

/// Object entries as Python's json.loads keeps them (last value of a repeated key, at the
/// key's first position).
std::vector<std::pair<std::string, const Value*>> object_entries(const Value& v) {
  std::vector<std::pair<std::string, const Value*>> out;
  for (const auto& kv : v.obj) {
    bool found = false;
    for (auto& e : out) {
      if (e.first == kv.first) {
        e.second = &kv.second;
        found = true;
        break;
      }
    }
    if (!found) out.emplace_back(kv.first, &kv.second);
  }
  return out;
}

/// json.dumps(v, ensure_ascii=False, indent=indent): the exact text Python's
/// compile_row() writes into the prompt (and the skeleton).
std::string py_dumps(const Value& v, int indent, int level = 0) {
  using T = Value;
  switch (v.type) {
    case T::kNull: return "null";
    case T::kBool: return v.b ? "true" : "false";
    case T::kNumber: return json_text::pyNumber(v);
    case T::kString: return json_text::dumpString(v.str);
    case T::kArray: {
      if (v.arr.empty()) return "[]";
      if (indent <= 0) return json_text::dumpJson(v);
      const std::string pad(size_t((level + 1) * indent), ' ');
      std::string o = "[\n";
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) o += ",\n";
        o += pad + py_dumps(v.arr[i], indent, level + 1);
      }
      o += "\n" + std::string(size_t(level * indent), ' ') + "]";
      return o;
    }
    case T::kObject: {
      const auto entries = object_entries(v);
      if (entries.empty()) return "{}";
      if (indent <= 0) return json_text::dumpJson(v);
      const std::string pad(size_t((level + 1) * indent), ' ');
      std::string o = "{\n";
      for (size_t i = 0; i < entries.size(); ++i) {
        if (i) o += ",\n";
        o += pad + json_text::dumpString(entries[i].first) + ": " + py_dumps(*entries[i].second, indent, level + 1);
      }
      o += "\n" + std::string(size_t(level * indent), ' ') + "}";
      return o;
    }
  }
  return "null";
}

std::string utf8_char(uint32_t cp) {
  std::string o;
  if (cp < 0x80) {
    o += char(cp);
  } else if (cp < 0x800) {
    o += char(0xC0 | (cp >> 6));
    o += char(0x80 | (cp & 0x3F));
  } else {
    o += char(0xE0 | (cp >> 12));
    o += char(0x80 | ((cp >> 6) & 0x3F));
    o += char(0x80 | (cp & 0x3F));
  }
  return o;
}

const char* kDefaultSystemPrompt =
    "You are a careful decision assistant. Use the state and decision schema in the user message "
    "to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, "
    "B, C, ...) from its listed options and return one valid JSON object mapping each field name "
    "to its chosen symbol. Use the field names and symbols exactly as given. Do not include "
    "explanations, Markdown, or extra text.";
const char* kAnswerSymbols = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const char* kDefaultNo = "The answer is no (negative, or disagree with the claim).";
const char* kDefaultYes = "The answer is yes (affirmative, or align with the claim).";

struct Option {
  std::string value, description;
};

bool is_finite_number(const std::string& s) {
  // strtod also accepts C hexadecimal floats. They are not decimal score labels.
  if (s.empty() || s.find_first_of("xX") != std::string::npos) return false;
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(s.c_str(), &end);
  return end == s.c_str() + s.size() && std::isfinite(v);
}

bool python_truthy(const Value& v) {
  switch (v.type) {
    case Value::kNull: return false;
    case Value::kBool: return v.b;
    case Value::kNumber: return v.num != 0;
    case Value::kString: return !v.str.empty();
    case Value::kArray: return !v.arr.empty();
    case Value::kObject: return !v.obj.empty();
  }
  return false;
}

// softmax(log(softmax(x)) / temperature) is softmax(x / temperature).
// Scale the logits directly: a small probability lost to float underflow in
// the first softmax might be significant after temperature scaling.
std::vector<double> calibrated(const std::vector<float>& logits, double temperature) {
  const double mx = *std::max_element(logits.begin(), logits.end());
  std::vector<double> p(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) fail("the model gave a logit that is no number");
    p[i] = std::exp((double(logits[i]) - mx) / temperature);
    sum += p[i];
  }
  for (double& x : p) x /= sum;
  return p;
}

size_t argmax_label(const std::vector<Option>& options, const std::vector<double>& p) {
  size_t best = 0;
  for (size_t i = 1; i < p.size(); ++i) {
    if (p[i] > p[best] || (p[i] == p[best] && options[i].value < options[best].value)) best = i;
  }
  return best;
}

std::vector<Option> question_options(const Value& question, const std::string& kind) {
  const Value* crit = question.find("criteria");
  std::vector<Option> out;
  if (kind == "choice") {
    for (const auto& kv : object_entries(*crit)) out.push_back({kv.first, py_scalar_string(*kv.second)});
  } else if (kind == "score") {
    if (crit->type == Value::kArray) {
      for (size_t i = 0; i < crit->arr.size(); ++i)
        out.push_back({std::to_string(i), py_scalar_string(crit->arr[i])});
    } else {
      for (const auto& kv : object_entries(*crit)) out.push_back({kv.first, py_scalar_string(*kv.second)});
    }
  } else {  // noul
    std::string no = kDefaultNo, yes = kDefaultYes;
    bool have_no = false, have_yes = false;
    if (crit && crit->type == Value::kObject) {
      for (const auto& kv : object_entries(*crit)) {
        const std::string k = lower_ascii(kv.first);
        if (!have_yes && (k == "yes" || k == "true" || k == "1")) {
          yes = py_scalar_string(*kv.second);
          have_yes = true;
        }
        if (!have_no && (k == "no" || k == "false" || k == "0")) {
          no = py_scalar_string(*kv.second);
          have_no = true;
        }
      }
    }
    out.push_back({"no", no});
    out.push_back({"yes", yes});
  }
  return out;
}

}  // namespace

struct SageDecider::Impl {
  std::string dir, model_name, attention_mode, system_prompt, marker_token, option_token;
  bool bidirectional = false;
  double temperature_ = 1.0;
  int capacity_ = 0, marker_id_ = -1;
  mutable Model model_;
  Tokenizer tok_;
  std::optional<VisionEncoder> vision_;  // model.json's "vision" block, when the folder has one
  std::vector<std::string> symbols_;
  std::vector<int32_t> symbol_ids_;

  Impl(std::unique_ptr<Model> model, Tokenizer tok) : model_(std::move(*model)), tok_(std::move(tok)) {}

  struct PreparedImage {
    int height = 0, width = 0, tokens = 0;
    std::vector<float> rows;
  };

  void validate_request(const Value& req) const {
    if (req.type != Value::kObject || req.find("state") == nullptr)
      fail("Supply a JSON object containing state and questions.");
    if (const Value* imgs = req.find("images")) {
      if (imgs->type != Value::kArray && python_truthy(*imgs))
        fail("Images must be a list of local file paths.");
      if (imgs->type == Value::kArray) {
        for (const Value& im : imgs->arr) {
          if (im.type == Value::kString) {
            if (im.str.empty()) fail("Images must be nonempty local file paths.");
          } else if (im.type == Value::kObject) {
            const Value* u = im.find("url");
            const Value* p = im.find("path");
            const Value* chosen = nullptr;
            if (u && python_truthy(*u)) chosen = u;
            else if (p && python_truthy(*p)) chosen = p;
            if (!chosen || chosen->type != Value::kString || chosen->str.empty())
              fail("Image entries must provide a nonempty url or path.");
          } else {
            fail("Images must be nonempty local file paths.");
          }
        }
      }
    }
    const Value* qs = req.find("questions");
    if (!qs || qs->type != Value::kObject || qs->obj.empty())
      fail("Supply at least one question in questions.");
    for (const auto& kv : object_entries(*qs)) {
      if (kv.first.empty()) fail("Question names must be nonempty strings.");
      const Value& q = *kv.second;
      const Value* tv = q.type == Value::kObject ? q.find("type") : nullptr;
      if (!tv || tv->type != Value::kString ||
          (tv->str != "choice" && tv->str != "score" && tv->str != "noul"))
        fail("Question type must be choice, score, or noul.");
      const std::string& kind = tv->str;
      const Value* crit = q.find("criteria");
      if (kind == "choice" && (!crit || crit->type != Value::kObject))
        fail("Choice criteria must be an object.");
      if (kind == "score") {
        if (!crit || (crit->type != Value::kArray && crit->type != Value::kObject))
          fail("Score criteria must be a list or object.");
        if (crit->type == Value::kObject)
          for (const auto& c : object_entries(*crit))
            if (!is_finite_number(c.first)) fail("Score option keys must be finite numbers.");
      }
      if (kind != "noul") {
        const size_t n = crit->type == Value::kObject ? object_entries(*crit).size() : crit->arr.size();
        if (n < 1 || n > size_t(capacity_))
          fail("Supply 1-" + std::to_string(capacity_) + " options.");
      }
    }
  }

  std::string image_text(const Value& v, size_t index) const {
    if (v.type == Value::kString) return v.str;
    if (v.type == Value::kObject) {
      const Value* u = v.find("url");
      const Value* p = v.find("path");
      if (u && python_truthy(*u)) return u->str;
      if (p && python_truthy(*p)) return p->str;
    }
    fail("image " + std::to_string(index + 1) + " has no url or path");
  }

  std::vector<PreparedImage> prepare_images(const std::vector<Value>& values) const {
    if (!vision_) fail("this model folder has no vision tower: it reads text only");
    std::vector<PreparedImage> out;
    out.reserve(values.size());
    for (size_t k = 0; k < values.size(); ++k) {
      const std::string ref = image_text(values[k], k);
      std::vector<uint8_t> bytes;
      try {
        if (ref.rfind("data:", 0) == 0) {
          bytes = decodeBase64(ref);
        } else {
          std::ifstream f(ref, std::ios::binary);
          if (f) {
            bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
          } else {
            bytes = decodeBase64(ref);
          }
        }
      } catch (const std::exception& e) {
        fail("image " + std::to_string(k + 1) + " is not a readable image (" + e.what() + ")");
      }
      RgbImage img;
      try {
        img = decodeImage(bytes.data(), bytes.size());
      } catch (const std::exception& e) {
        fail("image " + std::to_string(k + 1) + " is not a readable image (" + e.what() + ")");
      }
      PreparedImage p;
      vision_->targetSize(img.height, img.width, &p.height, &p.width);
      const RgbImage prep = resizeBicubic(img, p.height, p.width);
      p.tokens = vision_->tokens(p.height, p.width);
      p.rows = vision_->embed(prep.rgb.data(), p.height, p.width);
      if (p.rows.size() != size_t(p.tokens) * size_t(model_.info().hidden))
        fail("the vision encoder's rows are not of this language model's width");
      out.push_back(std::move(p));
    }
    return out;
  }

  std::string prompt_text(const Value& req, size_t n_images, std::vector<std::vector<Option>>* all_options,
                          std::vector<std::string>* fields) const {
    const Value* state = req.find("state");
    const Value* qs = req.find("questions");
    std::vector<std::string> schema;
    Value skeleton = jobj();
    all_options->clear();
    fields->clear();
    for (const auto& kv : object_entries(*qs)) {
      const std::string& field = kv.first;
      const Value& q = *kv.second;
      const std::string kind = q.at("type").string();
      std::vector<Option> opts = question_options(q, kind);
      if (opts.empty()) fail("question " + field + " has no options");
      if (opts.size() > symbols_.size())
        fail("At most " + std::to_string(symbols_.size()) + " single-token answer symbols are supported");
      const Value* iv = q.find("instructions");
      const std::string instructions = iv ? py_scalar_string(*iv) : "";
      schema.push_back(field + ": " + instructions);
      for (size_t i = 0; i < opts.size(); ++i) {
        const std::string sym = symbols_[i];
        schema.push_back("    " + sym + " = " + opts[i].value + ": " + opts[i].description);
      }
      fields->push_back(field);
      all_options->push_back(std::move(opts));
      skeleton.obj.emplace_back(field, jstr(marker_token));
    }
    std::string schema_text;
    for (size_t i = 0; i < schema.size(); ++i) {
      if (i) schema_text += "\n";
      schema_text += schema[i];
    }
    const std::string state_text = py_dumps(*state, 2);
    const std::string user_text =
        "Return one answer for every field using the supplied answer symbols.\n\n## State\n" + state_text +
        "\n## Decision schema\n" + schema_text;
    if (user_text.find(marker_token) != std::string::npos ||
        user_text.find(option_token) != std::string::npos)
      fail("Reserved decision marker appears in input evidence");
    std::string user_content;
    if (n_images > 0) {
      if (!vision_) fail("this model folder has no vision tower: it reads text only");
      for (size_t k = 0; k < n_images; ++k)
        user_content += "Picture " + std::to_string(k + 1) + ": " + vision_->placeholder();
    }
    user_content += user_text;
    const std::string system = json_text::strip(system_prompt);
    const std::string user = json_text::strip(user_content);
    const std::string asst = json_text::strip(py_dumps(skeleton, 4));
    return "<|im_start|>system\n" + system + "<|im_end|>\n" +
           "<|im_start|>user\n" + user + "<|im_end|>\n" +
           "<|im_start|>assistant\n<think>\n\n</think>\n\n" + asst + "<|im_end|>\n";
  }

  std::string decide(const std::string& request_json) {
    const Value req = parse_json(request_json, "request");
    validate_request(req);
    const Value* imgs = req.find("images");
    const std::vector<Value> image_values =
        imgs && imgs->type == Value::kArray ? imgs->arr : std::vector<Value>{};
    std::vector<std::vector<Option>> all_options;
    std::vector<std::string> fields;
    const std::string prompt = prompt_text(req, image_values.size(), &all_options, &fields);

    const std::vector<int> raw = tok_.encode(prompt);
    if (raw.size() > size_t(model_.info().max_context))
      fail("Example has " + std::to_string(raw.size()) + " tokens, above max_length " +
           std::to_string(model_.info().max_context) + "; truncation is forbidden");
    std::vector<PreparedImage> images;
    if (!image_values.empty()) images = prepare_images(image_values);

    std::vector<int32_t> ids;
    std::vector<float> rows;
    std::vector<int32_t> pos3;
    bool has_pos3 = false;
    if (images.empty()) {
      ids.assign(raw.begin(), raw.end());
    } else {
      const int pad = vision_->imageToken();
      int cur = 0;
      size_t k = 0;
      for (const int t : raw) {
        if (t != pad) {
          ids.push_back(t);
          pos3.push_back(cur);
          pos3.push_back(cur);
          pos3.push_back(cur);
          ++cur;
          continue;
        }
        if (k >= images.size()) fail("the prompt has more image markers than the request's images");
        const PreparedImage& im = images[k];
        const int32_t key = int32_t(-1 - int(k));
        for (int i = 0; i < im.tokens; ++i) ids.push_back(key);
        rows.insert(rows.end(), im.rows.begin(), im.rows.end());
        const std::vector<int32_t> pos = vision_->positions(im.height, im.width, cur);
        pos3.insert(pos3.end(), pos.begin(), pos.end());
        int32_t mx = cur - 1;
        for (const int32_t v : pos) mx = std::max(mx, v);
        cur = mx + 1;
        ++k;
      }
      if (k != images.size())
        fail("the prompt holds " + std::to_string(k) + " image marker(s) for " +
             std::to_string(images.size()) + " images");
      has_pos3 = true;
    }

    std::vector<int32_t> want;
    for (size_t i = 0; i < ids.size(); ++i)
      if (ids[i] == marker_id_) {
        if (i == 0) fail("Decision marker count or position mismatch");
        want.push_back(int32_t(i - 1));
      }
    if (want.size() != fields.size()) fail("Decision marker count or position mismatch");
    const int n = int(ids.size());
    if (n > model_.info().max_context)
      fail("Example has " + std::to_string(n) + " tokens, above max_length " +
           std::to_string(model_.info().max_context) + "; truncation is forbidden");

    const int H = model_.info().hidden;
    std::vector<float> hidden(fields.size() * size_t(H));
    const auto t0 = std::chrono::steady_clock::now();
    model_.encode(ids.data(), n, rows.empty() ? nullptr : rows.data(), bidirectional ? -2 : -1, nullptr,
                  want.data(), int(want.size()), hidden.data(), has_pos3 ? pos3.data() : nullptr);
    std::vector<std::vector<double>> scaled(fields.size());
    for (size_t j = 0; j < fields.size(); ++j) {
      const size_t k = all_options[j].size();
      std::vector<float> logits(k);
      model_.tokenLogits(&hidden[j * size_t(H)], 1, symbol_ids_.data(), int(k), logits.data());
      scaled[j] = calibrated(logits, temperature_);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double inference_ms = std::round(ms * 100.0) / 100.0;

    Value answers = jobj();
    for (size_t j = 0; j < fields.size(); ++j) {
      const Value* q = req.find("questions")->find(fields[j]);
      const std::string kind = q ? q->at("type").string() : "choice";
      const auto& opts = all_options[j];
      const auto& probs = scaled[j];
      const size_t best = argmax_label(opts, probs);
      Value probs_obj = jobj();
      for (size_t i = 0; i < opts.size(); ++i) probs_obj.obj.emplace_back(opts[i].value, jnum(probs[i]));
      Value ans = jobj();
      ans.obj.emplace_back("type", jstr(kind));
      ans.obj.emplace_back("probabilities", std::move(probs_obj));
      ans.obj.emplace_back("confidence", jnum(probs[best]));
      if (kind == "noul") {
        size_t yi = 0;
        for (size_t i = 0; i < opts.size(); ++i)
          if (opts[i].value == "yes") yi = i;
        ans.obj.emplace_back("noul", jnum(probs[yi]));
      } else if (kind == "score") {
        double score = 0;
        for (size_t i = 0; i < opts.size(); ++i) score += std::strtod(opts[i].value.c_str(), nullptr) * probs[i];
        if (!std::isfinite(score)) fail("weighted score is not finite");
        ans.obj.emplace_back("score", jnum(score));
        Value legend = jobj();
        for (const auto& o : opts) legend.obj.emplace_back(o.value, jstr(o.description));
        ans.obj.emplace_back("legend", std::move(legend));
      } else {
        ans.obj.emplace_back("choice", jstr(opts[best].value));
      }
      ans.obj.emplace_back("source", jstr("local"));
      ans.obj.emplace_back("decision", jstr(opts[best].value));
      answers.obj.emplace_back(fields[j], std::move(ans));
    }

    Value usage = jobj();
    usage.obj.emplace_back("input_tokens", jint(n));
    usage.obj.emplace_back("output_tokens", jint(static_cast<long long>(fields.size())));
    usage.obj.emplace_back("decision_count", jint(static_cast<long long>(fields.size())));
    Value timing = jobj();
    timing.obj.emplace_back("inference_ms", jnum(inference_ms));
    Value calibration = jobj();
    calibration.obj.emplace_back("method", jstr("temperature-scaling"));
    calibration.obj.emplace_back("temperature", jnum(temperature_));
    Value resp = jobj();
    resp.obj.emplace_back("answers", std::move(answers));
    resp.obj.emplace_back("usage", std::move(usage));
    resp.obj.emplace_back("timing", std::move(timing));
    resp.obj.emplace_back("calibration", std::move(calibration));
    resp.obj.emplace_back("model", jstr(model_name));
    resp.obj.emplace_back("backend", jstr("rcdl"));
    resp.obj.emplace_back("attention_mode", jstr(attention_mode));
    return json_text::dumpJson(resp);
  }
};

SageDecider::SageDecider(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
SageDecider::SageDecider(SageDecider&&) noexcept = default;
SageDecider& SageDecider::operator=(SageDecider&&) noexcept = default;
SageDecider::~SageDecider() = default;

bool isSageDecisionModel(const std::string& model_dir) {
  try {
    const Value m = json::parse(read_file(model_dir + "/model.json"));
    const Value* dec = m.find("decision");
    if (!dec || dec->type != Value::kObject) return false;
    const Value* fmt = dec->find("format");
    return fmt && fmt->type == Value::kString && fmt->str == "sage-decision-1.5";
  } catch (...) {
    return false;
  }
}

SageDecider SageDecider::load(const std::string& model_dir, const LoadOptions& options) {
  const Value m = parse_json(read_file(model_dir + "/model.json"), model_dir + "/model.json");
  const Value* dec = m.find("decision");
  if (!dec || dec->type != Value::kObject)
    fail(model_dir + ": model.json has no \"decision\" block (not a converted Sage-Decision model)");
  const Value* fmt = dec->find("format");
  if (!fmt || fmt->type != Value::kString || fmt->str != "sage-decision-1.5")
    fail(model_dir + ": model.json's decision block is not Sage-Decision-1.5");
  auto model = std::make_unique<Model>(Model::load(model_dir, options));
  Tokenizer tok = Tokenizer::loadModel(model_dir);
  auto impl = std::make_unique<Impl>(std::move(model), std::move(tok));
  impl->dir = model_dir;
  {
    const size_t slash = model_dir.find_last_of('/');
    impl->model_name = slash == std::string::npos ? model_dir : model_dir.substr(slash + 1);
  }
  if (const Value* v = dec->find("model"); v && v->type == Value::kString && !v->str.empty())
    impl->model_name = v->str;
  if (const Value* v = dec->find("prompt_attention")) {
    if (v->type != Value::kString) fail("model.json: decision.prompt_attention must be a string");
    impl->attention_mode = v->str;
    if (v->str == "noncausal_full_attention" || v->str == "bidirectional") impl->bidirectional = true;
    else if (v->str == "causal") impl->bidirectional = false;
    else fail("model.json: unknown decision.prompt_attention \"" + v->str + "\"");
  } else {
    impl->attention_mode = "noncausal_full_attention";
    impl->bidirectional = true;
  }
  if (const Value* v = dec->find("temperature")) {
    if (v->type != Value::kNumber || !std::isfinite(v->num) || v->num <= 0)
      fail("model.json: decision.temperature must be a positive number");
    impl->temperature_ = v->num;
  } else {
    fail("model.json: decision.temperature missing");
  }
  impl->capacity_ = whole(dec->at("codebook_capacity"), 1, "model.json: decision.codebook_capacity");
  if (const Value* v = dec->find("system_prompt")) {
    if (v->type != Value::kString) fail("model.json: decision.system_prompt must be a string");
    impl->system_prompt = v->str;
  } else {
    impl->system_prompt = kDefaultSystemPrompt;
  }
  if (const Value* v = dec->find("marker_token")) {
    if (v->type != Value::kString || v->str.empty()) fail("model.json: decision.marker_token must be a string");
    impl->marker_token = v->str;
  } else {
    impl->marker_token = "<decision>";
  }
  if (const Value* v = dec->find("option_token")) {
    if (v->type != Value::kString || v->str.empty()) fail("model.json: decision.option_token must be a string");
    impl->option_token = v->str;
  } else {
    impl->option_token = "<decision_option>";
  }
  if (const Value* vis = m.find("vision"); vis && vis->type == Value::kObject)
    impl->vision_.emplace(VisionEncoder::load(model_dir, options.npu_core));

  impl->marker_id_ = impl->tok_.tokenToId(impl->marker_token);
  if (impl->marker_id_ < 0 || impl->marker_id_ >= impl->model_.info().vocab)
    fail("tokenizer: the decision marker " + impl->marker_token + " is not in the model vocabulary");
  if (const Value* id = dec->find("marker_token_id"); id && id->integer() != impl->marker_id_)
    fail("model.json: decision.marker_token_id disagrees with the tokenizer");

  // Answer codebook: the 62 ASCII symbols, then single-token CJK characters until capacity.
  std::unordered_set<int32_t> seen;
  auto add_symbol = [&](const std::string& s) {
    const std::vector<int> one = impl->tok_.encode(s);
    if (one.size() != 1) fail("tokenizer: the answer symbol \"" + s + "\" is not a single token");
    const int32_t id = one[0];
    if (id < 0 || id >= impl->model_.info().vocab) fail("tokenizer: answer symbol outside the model vocabulary");
    if (!seen.insert(id).second) fail("tokenizer: answer symbols share token id " + std::to_string(id));
    impl->symbols_.push_back(s);
    impl->symbol_ids_.push_back(id);
  };
  for (const char* p = kAnswerSymbols; *p; ++p) add_symbol(std::string(1, *p));
  for (uint32_t cp = 0x4E00; cp < 0xA000 && int(impl->symbols_.size()) < impl->capacity_; ++cp) {
    const std::string s = utf8_char(cp);
    const std::vector<int> one = impl->tok_.encode(s);
    if (one.size() == 1) add_symbol(s);
  }
  if (int(impl->symbols_.size()) < impl->capacity_)
    fail("tokenizer: insufficient single-token answer symbols: found " + std::to_string(impl->symbols_.size()) +
         ", need " + std::to_string(impl->capacity_));
  return SageDecider(std::move(impl));
}

std::string SageDecider::decide(const std::string& request_json) { return p_->decide(request_json); }

}  // namespace rcdl::llm
