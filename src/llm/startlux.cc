// SPDX-License-Identifier: Apache-2.0
//
// StartLux-Decision models, C++: prompt format, letter read-out, knock-out choice lists,
// AutoThink thoughts, and the /v1/systemone JSON in and out. The reference is
// StartLuxLabs/StartLux-Decision (startlux_decide/{prompt,readout,pipeline,modelcfg}.py);
// the prompt template is the model's qwen3.5 chat template, which ChatFormat renders
// identically.
#include "rcdl/llm/startlux.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/chat_format.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/llm/tokenizer.h"
#include "rcdl/llm/vision.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("RCDL startlux: " + what); }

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
Value jnull() { return Value(); }
Value jarr() {
  Value v;
  v.type = Value::kArray;
  return v;
}
Value jobj() {
  Value v;
  v.type = Value::kObject;
  return v;
}

std::string py_float(double x) {
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, x);
  if (r.ec != std::errc()) {
    std::snprintf(buf, sizeof buf, "%.17g", x);
    return buf;
  }
  std::string s(buf, r.ptr);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos &&
      s.find("inf") == std::string::npos && s.find("nan") == std::string::npos)
    s += ".0";
  return s;
}

std::string py_number(const Value& v) {
  if (v.is_int && std::fabs(v.num) < 9.0e18) {
    char buf[32];
    if (v.num == 0) return "0";
    std::snprintf(buf, sizeof buf, "%.0f", v.num);
    return buf;
  }
  return py_float(v.num);
}

std::string dump_string(const std::string& s) {
  std::string o = "\"";
  for (const unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += char(c);
        }
    }
  }
  return o + "\"";
}

std::string dump_json(const Value& v) {
  switch (v.type) {
    case Value::kNull: return "null";
    case Value::kBool: return v.b ? "true" : "false";
    case Value::kNumber: return py_number(v);
    case Value::kString: return dump_string(v.str);
    case Value::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) o += (i ? ", " : "") + dump_json(v.arr[i]);
      return o + "]";
    }
    case Value::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i)
        o += (i ? ", " : "") + dump_string(v.obj[i].first) + ": " + dump_json(v.obj[i].second);
      return o + "}";
    }
  }
  return "null";
}

Value parse_json(const std::string& text, const std::string& what) {
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    fail(what + ": " + e.what());
  }
}

std::string py_scalar_string(const Value& v) {
  switch (v.type) {
    case Value::kString: return v.str;
    case Value::kNull: return "None";
    case Value::kBool: return v.b ? "True" : "False";
    case Value::kNumber: return py_number(v);
    default: return dump_json(v);
  }
}

// ── small text helpers (the reference's str.strip, _norm, _BARE) ─────────────────────────

bool is_ascii_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string trim_ws(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && is_ascii_ws(s[a])) ++a;
  while (b > a && is_ascii_ws(s[b - 1])) --b;
  return s.substr(a, b - a);
}

std::string norm_id(const std::string& s) {
  std::string o;
  bool pending_space = false;
  for (const char c : s) {
    if (c == '_' || c == '-' || is_ascii_ws(c)) {
      pending_space = true;
      continue;
    }
    if (pending_space && !o.empty()) o += ' ';
    pending_space = false;
    o += (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
  }
  return o;
}

bool ieq_prefix(const std::string& s, const char* pre) {
  const size_t n = std::strlen(pre);
  if (s.size() < n) return false;
  for (size_t i = 0; i < n; ++i) {
    const char a = s[i], b = pre[i];
    const char la = (a >= 'A' && a <= 'Z') ? char(a - 'A' + 'a') : a;
    if (la != b) return false;
  }
  return true;
}

bool bare_id(const std::string& s) {
  auto tail = [&](size_t i) {
    if (i < s.size() && (s[i] == ')' || s[i] == '.')) ++i;
    return i == s.size();
  };
  {
    size_t i = 0;
    if (i < s.size() && s[i] == '(') ++i;
    if (i < s.size() && std::isalpha(static_cast<unsigned char>(s[i]))) {
      if (tail(i + 1)) return true;
    }
    size_t j = i;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    if (j > i && j - i <= 3 && tail(j)) return true;
  }
  for (const char* pre : {"option", "opt"}) {
    if (!ieq_prefix(s, pre)) continue;
    size_t i = std::strlen(pre);
    if (i < s.size() && (s[i] == ' ' || s[i] == '_')) ++i;
    size_t j = i;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    if (j > i && j - i <= 3 && j == s.size()) return true;
  }
  return false;
}

// ── the prompt format (prompt.py) ──────────────────────────────────────────────────────

const char* kSystem =
    "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.";
const char* kNoulInstructions = "Which answer fits the evidence?";
const char* kNoneOption = "None of the above";
constexpr int kMaxOptions = 26, kMaxLevels = 10, kAnnotateMin = 8;

Value annotate_indices(const Value& x) {
  if (x.type == Value::kArray) {
    Value out = jarr();
    const bool long_array = x.arr.size() >= size_t(kAnnotateMin);
    for (size_t i = 0; i < x.arr.size(); ++i) {
      const Value& e = x.arr[i];
      Value a = annotate_indices(e);
      if (long_array) {
        Value w = jobj();
        w.obj.emplace_back("_index", jint(static_cast<long long>(i)));
        if (e.type == Value::kObject) {
          for (auto& kv : a.obj) w.obj.emplace_back(kv.first, kv.second);
        } else {
          w.obj.emplace_back("value", std::move(a));
        }
        out.arr.push_back(std::move(w));
      } else {
        out.arr.push_back(std::move(a));
      }
    }
    return out;
  }
  if (x.type == Value::kObject) {
    Value out = jobj();
    for (const auto& kv : x.obj) out.obj.emplace_back(kv.first, annotate_indices(kv.second));
    return out;
  }
  return x;
}

std::string state_text(const Value& state) {
  if (state.type == Value::kString) return state.str;
  if (state.type == Value::kNull || (state.type == Value::kArray && state.arr.empty()) ||
      (state.type == Value::kObject && state.obj.empty()))
    return "";
  return dump_json(annotate_indices(state));
}

std::optional<std::string> value_text(const Value& v) {
  if (v.type == Value::kNull) return std::nullopt;
  const std::string s = trim_ws(v.type == Value::kString ? v.str : dump_json(v));
  if (s.empty()) return std::nullopt;
  return s;
}

struct Option {
  std::string id;
  std::optional<std::string> criterion;
};
struct Row {
  std::string type, state, instructions;
  std::vector<Option> options;
  bool none_option = false;
  std::vector<Value> levels;  // score: raw level descriptions for "legend"
};

std::vector<std::string> score_keys(const Value& criteria) {
  std::vector<std::string> keys;
  bool numeric = true;
  for (const auto& kv : criteria.obj) {
    keys.push_back(kv.first);
    char* end = nullptr;
    const std::string& k = kv.first;
    std::strtod(k.c_str(), &end);
    if (k.empty() || end != k.c_str() + k.size() || std::isnan(std::strtod(k.c_str(), nullptr))) numeric = false;
  }
  if (numeric) std::stable_sort(keys.begin(), keys.end(), [](const std::string& a, const std::string& b) {
    return std::strtod(a.c_str(), nullptr) < std::strtod(b.c_str(), nullptr);
  });
  return keys;
}

// The choice's options as (id, description) in order, from "criteria" or "options".
std::vector<std::pair<std::string, std::optional<std::string>>> choice_pairs(const Value& spec) {
  const Value* crit = spec.find("criteria");
  if (!crit) crit = spec.find("options");
  if (!crit || crit->type == Value::kNull) fail("a choice question needs criteria");
  std::vector<std::pair<std::string, std::optional<std::string>>> out;
  if (crit->type == Value::kObject) {
    for (const auto& kv : crit->obj) out.emplace_back(kv.first, value_text(kv.second));
  } else if (crit->type == Value::kArray) {
    for (const Value& c : crit->arr) out.emplace_back(py_scalar_string(c), std::nullopt);
  } else {
    fail("a choice question needs criteria: {option: description} or a list of options");
  }
  return out;
}

Row build_row(const std::string& state_text_value, const Value& spec,
              const std::vector<std::pair<std::string, std::optional<std::string>>>* override_choice,
              bool allow_none) {
  Row row;
  row.state = state_text_value;
  if (spec.type != Value::kObject) fail("a question must be an object");
  std::string t = "choice";
  if (const Value* tv = spec.find("type")) {
    if (tv->type != Value::kString) fail("question type must be a string");
    t = tv->str;
    if (t == "bool") t = "noul";
  }
  if (t != "choice" && t != "noul" && t != "score") fail("unknown question type \"" + t + "\"");
  row.type = t;

  const Value* insv = spec.find("instructions");
  if (!insv) insv = spec.find("question");
  std::string ins;
  if (insv && insv->type != Value::kNull) {
    const std::string raw = insv->type == Value::kString ? insv->str : dump_json(*insv);
    ins = trim_ws(raw);
  }
  if (t == "noul" && ins.empty()) ins = kNoulInstructions;
  if (t != "noul" && ins.empty()) fail("instructions are required for choice and score questions");
  row.instructions = ins;

  if (t == "choice") {
    const auto pairs = override_choice ? *override_choice : choice_pairs(spec);
    for (const auto& p : pairs) row.options.push_back({p.first, p.second});
    if (allow_none) {
      for (const auto& o : row.options)
        if (norm_id(o.id) == norm_id(kNoneOption))
          fail(std::string("allow_none adds the option \"") + kNoneOption + "\": remove that option or leave allow_none out");
      row.options.push_back({kNoneOption, std::nullopt});
      row.none_option = true;
    }
  } else if (t == "score") {
    const Value* crit = spec.find("criteria");
    if (!crit) crit = spec.find("options");
    if (!crit || crit->type == Value::kNull) fail("a score question needs criteria: a list of levels");
    if (crit->type == Value::kObject) {
      for (const std::string& k : score_keys(*crit)) {
        const Value& lv = crit->at(k);
        row.options.push_back({std::to_string(row.options.size()), value_text(lv)});
        row.levels.push_back(lv);
      }
    } else if (crit->type == Value::kArray) {
      for (const Value& lv : crit->arr) {
        row.options.push_back({std::to_string(row.options.size()), value_text(lv)});
        row.levels.push_back(lv);
      }
    } else {
      fail("a score question needs criteria: a list of levels");
    }
  } else {  // noul
    const Value* crit = spec.find("criteria");
    if (!crit) crit = spec.find("options");
    const Value* tr = crit && crit->type == Value::kObject ? crit->find("true") : nullptr;
    const Value* fa = crit && crit->type == Value::kObject ? crit->find("false") : nullptr;
    row.options.push_back({"true", tr && tr->type != Value::kNull ? value_text(*tr) : std::nullopt});
    row.options.push_back({"false", fa && fa->type != Value::kNull ? value_text(*fa) : std::nullopt});
  }

  // validate_row
  if (row.options.size() < 2 || row.options.size() > size_t(kMaxOptions))
    fail("a question needs 2 to 26 options in one pass, got " + std::to_string(row.options.size()));
  std::vector<std::string> ids;
  for (const auto& o : row.options) {
    if (trim_ws(o.id).empty() || o.id.size() > 200 || o.id.find('\n') != std::string::npos ||
        o.id.find('\r') != std::string::npos)
      fail("bad option id \"" + o.id + "\"");
    if (std::find(ids.begin(), ids.end(), o.id) != ids.end()) fail("duplicate option id");
    ids.push_back(o.id);
  }
  if (t == "noul" && !(ids.size() == 2 && ids[0] == "true" && ids[1] == "false"))
    fail("yes/no options must be 'true' and 'false'");
  if (t == "score" && (row.options.size() < 2 || row.options.size() > size_t(kMaxLevels)))
    fail("a score question needs 2 to 10 levels");
  return row;
}

std::vector<std::string> option_lines(const Row& row) {
  const size_t n = row.options.size();
  const size_t extra = row.none_option ? n - 1 : SIZE_MAX;
  const size_t listed = row.none_option ? n - 1 : n;
  bool hide = row.type == "choice" && listed > 0;
  for (size_t i = 0; i < listed && hide; ++i)
    if (!bare_id(row.options[i].id) || !row.options[i].criterion) hide = false;
  std::vector<std::string> lines;
  for (size_t k = 0; k < n; ++k) {
    const Option& o = row.options[k];
    const std::string name = row.type == "noul" ? (o.id == "true" ? "yes" : "no") : o.id;
    std::string body;
    if (hide && k != extra) {
      body = *o.criterion;
    } else if (!o.criterion || trim_ws(*o.criterion).empty() || norm_id(*o.criterion) == norm_id(name)) {
      body = name;
    } else {
      body = name + ": " + *o.criterion;
    }
    lines.push_back(std::string(1, char('A' + k)) + ") " + body);
  }
  return lines;
}

std::vector<ChatMessage> messages_of(const Row& row) {
  const std::string state = trim_ws(row.state).empty() ? "(none)" : row.state;
  std::string content = "Evidence:\n" + state + "\n\nQuestion: " + trim_ws(row.instructions) + "\nOptions:\n";
  const auto lines = option_lines(row);
  for (size_t i = 0; i < lines.size(); ++i) content += (i ? "\n" : "") + lines[i];
  std::vector<ChatMessage> msgs;
  ChatMessage s, u;
  s.role = "system";
  s.content = kSystem;
  u.role = "user";
  u.content = std::move(content);
  msgs.push_back(std::move(s));
  msgs.push_back(std::move(u));
  return msgs;
}

// ── read-out math (readout.py) ─────────────────────────────────────────────────────────

std::vector<double> softmax_temp(const std::vector<double>& z, double temperature) {
  const double m = *std::max_element(z.begin(), z.end());
  std::vector<double> e(z.size());
  double s = 0;
  for (size_t i = 0; i < z.size(); ++i) s += (e[i] = std::exp((z[i] - m) / temperature));
  for (double& x : e) x /= s;
  return e;
}

std::vector<double> retemper(const std::vector<double>& p, double temperature, double think_temperature) {
  std::vector<double> q(p.size());
  double s = 0;
  for (size_t i = 0; i < p.size(); ++i) s += (q[i] = std::pow(std::max(p[i], 1e-300), temperature / think_temperature));
  for (double& x : q) x /= s;
  return q;
}

std::vector<double> mixture(const std::vector<double>& a, const std::vector<double>& b, double w) {
  std::vector<double> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = (1.0 - w) * a[i] + w * b[i];
  return out;
}

double choice_confidence(const std::vector<double>& p) {
  const size_t n = p.size();
  if (n < 2) return 1.0;
  const double mx = *std::max_element(p.begin(), p.end());
  return std::min(1.0, std::max(0.0, (double(n) * mx - 1.0) / double(n - 1)));
}

double score_confidence(const std::vector<double>& p) {
  const size_t n = p.size();
  if (n == 0) return 1.0;
  size_t m = 0;
  for (size_t i = 1; i < n; ++i)
    if (p[i] > p[m]) m = i;
  double spread = 0, even = 0;
  for (size_t i = 0; i < n; ++i) {
    spread += p[i] * std::fabs(double(i) - double(m));
    even += std::fabs(double(i) - double(n - 1) / 2.0) / double(n);
  }
  return even > 0 ? std::max(0.0, 1.0 - spread / even) : 1.0;
}

std::vector<std::vector<size_t>> knockout_groups(size_t n, int group) {
  const size_t k = (n + size_t(group) - 1) / size_t(group);  // ceil(n / group)
  const size_t size = n / k, extra = n % k;
  std::vector<std::vector<size_t>> out;
  size_t start = 0;
  for (size_t g = 0; g < k; ++g) {
    const size_t len = size + (g < extra ? 1 : 0);
    std::vector<size_t> grp;
    for (size_t i = 0; i < len; ++i) grp.push_back(start + i);
    start += len;
    out.push_back(std::move(grp));
  }
  return out;
}

// ── AutoThink constants (pipeline.py) ──────────────────────────────────────────────────

const char* kCut = "\n\nI have to decide now with what I have worked out so far.\n</think>\n\n";
const char* kClose = "\n</think>\n\n";
const char* kReleasePrefix = "Let me work through this carefully, step by step.\n";
constexpr int kContextMargin = 64, kMinRoom = 32;

std::string rtrim(const std::string& s) {
  size_t b = s.size();
  while (b > 0 && is_ascii_ws(s[b - 1])) --b;
  return s.substr(0, b);
}

}  // namespace

struct StartLuxDecider::Impl {
  std::string dir, name;
  mutable Model model_;
  Tokenizer tok_;
  ChatFormat fmt_;
  std::optional<VisionEncoder> vision_;  // model.json's "vision" block, when the folder has one
  bool bidirectional = false;
  bool can_think = false;  // causal folders: AutoThink (auto by default) and v1 (never by default)
  std::vector<int32_t> letters_;
  double temp_[3] = {1, 1, 1};  // choice, noul, score
  int wide_group_ = 25, wide_keep_ = 3;
  double wide_residual_ = 0.001;
  // AutoThink defaults
  std::string default_think_mode_ = "never";
  double default_gate_ = 0.6, default_mix_ = 0.75;
  int default_budget_ = 4096, tail_chars_ = 4000;
  std::string prefix_ = kReleasePrefix;
  double think_temp_[3] = {1, 1, 1};
  double sample_temp_ = 0.6, sample_top_p_ = 0.95;
  int sample_top_k_ = 20;

  Impl(std::unique_ptr<Model> model, Tokenizer tok, ChatFormat fmt)
      : model_(std::move(*model)), tok_(std::move(tok)), fmt_(std::move(fmt)) {}

  int type_index(const std::string& t) const { return t == "choice" ? 0 : (t == "noul" ? 1 : 2); }
  double temperature(const std::string& t) const { return temp_[type_index(t)]; }

  std::string render(const std::vector<ChatMessage>& msgs, bool thinking) const {
    return fmt_.render(msgs, thinking, {});
  }
  std::string plain_prompt(const std::vector<ChatMessage>& msgs) const { return render(msgs, false); }
  std::string think_prompt(const std::vector<ChatMessage>& msgs) const {
    std::string text = render(msgs, true);
    const std::string r = rtrim(text);
    if (r.size() < 7 || r.compare(r.size() - 7, 7, "<think>") != 0) text += "<think>\n";
    return text;
  }

  // ── images in the request (images.py, /v1/systemone's "images") ───────────────────────

  static constexpr int kMaxImages = 8;  // per request (the API's default --max-images)

  struct PreparedImage {
    int height = 0, width = 0, tokens = 0;
    std::vector<float> rows;  // the language model's input rows, as VisionEncoder::embed gives them
  };

  /// The request's images as the vision encoder's rows: base64 / data URI -> RGB -> resize ->
  /// embed, once per request (every question of the request reads them).
  std::vector<PreparedImage> prepare_images(const std::vector<Value>& values) const {
    if (!vision_) fail("this model folder has no vision tower: it reads text only");
    if (values.size() > size_t(kMaxImages))
      fail("at most " + std::to_string(kMaxImages) + " images per request, not " + std::to_string(values.size()));
    std::vector<PreparedImage> out;
    out.reserve(values.size());
    for (size_t k = 0; k < values.size(); ++k) {
      const Value& v = values[k];
      if (v.type != Value::kString) fail("an image must be a base64 string or a data URI");
      std::vector<uint8_t> bytes;
      try {
        bytes = decodeBase64(v.str);
      } catch (const std::exception& e) {
        fail(e.what());
      }
      RgbImage img;
      try {
        img = decodeImage(bytes.data(), bytes.size());
      } catch (const std::exception& e) {
        fail("image " + std::to_string(k + 1) + " is not a readable image (" + e.what() + ")");
      }
      PreparedImage p;
      vision_->target_size(img.height, img.width, &p.height, &p.width);
      const RgbImage prep = resizeBicubic(img, p.height, p.width);
      p.tokens = vision_->tokens(p.height, p.width);
      p.rows = vision_->embed(prep.rgb.data(), p.height, p.width);
      out.push_back(std::move(p));
    }
    return out;
  }

  /// The state text with the place of each image: `<image>` marks get the images in order; without
  /// marks they come first (one alone at the top, several as "Image 1: ..." lines), then a blank
  /// line and the state.
  std::string place_images(const std::string& text, size_t n_images) const {
    const std::string ph = vision_->placeholder();
    size_t marks = 0;
    for (size_t p = 0; (p = text.find("<image>", p)) != std::string::npos; p += 7) ++marks;
    if (marks == n_images) {
      std::string out;
      size_t p = 0;
      for (;;) {
        const size_t q = text.find("<image>", p);
        if (q == std::string::npos) {
          out += text.substr(p);
          break;
        }
        out += text.substr(p, q - p) + ph;
        p = q + 7;
      }
      return out;
    }
    if (marks)
      fail("the state has " + std::to_string(marks) + " <image> marks for " + std::to_string(n_images) + " images");
    std::string head;
    if (n_images == 1) {
      head = ph;
    } else {
      for (size_t k = 0; k < n_images; ++k) {
        if (k) head += "\n";
        head += "Image " + std::to_string(k + 1) + ": " + ph;
      }
    }
    if (!trim_ws(text).empty()) return head + "\n\n" + text;
    return head;
  }

  /// A tokenized prompt with its images: each image token becomes the image's rows (negative ids),
  /// at the multimodal rotary positions (text continues after the largest image position).
  struct MixedPrompt {
    std::vector<int32_t> ids;
    std::vector<float> rows;
    std::vector<int32_t> pos3;  // [n][3], only when images came
    bool mixed = false;
  };

  MixedPrompt expand_prompt(const std::string& prompt, const std::vector<PreparedImage>& images) const {
    MixedPrompt m;
    const std::vector<int> raw = tok_.encode(prompt);
    if (images.empty()) {
      m.ids.assign(raw.begin(), raw.end());
      return m;
    }
    const int pad = vision_->image_token();
    int cur = 0;
    size_t k = 0;
    for (const int t : raw) {
      if (t != pad) {
        m.ids.push_back(t);
        m.pos3.push_back(cur);
        m.pos3.push_back(cur);
        m.pos3.push_back(cur);
        ++cur;
        continue;
      }
      if (k >= images.size()) fail("the prompt has more image markers than the request's images");
      const PreparedImage& im = images[k];
      const int32_t key = int32_t(-1 - int(k));
      for (int i = 0; i < im.tokens; ++i) m.ids.push_back(key);
      m.rows.insert(m.rows.end(), im.rows.begin(), im.rows.end());
      const std::vector<int32_t> pos = vision_->positions(im.height, im.width, cur);
      m.pos3.insert(m.pos3.end(), pos.begin(), pos.end());
      int32_t mx = cur - 1;
      for (const int32_t v : pos) mx = std::max(mx, v);
      cur = mx + 1;
      ++k;
    }
    if (k != images.size())
      fail("the prompt holds " + std::to_string(k) + " image marker(s) for " + std::to_string(images.size()) +
           " images");
    m.mixed = true;
    return m;
  }

  /// The option letters' probabilities after `prompt` (k options: A ..): letters' logits divided
  /// by the question type's temperature and normalised. Bidirectional folders read the prompt
  /// with state -2 (every position sees the whole sequence in the global attention layers).
  std::vector<double> readout(const std::string& prompt, int k, const std::string& type, int* prompt_tokens,
                              const std::vector<PreparedImage>& images) const {
    const MixedPrompt m = expand_prompt(prompt, images);
    const int n = int(m.ids.size());
    if (n <= 0) fail("an empty prompt");
    if (prompt_tokens) *prompt_tokens = n;
    if (n > model_.info().max_context)
      fail("prompt (" + std::to_string(n) + " tokens) past max_context (" +
           std::to_string(model_.info().max_context) + ")");
    if (k < 1 || k > int(letters_.size())) fail("readout: 1 to 26 options");
    const int32_t want = n - 1;
    std::vector<float> hidden(static_cast<size_t>(model_.info().hidden));
    model_.encode(m.ids.data(), n, m.rows.empty() ? nullptr : m.rows.data(), bidirectional ? -2 : -1, nullptr,
                  &want, 1, hidden.data(), m.pos3.empty() ? nullptr : m.pos3.data());
    std::vector<float> z(static_cast<size_t>(k));
    model_.tokenLogits(hidden.data(), 1, letters_.data(), k, z.data());
    std::vector<double> zd(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) zd[size_t(i)] = z[size_t(i)];
    return softmax_temp(zd, temperature(type));
  }

  /// A thought after `msgs` (AutoThink): generate from think_prompt + prefix, stop at "</think>"
  /// or the budget; returns (the read-out prompt after the thought, the thought's tokens).
  std::string thought_prompt(const std::vector<ChatMessage>& msgs, int budget, std::string* thought_text,
                             int* tokens_used, const std::vector<PreparedImage>& images) const {
    std::string base = think_prompt(msgs);
    std::string prefix = prefix_;
    const MixedPrompt prompt = expand_prompt(base + prefix, images);
    const int n_prompt = int(prompt.ids.size());
    const int ctx = model_.info().max_context;
    if (n_prompt + budget > ctx) budget = std::max(0, ctx - n_prompt - kContextMargin);
    SamplingParams sp;
    sp.temp = float(sample_temp_);
    sp.top_p = float(sample_top_p_);
    sp.top_k = sample_top_k_;
    sp.eos = model_.info().stop_ids;
    uint64_t seed = 1469598103934665603ull;
    for (const char c : base + prefix) seed = (seed ^ uint8_t(c)) * 1099511628211ull;
    sp.seed = seed;
    Sampler sampler(sp);
    model_.reset();
    model_.resetTiming();
    const int V = model_.info().vocab;
    const float* logits = prompt.mixed
                              ? model_.feedMixed(prompt.ids.data(), n_prompt, prompt.rows.data(), prompt.pos3.data(),
                                                 vision_->image_token())
                              : model_.feed(prompt.ids.data(), n_prompt);
    std::vector<int32_t> gen;
    std::string text;
    bool stopped = false;
    for (int step = 0; step < budget; ++step) {
      int32_t nxt = sampler.pick([logits](int i) { return logits[i]; }, V);
      if (nxt < 0) { stopped = true; break; }
      bool eos = false;
      for (const int s : model_.info().stop_ids)
        if (nxt == s) eos = true;
      if (eos) { stopped = true; break; }  // the end-of-turn token is not part of the thought text
      sampler.record(nxt);
      gen.push_back(nxt);
      text = tok_.decode(gen, false);
      const size_t k = text.find("</think>");
      if (k != std::string::npos) {
        text = text.substr(0, k);
        stopped = true;
        break;
      }
      if (step + 1 < budget) logits = model_.feed(&nxt, 1);
    }
    *tokens_used = int(gen.size());
    std::string thought = prefix + text;
    const size_t a = thought.find("<think>");
    if (a != std::string::npos) thought.erase(a, 7);
    for (;;) {
      const size_t b = thought.find("</think>");
      if (b == std::string::npos) break;
      thought.erase(b, 8);
      break;
    }
    thought = trim_ws(thought);
    if (thought_text) *thought_text = thought;
    std::string seen = thought;
    if (tail_chars_ > 0) {
      // last tail_chars_ characters (UTF-8 code points), marked "[...]\n" when cut
      size_t cnt = 0, p = seen.size();
      while (p > 0 && cnt < size_t(tail_chars_)) {
        --p;
        while (p > 0 && (static_cast<unsigned char>(seen[p]) & 0xC0) == 0x80) --p;
        ++cnt;
      }
      if (p > 0) seen = "[...]\n" + seen.substr(p);
    }
    // A thought closed by "</think>" (or EOS) ends with CLOSE; one cut by the budget with CUT.
    if (stopped) return base + seen + kClose;
    return base + seen + kCut;
  }

  struct Solved {
    std::vector<double> p;  // one per row option
    long long input_tokens = 0, output_tokens = 0;
  };

  Solved solve_row(const std::vector<ChatMessage>& msgs, const std::string& type, int k, bool allow_think,
                   const std::string& think_mode, double gate, double mix, int think_budget,
                   const std::vector<PreparedImage>& images) const {
    Solved out;
    const std::string plain = plain_prompt(msgs);
    int n_in = 0;
    std::vector<double> p0 = readout(plain, k, type, &n_in, images);
    out.input_tokens = n_in;
    out.p = p0;
    const double top0 = *std::max_element(p0.begin(), p0.end());
    const int room = model_.info().max_context - n_in - kContextMargin;
    const bool wants = allow_think && (think_mode == "always" || (think_mode == "auto" && top0 < gate));
    if (wants && room > kMinRoom) {
      const int budget = std::min(think_budget, room);
      int used = 0;
      const std::string read_prompt = thought_prompt(msgs, budget, nullptr, &used, images);
      out.output_tokens += used;
      std::vector<double> p1 = readout(read_prompt, k, type, nullptr, images);
      const double tt = think_temp_[type_index(type)];
      if (tt != 1.0) p1 = retemper(p1, temperature(type), tt);
      out.p = mixture(p0, p1, mix);
    }
    return out;
  }

  Value choice_answer(const std::vector<std::string>& ids, const std::vector<double>& p,
                      std::optional<double> none_prob, bool abstain) const {
    Value a = jobj();
    a.obj.emplace_back("type", jstr("choice"));
    if (abstain) {
      a.obj.emplace_back("choice", jnull());
    } else {
      size_t best = 0;
      for (size_t i = 1; i < p.size(); ++i)
        if (p[i] > p[best]) best = i;
      a.obj.emplace_back("choice", jstr(ids[best]));
    }
    a.obj.emplace_back("confidence", jnum(choice_confidence(p)));
    Value probs = jobj();
    for (size_t i = 0; i < ids.size(); ++i) probs.obj.emplace_back(ids[i], jnum(p[i]));
    a.obj.emplace_back("probabilities", std::move(probs));
    if (none_prob) a.obj.emplace_back("none_probability", jnum(*none_prob));
    return a;
  }

  Value answer_plain(const Row& row, const std::vector<double>& p) const {
    if (row.type == "noul") {
      size_t idx = 0;
      for (size_t i = 0; i < row.options.size(); ++i)
        if (row.options[i].id == "true") idx = i;
      Value a = jobj();
      a.obj.emplace_back("type", jstr("noul"));
      a.obj.emplace_back("noul", jnum(p[idx]));
      return a;
    }
    if (row.type == "score") {
      double score = 0;
      for (size_t i = 0; i < p.size(); ++i) score += double(i) * p[i];
      Value a = jobj();
      a.obj.emplace_back("type", jstr("score"));
      a.obj.emplace_back("score", jnum(score));
      a.obj.emplace_back("confidence", jnum(score_confidence(p)));
      Value legend = jobj();
      for (size_t i = 0; i < p.size(); ++i)
        legend.obj.emplace_back(std::to_string(i), i < row.levels.size() ? row.levels[i] : jstr(std::to_string(i)));
      a.obj.emplace_back("legend", std::move(legend));
      Value probs = jobj();
      for (size_t i = 0; i < p.size(); ++i) probs.obj.emplace_back(std::to_string(i), jnum(p[i]));
      a.obj.emplace_back("probabilities", std::move(probs));
      return a;
    }
    std::vector<std::string> ids;
    for (const auto& o : row.options) ids.push_back(o.id);
    return choice_answer(ids, p, std::nullopt, false);
  }

  Value answer_with_none(const Row& row, const std::vector<double>& p, bool null_ok) const {
    const size_t n = row.options.size();
    const double none = p[n - 1];
    const std::vector<double> real(p.begin(), p.end() - 1);
    double total = 0;
    for (double v : real) total += v;
    std::vector<double> renorm(real.size());
    for (size_t i = 0; i < real.size(); ++i)
      renorm[i] = total > 0 ? real[i] / total : 1.0 / double(real.size());
    const double rmax = *std::max_element(real.begin(), real.end());
    const bool abstain = none > rmax;
    std::vector<std::string> ids;
    for (size_t i = 0; i + 1 < n; ++i) ids.push_back(row.options[i].id);
    return choice_answer(ids, renorm, none, abstain && null_ok);
  }

  Value answer_knockout(const std::vector<std::pair<std::string, std::optional<std::string>>>& all,
                        const std::vector<double>& first, const std::vector<std::string>& finalist_ids,
                        const std::vector<double>& p_listed, std::optional<double> none_prob, bool abstain) const {
    std::unordered_map<std::string, double> first_map, final_map;
    for (const auto& pr : all) first_map[pr.first] = 0;
    for (size_t i = 0; i < first.size(); ++i) first_map[all[i].first] = first[i];
    for (size_t i = 0; i < finalist_ids.size(); ++i) final_map[finalist_ids[i]] = p_listed[i];
    std::vector<std::string> rest;
    double mass = 0;
    for (const auto& pr : all)
      if (!final_map.count(pr.first)) { rest.push_back(pr.first); mass += first_map[pr.first]; }
    if (mass == 0) mass = 1.0;
    std::vector<std::string> ids;
    std::vector<double> dist;
    double z = 0;
    for (const auto& pr : all) {
      double v;
      auto it = final_map.find(pr.first);
      if (it != final_map.end()) v = it->second * (1.0 - wide_residual_);
      else v = wide_residual_ * first_map[pr.first] / mass;
      ids.push_back(pr.first);
      dist.push_back(v);
      z += v;
    }
    for (double& v : dist) v /= z;
    return choice_answer(ids, dist, none_prob, abstain);
  }

  Value solve_question(const Value& state, const Value& spec, bool allow_none, bool none_check,
                       const std::string& think_mode, double gate, double mix, int think_budget,
                       const std::vector<PreparedImage>& images, long long* in_tokens,
                       long long* out_tokens) const {
    if (spec.type != Value::kObject) fail("a question must be an object");
    std::string type = "choice";
    if (const Value* tv = spec.find("type")) {
      if (tv->type != Value::kString) fail("question type must be a string");
      type = tv->str == "bool" ? "noul" : tv->str;
    }
    bool q_allow_none = allow_none;
    if (type == "choice") {
      if (const Value* av = spec.find("allow_none")) {
        if (av->type != Value::kNull) {
          if (av->type != Value::kBool) fail("allow_none must be true or false");
          q_allow_none = av->b;
        }
      }
    } else {
      q_allow_none = false;
    }
    const bool none = type == "choice" && (q_allow_none || none_check);
    const bool null_ok = type == "choice" && q_allow_none && none;
    const std::string st = state_text(state);
    const std::string tm = can_think ? think_mode : "never";

    if (type == "choice") {
      auto all = choice_pairs(spec);
      if (all.size() == 1 && !none) {
        Value a = jobj();
        a.obj.emplace_back("type", jstr("choice"));
        a.obj.emplace_back("choice", jstr(all[0].first));
        a.obj.emplace_back("confidence", jnum(1.0));
        Value probs = jobj();
        probs.obj.emplace_back(all[0].first, jnum(1.0));
        a.obj.emplace_back("probabilities", std::move(probs));
        return a;
      }
      const size_t limit = size_t(kMaxOptions) - (none ? 1 : 0);
      if (all.size() > limit) {
        // knock-out: near-equal groups of at most wide_group_ options, the best wide_keep_ of
        // each to the final round (at most 26 - none finalists)
        const auto groups = knockout_groups(all.size(), wide_group_);
        std::vector<double> first(all.size(), 0.0);
        std::vector<size_t> finalists;
        for (const auto& g : groups) {
          std::vector<std::pair<std::string, std::optional<std::string>>> sub;
          for (const size_t idx : g) sub.push_back(all[idx]);
          Row row = build_row(st, spec, &sub, false);
          const auto msgs = messages_of(row);
          const std::string plain = plain_prompt(msgs);
          int nt = 0;
          const auto p = readout(plain, int(g.size()), "choice", &nt, images);
          *in_tokens += nt;
          for (size_t j = 0; j < g.size(); ++j) first[g[j]] = p[j];
          std::vector<size_t> order(g.begin(), g.end());
          std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return first[a] > first[b]; });
          for (size_t j = 0; j < order.size() && j < size_t(wide_keep_); ++j) finalists.push_back(order[j]);
        }
        if (finalists.size() > limit) {
          std::stable_sort(finalists.begin(), finalists.end(), [&](size_t a, size_t b) { return first[a] > first[b]; });
          finalists.resize(limit);
        }
        std::vector<std::pair<std::string, std::optional<std::string>>> sub;
        for (const size_t idx : finalists) sub.push_back(all[idx]);
        Row row = build_row(st, spec, &sub, none);
        const auto msgs = messages_of(row);
        const auto solved =
            solve_row(msgs, "choice", int(row.options.size()), can_think, tm, gate, mix, think_budget, images);
        *in_tokens += solved.input_tokens;
        *out_tokens += solved.output_tokens;
        if (none) {
          const double none_p = solved.p.back();
          const std::vector<double> real(solved.p.begin(), solved.p.end() - 1);
          double total = 0;
          for (double v : real) total += v;
          std::vector<double> renorm(real.size());
          for (size_t i = 0; i < real.size(); ++i) renorm[i] = total > 0 ? real[i] / total : 1.0 / double(real.size());
          const bool abstain = none_p > *std::max_element(real.begin(), real.end());
          std::vector<std::string> fids;
          for (size_t i = 0; i + 1 < row.options.size(); ++i) fids.push_back(row.options[i].id);
          return answer_knockout(all, first, fids, renorm, none_p, abstain && null_ok);
        }
        std::vector<std::string> fids;
        for (const auto& o : row.options) fids.push_back(o.id);
        return answer_knockout(all, first, fids, solved.p, std::nullopt, false);
      }
    }

    Row row = build_row(st, spec, nullptr, none);
    const auto msgs = messages_of(row);
    const auto solved =
        solve_row(msgs, row.type, int(row.options.size()), can_think, tm, gate, mix, think_budget, images);
    *in_tokens += solved.input_tokens;
    *out_tokens += solved.output_tokens;
    if (row.type == "choice" && row.none_option) return answer_with_none(row, solved.p, null_ok);
    return answer_plain(row, solved.p);
  }
};

StartLuxDecider::StartLuxDecider(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
StartLuxDecider::StartLuxDecider(StartLuxDecider&&) noexcept = default;
StartLuxDecider& StartLuxDecider::operator=(StartLuxDecider&&) noexcept = default;
StartLuxDecider::~StartLuxDecider() = default;

StartLuxDecider StartLuxDecider::load(const std::string& model_dir, const LoadOptions& options) {
  const std::string mtext = read_file(model_dir + "/model.json");
  const Value m = parse_json(mtext, model_dir + "/model.json");
  const Value* dec = m.find("decision");
  if (!dec || dec->type != Value::kObject)
    fail(model_dir + ": model.json has no \"decision\" block (not a converted StartLux-Decision model)");
  const Value* cfile = dec->find("config");
  const std::string dcfg_path = model_dir + "/" + (cfile && cfile->type == Value::kString ? cfile->str : "decision_config.json");
  const Value dc = parse_json(read_file(dcfg_path), dcfg_path);

  auto model = std::make_unique<Model>(Model::load(model_dir, options));
  Tokenizer tok = Tokenizer::load_model(model_dir);
  ChatFormat fmt = ChatFormat::load_model(model_dir);
  auto impl = std::make_unique<Impl>(std::move(model), std::move(tok), std::move(fmt));
  impl->dir = model_dir;
  {
    const size_t slash = model_dir.find_last_of('/');
    impl->name = slash == std::string::npos ? model_dir : model_dir.substr(slash + 1);
  }
  if (const Value* vis = m.find("vision"); vis && vis->type == Value::kObject)
    impl->vision_.emplace(VisionEncoder::load(model_dir, options.npu_core));

  const Value* pa = dec->find("prompt_attention");
  const std::string mode = pa && pa->type == Value::kString ? pa->str : "causal";
  if (mode != "causal" && mode != "bidirectional") fail("unknown prompt_attention \"" + mode + "\"");
  impl->bidirectional = mode == "bidirectional";
  if (const Value* declared = dc.find("prompt_attention")) {
    if (declared->type != Value::kNull && (declared->type != Value::kString || declared->str != mode))
      fail("prompt attention is \"" + mode + "\" in model.json but \"" +
           (declared->type == Value::kString ? declared->str : std::string("?")) +
           "\" in decision_config.json");
  }
  const Value* fmtv = dec->find("format");
  const std::string dformat = fmtv && fmtv->type == Value::kString ? fmtv->str : "";
  const Value* at = dc.find("auto_think");  // presence in decision_config.json is what makes a folder AutoThink
  const bool has_auto_block = at != nullptr;
  if (impl->bidirectional && has_auto_block)
    fail("decision_config.json: an Instant (prompt-bidirectional) folder does not think; remove auto_think");
  const bool v1 = !impl->bidirectional && dformat == "StartLux-Decision-v1" && !has_auto_block;
  impl->can_think = !impl->bidirectional;
  impl->default_think_mode_ = (impl->bidirectional || v1) ? "never" : "auto";

  const Value* letters = dc.find("letter_token_ids");
  if (letters && letters->type != Value::kNull) {
    if (letters->type != Value::kArray || letters->arr.size() != 26)
      fail("decision_config.json: letter_token_ids must be a list of 26 token ids (A to Z)");
    impl->letters_.resize(26);
    for (int i = 0; i < 26; ++i) {
      const Value& v = letters->arr[size_t(i)];
      if (v.type != Value::kNumber || v.num != std::floor(v.num))
        fail("decision_config.json: letter_token_ids must be token ids (integers)");
      impl->letters_[size_t(i)] = int32_t(v.num);
    }
  }

  const Value* temps = dc.find("temperature_by_type");
  if (!temps || temps->type != Value::kObject)
    fail("decision_config.json: temperature_by_type must map choice, noul and score to positive numbers");
  for (const auto& kv : temps->obj) {
    const int ti = kv.first == "choice" ? 0 : (kv.first == "noul" ? 1 : (kv.first == "score" ? 2 : -1));
    if (ti < 0) fail("decision_config.json: unknown question type \"" + kv.first + "\" in temperature_by_type");
    if (kv.second.type != Value::kNumber || kv.second.num <= 0)
      fail("decision_config.json: temperature_by_type values must be positive numbers");
    impl->temp_[ti] = kv.second.num;
  }
  if (const Value* mo = dc.find("max_options_per_pass")) {
    if (mo->type != Value::kNumber || mo->num != double(kMaxOptions))
      fail("decision_config.json: max_options_per_pass must be 26 (one letter per option)");
  }
  if (const Value* wc = dc.find("wide_choice")) {
    if (wc->type != Value::kNull && wc->type != Value::kObject)
      fail("decision_config.json: wide_choice must be an object");
    if (wc->type == Value::kObject) {
      if (const Value* v = wc->find("group")) {
        if (v->type != Value::kNumber || v->num < 2 || v->num > double(kMaxOptions)) fail("wide_choice.group out of range");
        impl->wide_group_ = int(v->num);
      }
      if (const Value* v = wc->find("keep")) {
        if (v->type != Value::kNumber || v->num < 1 || v->num > impl->wide_group_) fail("wide_choice.keep out of range");
        impl->wide_keep_ = int(v->num);
      }
      if (const Value* v = wc->find("residual")) {
        if (v->type != Value::kNumber || v->num < 0 || v->num >= 1) fail("wide_choice.residual out of range");
        impl->wide_residual_ = v->num;
      }
    }
  }
  if (!at) {
    if (const Value* da = dec->find("auto_think"); da && da->type == Value::kObject) at = da;
  }
  if (at && at->type != Value::kNull && !impl->bidirectional) {
    if (at->type != Value::kObject) fail("decision_config.json: auto_think must be an object");
    if (const Value* v = at->find("think_mode")) {
      if (v->type != Value::kString) fail("auto_think.think_mode must be a string");
      std::string tm = v->str;
      if (tm == "hybrid") tm = "auto";
      else if (tm == "plain") tm = "never";
      else if (tm == "think") tm = "always";
      if (tm != "auto" && tm != "never" && tm != "always") fail("auto_think.think_mode must be auto, never or always");
      impl->default_think_mode_ = tm;
    }
    if (const Value* v = at->find("gate")) {
      if (v->type != Value::kNumber || v->num < 0 || v->num > 1) fail("auto_think.gate must be a number in [0, 1]");
      impl->default_gate_ = v->num;
    }
    if (const Value* v = at->find("mix")) {
      if (v->type != Value::kNumber || v->num < 0 || v->num > 1) fail("auto_think.mix must be a number in [0, 1]");
      impl->default_mix_ = v->num;
    }
    if (const Value* v = at->find("budget")) {
      if (v->type != Value::kNumber || v->num < 1) fail("auto_think.budget must be an integer >= 1");
      impl->default_budget_ = int(v->num);
    }
    if (const Value* v = at->find("prefix")) {
      if (v->type != Value::kString) fail("auto_think.prefix must be a string");
      impl->prefix_ = v->str;
    }
    if (const Value* v = at->find("tail_chars")) {
      if (v->type != Value::kNumber || v->num < 0) fail("auto_think.tail_chars must be an integer >= 0");
      impl->tail_chars_ = int(v->num);
    }
    if (const Value* tt = at->find("think_temperature")) {
      if (tt->type != Value::kObject) fail("auto_think.think_temperature must be an object");
      for (const auto& kv : tt->obj) {
        const int ti = kv.first == "choice" ? 0 : (kv.first == "noul" ? 1 : (kv.first == "score" ? 2 : -1));
        if (ti < 0 || kv.second.type != Value::kNumber || kv.second.num <= 0)
          fail("auto_think.think_temperature must map question types to positive numbers");
        impl->think_temp_[ti] = kv.second.num;
      }
    }
    if (const Value* sm = at->find("sampling")) {
      if (sm->type != Value::kObject) fail("auto_think.sampling must be an object");
      if (const Value* v = sm->find("temperature")) {
        if (v->type != Value::kNumber || v->num <= 0) fail("auto_think.sampling.temperature must be > 0");
        impl->sample_temp_ = v->num;
      }
      if (const Value* v = sm->find("top_p")) {
        if (v->type != Value::kNumber || v->num <= 0 || v->num > 1) fail("auto_think.sampling.top_p must be in (0, 1]");
        impl->sample_top_p_ = v->num;
      }
      if (const Value* v = sm->find("top_k")) {
        if (v->type != Value::kNumber || v->num < 0) fail("auto_think.sampling.top_k must be >= 0");
        impl->sample_top_k_ = int(v->num);
      }
    }
  }
  // check_tokenizer: the letters are single tokens right after the one-pass prompt.
  {
    Row probe = build_row("s", parse_json("{\"type\":\"noul\",\"instructions\":\"q\"}", "probe"), nullptr, false);
    const std::string text = impl->plain_prompt(messages_of(probe));
    static const char* kThinkOff = "<think>\n\n</think>\n\n";
    if (text.size() < std::strlen(kThinkOff) ||
        text.compare(text.size() - std::strlen(kThinkOff), std::strlen(kThinkOff), kThinkOff) != 0)
      fail("tokenizer: the chat template lacks the thinking-off assistant prefix <think>\\n\\n</think>\\n\\n");
    const std::vector<int> ids = impl->tok_.encode(text);
    if (impl->letters_.empty()) impl->letters_.resize(26);
    for (int i = 0; i < 26; ++i) {
      const std::string letter(1, char('A' + i));
      const std::vector<int> one = impl->tok_.encode(letter);
      if (one.size() != 1)
        fail("tokenizer: the letter " + letter + " is not its letter token id");
      if (letters && letters->type != Value::kNull && one[0] != impl->letters_[size_t(i)])
        fail("tokenizer: the letter " + letter + " token id differs from decision_config.json's letter_token_ids");
      impl->letters_[size_t(i)] = one[0];
      const std::vector<int> after = impl->tok_.encode(text + letter);
      if (after.size() != ids.size() + 1 || after.back() != impl->letters_[size_t(i)])
        fail("tokenizer: the letter " + letter + " is not a separate single token after the prompt");
    }
    for (int i = 0; i < 26; ++i)
      for (int j = i + 1; j < 26; ++j)
        if (impl->letters_[size_t(i)] == impl->letters_[size_t(j)])
          fail("tokenizer: the letter token ids are not distinct");
  }
  return StartLuxDecider(std::move(impl));
}

std::string StartLuxDecider::decide(const std::string& request_json) const {
  const Impl& d = *p_;
  const Value req = parse_json(request_json, "request");
  if (req.type != Value::kObject) fail("the request must be a JSON object");

  // controls
  auto bool_field = [&](const Value& obj, const char* key, bool def) -> bool {
    const Value* v = obj.find(key);
    if (!v || v->type == Value::kNull) return def;
    if (v->type != Value::kBool) fail(std::string(key) + " must be true or false");
    return v->b;
  };
  auto num_field = [&](const Value& obj, const char* key, double def, double lo, double hi) -> double {
    const Value* v = obj.find(key);
    if (!v || v->type == Value::kNull) return def;
    if (v->type != Value::kNumber || v->number() < lo || v->number() > hi)
      fail(std::string(key) + ": a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "] expected");
    return v->number();
  };
  const bool allow_none = bool_field(req, "allow_none", false);
  const bool none_check = bool_field(req, "none_check", true);
  std::string think_mode = d.default_think_mode_;
  if (const Value* tm = req.find("think_mode")) {
    if (tm->type == Value::kNull) {
      // default
    } else if (tm->type == Value::kString) {
      std::string v = tm->str;
      if (v == "hybrid") v = "auto";
      else if (v == "plain") v = "never";
      else if (v == "think") v = "always";
      if (v != "auto" && v != "never" && v != "always")
        fail("think_mode must be auto, never or always (or hybrid, plain, think)");
      think_mode = v;
    } else {
      fail("think_mode must be a string");
    }
  }
  if (d.bidirectional && think_mode != "never") fail("this is an Instant model: it does not think");
  const double gate = num_field(req, "gate", d.default_gate_, 0.0, 1.0);
  const double mix = num_field(req, "mix", d.default_mix_, 0.0, 1.0);
  int think_budget = d.default_budget_;
  if (const Value* tb = req.find("think_budget")) {
    if (tb->type != Value::kNull) {
      if (tb->type != Value::kNumber || tb->number() < 1 || tb->number() != std::floor(tb->number()))
        fail("think_budget must be an integer >= 1");
      think_budget = int(tb->number());
    }
  }
  const Value* statev = req.find("state");
  const Value state = statev ? *statev : jnull();
  std::vector<Impl::PreparedImage> images;
  Value state_for_questions = state;
  if (const Value* imgs = req.find("images")) {
    if (imgs->type != Value::kArray && imgs->type != Value::kNull)
      fail("images must be a list of base64 strings or data URIs");
    if (imgs->type == Value::kArray && !imgs->arr.empty()) {
      if (!d.vision_) fail("this model folder has no vision tower: it reads text only");
      images = d.prepare_images(imgs->arr);
      state_for_questions = jstr(d.place_images(state_text(state), images.size()));
    }
  }
  const Value* qs = req.find("questions");
  if (!qs || qs->type != Value::kObject || qs->obj.empty()) fail("questions must be a non-empty object");

  Value answers = jobj();
  long long in_tokens = 0, out_tokens = 0;
  for (const auto& kv : qs->obj) {
    const Value& spec = kv.second;
    Value ans = d.solve_question(state_for_questions, spec, allow_none, none_check, think_mode, gate, mix,
                                 think_budget, images, &in_tokens, &out_tokens);
    answers.obj.emplace_back(kv.first, std::move(ans));
  }
  Value usage = jobj();
  usage.obj.emplace_back("input_tokens", jint(in_tokens));
  usage.obj.emplace_back("output_tokens", jint(out_tokens));
  Value resp = jobj();
  resp.obj.emplace_back("answers", std::move(answers));
  resp.obj.emplace_back("usage", std::move(usage));
  resp.obj.emplace_back("model", jstr(d.name));
  return dump_json(resp);
}

}  // namespace rcdl::llm
