// SPDX-License-Identifier: Apache-2.0
//
// The chat templates of python/rcdl/llm/_chatfmt.py, ported to C++ for the
// CLI (and any C++ caller that needs text prompts). Message rendering only;
// the reply parser stays in Python. Every rendering matches _chatfmt.py byte
// for byte (tests/test_llm_chatfmt.py checks the Python side against the
// checkpoints' Jinja templates; tests/test_llm_chatfmt_cpp.py checks this port
// against the Python module).
#include "rcdl/llm/chat_format.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "unicode_tables.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("RCDL llm chat: " + what); }

const char* kImStart = "<|im_start|>";
const char* kImEnd = "<|im_end|>";
const char* kThinkOpen = "<think>";
const char* kThinkClose = "</think>";
const char* kToolOpen = "<tool_call>";
const char* kToolClose = "</tool_call>";
const char* kLfmBos = "<|startoftext|>";
const char* kErnieCls = "<|begin_of_sentence|>";
const char* kErnieEos = "</s>";
const char* kClosedThink = "<think>\n\n</think>\n\n";

const char* kHermesHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>";
const char* kHermesTail =
    "\n</tools>\n\nFor each function call, return a json object with function name "
    "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
const char* kXmlHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const char* kXmlTail =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO "
    "suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your "
    "function call in natural language BEFORE the function call, but NOT after\n- If there is "
    "no function call available, answer the question like normal with your current knowledge "
    "and do not tell the user about function calls\n</IMPORTANT>";

// ── UTF-8 / Unicode whitespace trimming (Python str.strip) ─────────────────────────────

size_t cp_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) return 2;
  if ((c & 0xF0) == 0xE0) return 3;
  if ((c & 0xF8) == 0xF0) return 4;
  return 1;
}

uint32_t cp_at(const std::string& s, size_t i, size_t* n) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  const size_t len = std::min(cp_len(c), s.size() - i);
  *n = len;
  uint32_t v = len == 1 ? c : (c & (0xFF >> (len + 1)));
  for (size_t k = 1; k < len; ++k) v = (v << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  return v;
}

std::string ltrim_ws(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    size_t n = 0;
    const uint32_t cp = cp_at(s, i, &n);
    if (!unicode::is_space(cp)) break;
    i += n;
  }
  return s.substr(i);
}

std::string rtrim_ws(const std::string& s) {
  size_t e = s.size();
  while (e > 0) {
    size_t p = e - 1;
    while (p > 0 && (static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) --p;
    size_t n = 0;
    const uint32_t cp = cp_at(s, p, &n);
    if (p + n != e || !unicode::is_space(cp)) break;
    e = p;
  }
  return s.substr(0, e);
}

std::string trim_ws(const std::string& s) { return ltrim_ws(rtrim_ws(s)); }

std::string rstrip_nl(std::string s) {
  while (!s.empty() && s.back() == '\n') s.pop_back();
  return s;
}
std::string lstrip_nl(std::string s) {
  size_t i = 0;
  while (i < s.size() && s[i] == '\n') ++i;
  return s.substr(i);
}
std::string strip_nl(std::string s) { return lstrip_nl(rstrip_nl(s)); }

// ── Python-compatible JSON serialization (json.dumps(..., ensure_ascii=False)) ───────────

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
  o += "\"";
  return o;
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

std::string py_number(const json::Value& v) {
  if (v.is_int) {
    const double d = v.num;
    if (std::fabs(d) < 9.0e18) {
      char buf[32];
      if (d == 0) return "0";
      std::snprintf(buf, sizeof buf, "%.0f", d);
      return buf;
    }
  }
  return py_float(v.num);
}

std::string dump_json(const json::Value& v) {
  using T = json::Value;
  switch (v.type) {
    case T::kNull: return "null";
    case T::kBool: return v.b ? "true" : "false";
    case T::kNumber: return py_number(v);
    case T::kString: return dump_string(v.str);
    case T::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) o += ", ";
        o += dump_json(v.arr[i]);
      }
      return o + "]";
    }
    case T::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i) o += ", ";
        o += dump_string(v.obj[i].first) + ": " + dump_json(v.obj[i].second);
      }
      return o + "}";
    }
  }
  return "null";
}

// json.dumps with compact separators (',', ':') (the Spark tool definitions).
std::string dump_json_compact(const json::Value& v) {
  using T = json::Value;
  switch (v.type) {
    case T::kNull: return "null";
    case T::kBool: return v.b ? "true" : "false";
    case T::kNumber: return py_number(v);
    case T::kString: return dump_string(v.str);
    case T::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) o += (i ? "," : "") + dump_json_compact(v.arr[i]);
      return o + "]";
    }
    case T::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i)
        o += (i ? "," : "") + dump_string(v.obj[i].first) + ":" + dump_json_compact(v.obj[i].second);
      return o + "}";
    }
  }
  return "null";
}

// Python str() of a JSON scalar (what the qwen3.5 XML parameter template uses).
std::string py_str(const json::Value& v) {
  using T = json::Value;
  switch (v.type) {
    case T::kNull: return "None";
    case T::kBool: return v.b ? "True" : "False";
    case T::kNumber: return py_number(v);
    case T::kString: return v.str;
    default: return dump_json(v);
  }
}

// Python's `if x:` on a JSON value.
bool truthy(const json::Value& v) {
  using T = json::Value;
  switch (v.type) {
    case T::kNull: return false;
    case T::kBool: return v.b;
    case T::kNumber: return v.num != 0.0;
    case T::kString: return !v.str.empty();
    case T::kArray: return !v.arr.empty();
    case T::kObject: return !v.obj.empty();
  }
  return false;
}

// ── messages and tools ─────────────────────────────────────────────────────────────────

struct Msg {
  std::string role, content;
  bool has_rc = false;
  std::string rc;
  std::vector<std::pair<std::string, json::Value>> calls;  // (name, arguments object)
};

json::Value parse_json(const std::string& text, const std::string& what) {
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    fail(what + ": " + e.what());
  }
}

std::vector<json::Value> parse_tools(const std::vector<std::string>& tools_json) {
  std::vector<json::Value> out;
  out.reserve(tools_json.size());
  for (const std::string& t : tools_json) {
    json::Value v = parse_json(t, "tools");
    if (v.type != json::Value::kObject) fail("tools must be an array of objects");
    out.push_back(std::move(v));
  }
  return out;
}

std::vector<std::pair<std::string, json::Value>> calls_of(const ChatMessage& m) {
  std::vector<std::pair<std::string, json::Value>> out;
  for (const auto& tc : m.tool_calls) {
    json::Value args;
    std::string a = trim_ws(tc.arguments);
    if (a.empty()) {
      args = json::parse("{}");
    } else {
      try {
        args = json::parse(tc.arguments);
      } catch (const std::exception& e) {
        fail("tool call \"" + tc.name + "\": arguments are not JSON (" + e.what() + ")");
      }
    }
    if (args.type != json::Value::kObject) fail("tool call \"" + tc.name + "\": arguments must be a JSON object");
    out.emplace_back(tc.name, std::move(args));
  }
  return out;
}

std::vector<Msg> to_msgs(const std::vector<ChatMessage>& messages) {
  if (messages.empty()) fail("messages[] required");
  std::vector<Msg> out;
  out.reserve(messages.size());
  for (const ChatMessage& cm : messages) {
    if (cm.role != "system" && cm.role != "developer" && cm.role != "user" && cm.role != "assistant" &&
        cm.role != "tool")
      fail("each message needs a role of system, developer, user, assistant or tool");
    Msg m;
    m.role = cm.role == "developer" ? "system" : cm.role;
    m.content = cm.content;
    m.has_rc = cm.has_reasoning_content;
    m.rc = cm.reasoning_content;
    m.calls = calls_of(cm);
    out.push_back(std::move(m));
  }
  return out;
}

// ── the renderers ──────────────────────────────────────────────────────────────────────

std::string render_plain(const std::vector<Msg>& msgs) {
  std::string out;
  for (const Msg& m : msgs) out += std::string(kImStart) + m.role + "\n" + m.content + kImEnd + "\n";
  return out;
}

void split_think(const std::string& content, std::string* reasoning, std::string* rest) {
  const size_t close = content.find(kThinkClose);
  if (close == std::string::npos) {
    *reasoning = "";
    *rest = content;
    return;
  }
  std::string left = rstrip_nl(content.substr(0, close));
  const size_t open = left.rfind(kThinkOpen);
  if (open != std::string::npos) left = left.substr(open + std::string(kThinkOpen).size());
  *reasoning = lstrip_nl(left);
  const size_t last_close = content.rfind(kThinkClose);
  *rest = lstrip_nl(content.substr(last_close + std::string(kThinkClose).size()));
}

std::string tool_call_hermes(const std::string& name, const json::Value& args) {
  return std::string(kToolOpen) + "\n{\"name\": \"" + name + "\", \"arguments\": " + dump_json(args) + "}\n" +
         kToolClose;
}

std::string render_hermes(const std::string& dialect, const std::vector<Msg>& msgs, const std::vector<json::Value>& tools,
                          const std::string& format_system) {
  std::string out;
  const bool first_system = msgs[0].role == "system";
  const bool has_sys = first_system || !format_system.empty();
  const std::string sys_text = first_system ? msgs[0].content : format_system;
  if (!tools.empty()) {
    out += std::string(kImStart) + "system\n";
    if (first_system || !sys_text.empty()) out += sys_text + "\n\n";
    out += kHermesHead;
    for (const json::Value& t : tools) out += "\n" + dump_json(t);
    out += kHermesTail;
    out += std::string(kImEnd) + "\n";
  } else if (has_sys && (first_system || !sys_text.empty())) {
    out += std::string(kImStart) + "system\n" + sys_text + kImEnd + "\n";
  }

  long last_query = long(msgs.size()) - 1;
  if (dialect == "qwen3") {
    for (long i = long(msgs.size()) - 1; i >= 0; --i) {
      const Msg& m = msgs[size_t(i)];
      if (m.role == "user" && !(m.content.rfind("<tool_response>", 0) == 0 && m.content.size() >= 16 &&
                                m.content.compare(m.content.size() - 16, 16, "</tool_response>") == 0)) {
        last_query = i;
        break;
      }
    }
  }
  const size_t n = msgs.size();
  for (size_t i = 0; i < n; ++i) {
    const Msg& m = msgs[i];
    const std::string& role = m.role;
    if (role == "user" || (role == "system" && i > 0)) {
      out += std::string(kImStart) + role + "\n" + m.content + kImEnd + "\n";
    } else if (role == "assistant") {
      std::string content = m.content;
      if (dialect == "qwen2.5") {
        if (m.calls.empty()) {
          out += std::string(kImStart) + "assistant\n" + content + kImEnd + "\n";
          continue;
        }
        out += std::string(kImStart) + "assistant" + (content.empty() ? "" : "\n" + content);
        for (const auto& c : m.calls)
          out += "\n" + tool_call_hermes(c.first, c.second);
        out += std::string(kImEnd) + "\n";
        continue;
      }
      if (dialect == "qwen3") {
        std::string reasoning;
        if (m.has_rc) {
          reasoning = m.rc;
        } else {
          split_think(content, &reasoning, &content);
        }
        if (long(i) > last_query && (i == n - 1 || !reasoning.empty())) {
          out += std::string(kImStart) + "assistant\n<think>\n" + strip_nl(reasoning) + "\n</think>\n\n" +
                 lstrip_nl(content);
        } else {
          out += std::string(kImStart) + "assistant\n" + content;
        }
      } else {
        out += std::string(kImStart) + "assistant\n" + content;
      }
      for (size_t j = 0; j < m.calls.size(); ++j) {
        if ((j == 0 && !content.empty()) || j > 0) out += "\n";
        out += tool_call_hermes(m.calls[j].first, m.calls[j].second);
      }
      out += std::string(kImEnd) + "\n";
    } else if (role == "tool") {
      if (i == 0 || msgs[i - 1].role != "tool") out += std::string(kImStart) + "user";
      out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
      if (i == n - 1 || msgs[i + 1].role != "tool") out += std::string(kImEnd) + "\n";
    }
  }
  return out;
}

std::string render_qwen35(const std::vector<Msg>& msgs, const std::vector<json::Value>& tools,
                          const std::string& format_system) {
  std::string out;
  const bool first_system = msgs[0].role == "system";
  const std::string sys_text = first_system ? trim_ws(msgs[0].content) : trim_ws(format_system);
  if (!tools.empty()) {
    out += std::string(kImStart) + "system\n" + kXmlHead;
    for (const json::Value& t : tools) out += "\n" + dump_json(t);
    out += kXmlTail;
    if (!sys_text.empty()) out += "\n\n" + sys_text;
    out += std::string(kImEnd) + "\n";
  } else if (first_system || !sys_text.empty()) {
    out += std::string(kImStart) + "system\n" + sys_text + kImEnd + "\n";
  }

  long last_query = -1;
  for (long i = long(msgs.size()) - 1; i >= 0; --i) {
    const Msg& m = msgs[size_t(i)];
    if (m.role != "user") continue;
    const std::string c = trim_ws(m.content);
    if (!(c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 &&
          c.compare(c.size() - 16, 16, "</tool_response>") == 0)) {
      last_query = i;
      break;
    }
  }
  if (last_query < 0) fail("no user question in messages");

  const size_t n = msgs.size();
  for (size_t i = 0; i < n; ++i) {
    const Msg& m = msgs[i];
    std::string content = trim_ws(m.content);
    if (m.role == "system") {
      if (i > 0) fail("a system (or developer) message must come first");
    } else if (m.role == "user") {
      out += std::string(kImStart) + "user\n" + content + kImEnd + "\n";
    } else if (m.role == "assistant") {
      std::string reasoning;
      if (m.has_rc) {
        reasoning = m.rc;
      } else {
        split_think(content, &reasoning, &content);
      }
      reasoning = trim_ws(reasoning);
      if (long(i) > last_query) {
        out += std::string(kImStart) + "assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
      } else {
        out += std::string(kImStart) + "assistant\n" + content;
      }
      for (size_t j = 0; j < m.calls.size(); ++j) {
        if (j == 0) out += (trim_ws(content).empty() ? "" : "\n\n") + std::string("<tool_call>\n<function=") + m.calls[j].first + ">\n";
        else out += std::string("\n<tool_call>\n<function=") + m.calls[j].first + ">\n";
        for (const auto& kv : m.calls[j].second.obj) {
          const json::Value& v = kv.second;
          const std::string val = (v.type == json::Value::kObject || v.type == json::Value::kArray)
                                      ? dump_json(v)
                                      : py_str(v);
          out += "<parameter=" + kv.first + ">\n" + val + "\n</parameter>\n";
        }
        out += "</function>\n</tool_call>";
      }
      out += std::string(kImEnd) + "\n";
    } else if (m.role == "tool") {
      if (i > 0 && msgs[i - 1].role != "tool") out += std::string(kImStart) + "user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      if (i == n - 1 || msgs[i + 1].role != "tool") out += std::string(kImEnd) + "\n";
    }
  }
  return out;
}

std::string render_paddle(const std::vector<Msg>& msgs) {
  std::string out = kErnieCls;
  for (const Msg& m : msgs) {
    if (m.role == "tool" || !m.calls.empty()) fail("this model has no tool calls or tool results");
    if (m.role == "user") {
      out += "User: " + m.content + "\n";
    } else if (m.role == "assistant") {
      out += "Assistant:\n" + m.content + kErnieEos;
    } else {
      out += m.content + "\n";
    }
  }
  return out;
}

// ── LFM3 ───────────────────────────────────────────────────────────────────────────────

const json::Value& fn_of(const json::Value& tool) {
  const json::Value* f = tool.find("function");
  return f && f->type == json::Value::kObject ? *f : tool;
}

bool is_deferred(const json::Value& tool) {
  const json::Value& fn = fn_of(tool);
  const json::Value* d = fn.find("defer_loading");
  if (d && truthy(*d)) return true;
  const json::Value* td = tool.find("defer_loading");
  return td && truthy(*td);
}

std::string lfm_tool_json(const json::Value& fn) {
  std::string o = "{";
  bool first = true;
  for (const auto& kv : fn.obj) {
    if (kv.first == "defer_loading") continue;
    if (!first) o += ", ";
    first = false;
    o += dump_string(kv.first) + ": " + dump_json(kv.second);
  }
  return o + "}";
}

std::string lfm_value(const json::Value& v) {
  using T = json::Value;
  if (v.type == T::kString) return v.str;
  if (v.type == T::kBool) return v.b ? "true" : "false";
  if (v.type == T::kNull) return "null";
  if (v.type == T::kNumber) return py_number(v);
  return dump_json(v);
}

std::string lfm_tool_response(const std::string& content) {
  if (content.find("<tool_response>") != std::string::npos) return content;
  return std::string("<tool_response>\n") + content + "\n</tool_response>";
}

std::string render_lfm3(const std::vector<Msg>& all, const std::vector<json::Value>& tools,
                        const std::string& format_system) {
  std::string out = kLfmBos;
  std::string sys_prompt;
  std::vector<Msg> msgs = all;
  if (msgs[0].role == "system") {
    if (!msgs[0].content.empty()) sys_prompt = msgs[0].content;
    msgs.erase(msgs.begin());
  } else {
    sys_prompt = format_system;
  }
  std::vector<std::string> lines;
  for (const json::Value& t : tools)
    if (!is_deferred(t)) lines.push_back(lfm_tool_json(fn_of(t)));
  if (!lines.empty()) {
    sys_prompt += (sys_prompt.empty() ? "" : "\n\n");
    sys_prompt += "<tools>\n";
    for (size_t i = 0; i < lines.size(); ++i) {
      if (i) sys_prompt += "\n";
      sys_prompt += lines[i];
    }
    sys_prompt += "\n</tools>";
  }
  if (!sys_prompt.empty()) out += std::string(kImStart) + "system\n" + sys_prompt + kImEnd + "\n";
  long last_user = -1;
  for (size_t i = 0; i < msgs.size(); ++i)
    if (msgs[i].role == "user") last_user = long(i);
  for (size_t i = 0; i < msgs.size(); ++i) {
    const Msg& m = msgs[i];
    out += std::string(kImStart) + m.role + "\n";
    if (m.role == "assistant") {
      const bool keep = long(i) > last_user;
      const std::string& raw = m.content;
      if (m.has_rc && keep) {
        out += std::string(kThinkOpen) + m.rc + kThinkClose;
      } else if (keep && raw.find(kThinkClose) == std::string::npos) {
        out += std::string(kThinkOpen) + kThinkClose;
      }
      std::string content = raw;
      if (!keep) {
        const size_t k = content.rfind(kThinkClose);
        if (k != std::string::npos) content = trim_ws(content.substr(k + std::string(kThinkClose).size()));
        content = std::string(kThinkOpen) + kThinkClose + content;
      }
      out += content;
      for (size_t j = 0; j < m.calls.size(); ++j) {
        out += (j ? "\n\n" : "") + std::string("<tool_call>\n<function=") + m.calls[j].first + ">\n";
        for (const auto& kv : m.calls[j].second.obj)
          out += "<parameter=" + kv.first + ">\n" + lfm_value(kv.second) + "\n</parameter>\n";
        out += "</function>\n</tool_call>";
      }
    } else if (m.role == "tool") {
      out += lfm_tool_response(m.content);
    } else if (!m.content.empty()) {
      out += m.content;
    }
    out += std::string(kImEnd) + "\n";
  }
  return out;
}

// ── MiniCPM5 ─────────────────────────────────────────────────────────────────────────────

const char* kMinicpmToolsHead =
    "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const char* kMinicpmToolsTail =
    "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are "
    "needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, "
    "return an XML object within <function ... </function> using:\n<function "
    "name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be "
    "multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param "
    "name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
  if (from.empty()) return s;
  for (size_t pos = 0; (pos = s.find(from, pos)) != std::string::npos; pos += to.size()) s.replace(pos, from.size(), to);
  return s;
}

std::string py_repr_string(const std::string& s) {
  const bool has_sq = s.find('\'') != std::string::npos;
  const bool has_dq = s.find('"') != std::string::npos;
  const char q = (has_sq && !has_dq) ? '"' : '\'';
  std::string o(1, q);
  for (const unsigned char c : s) {
    if (c == '\\') o += "\\\\";
    else if (c == static_cast<unsigned char>(q)) o += std::string("\\") + char(q);
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c < 0x20 || c == 0x7f) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\x%02x", c);
      o += buf;
    } else {
      o += char(c);
    }
  }
  o += q;
  return o;
}

// Python str() of a JSON value (what Jinja's {{ value }} prints for non-string values).
std::string py_repr(const json::Value& v) {
  using T = json::Value;
  switch (v.type) {
    case T::kNull: return "None";
    case T::kBool: return v.b ? "True" : "False";
    case T::kNumber: return py_number(v);
    case T::kString: return py_repr_string(v.str);
    case T::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) o += (i ? ", " : "") + py_repr(v.arr[i]);
      return o + "]";
    }
    case T::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i)
        o += (i ? ", " : "") + py_repr_string(v.obj[i].first) + ": " + py_repr(v.obj[i].second);
      return o + "}";
    }
  }
  return "None";
}

std::string render_minicpm(const std::vector<Msg>& msgs, const std::vector<json::Value>& tools) {
  std::string out = "<s>";
  if (!tools.empty()) {
    std::string defs = kMinicpmToolsHead;
    for (const json::Value& t : tools) defs += "\n" + dump_json(t);
    defs += kMinicpmToolsTail;
    out += std::string(kImStart) + "system\n";
    if (msgs[0].role == "system") {
      const std::string& c = msgs[0].content;
      if (c.find("<tool_def_sep>") != std::string::npos) out += replace_all(c, "<tool_def_sep>", defs);
      else out += c + "\n\n" + defs;
    } else {
      out += ltrim_ws(defs);
    }
    out += std::string(kImEnd) + "\n";
  } else if (msgs[0].role == "system") {
    out += std::string(kImStart) + "system\n" + msgs[0].content + kImEnd + "\n";
  }
  const size_t n = msgs.size();
  for (size_t i = 0; i < n; ++i) {
    const Msg& m = msgs[i];
    std::string content = m.content;
    if (m.role == "user" || (m.role == "system" && i > 0)) {
      out += std::string(kImStart) + m.role + "\n" + content + kImEnd + "\n";
    } else if (m.role == "assistant") {
      std::string reasoning;
      if (m.has_rc) {
        reasoning = m.rc;
      } else if (content.find(kThinkClose) != std::string::npos) {
        split_think(content, &reasoning, &content);
      }
      if (!reasoning.empty()) {
        out += std::string(kImStart) + "assistant\n<think>\n" + strip_nl(reasoning) + "\n</think>\n\n" +
               lstrip_nl(content);
      } else if (content.find(kThinkOpen) == std::string::npos && content.find(kThinkClose) == std::string::npos) {
        out += std::string(kImStart) + "assistant\n<think>\n\n</think>\n\n" + lstrip_nl(content);
      } else {
        out += std::string(kImStart) + "assistant\n" + content;
      }
      for (size_t j = 0; j < m.calls.size(); ++j) {
        if ((j == 0 && !content.empty()) || j > 0) out += "\n";
        out += "<function name=\"" + m.calls[j].first + "\">";
        for (const auto& kv : m.calls[j].second.obj) {
          out += "<param name=\"" + kv.first + "\">";
          const json::Value& v = kv.second;
          if (v.type == json::Value::kString && (v.str.find('<') != std::string::npos ||
                                                 v.str.find('&') != std::string::npos ||
                                                 v.str.find('\n') != std::string::npos))
            out += "<![CDATA[" + v.str + "]]>";
          else if (v.type == json::Value::kString)
            out += v.str;
          else
            out += py_repr(v);
          out += "</param>";
        }
        out += "</function>";
      }
      out += std::string(kImEnd) + "\n";
    } else if (m.role == "tool") {
      if (i == 0 || msgs[i - 1].role != "tool") out += std::string(kImStart) + "user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      if (i == n - 1 || msgs[i + 1].role != "tool") out += std::string(kImEnd) + "\n";
    }
  }
  return out;
}

// ── Nanbeige4.3 ──────────────────────────────────────────────────────────────────────────

const char* kNanbeigeToolsSystem =
    "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，"
    "请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，"
    "请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";
const char* kNanbeigeDefaultSystem = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";
const char* kNanbeigeHermesHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const char* kNanbeigeHermesTail =
    "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML "
    "format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call><|im_end|>\n";

std::string render_nanbeige(const std::vector<Msg>& msgs, const std::vector<json::Value>& tools) {
  std::string out;
  if (!tools.empty()) {
    out += std::string(kImStart) + "system\n";
    if (msgs[0].role == "system") out += msgs[0].content + "\n\n";
    else out += kNanbeigeToolsSystem;
    out += kNanbeigeHermesHead;
    for (const json::Value& t : tools) out += "\n" + dump_json(t);
    out += kNanbeigeHermesTail;
  } else {
    out += std::string(kImStart) + "system\n" +
           (msgs[0].role == "system" ? msgs[0].content : std::string(kNanbeigeDefaultSystem)) + kImEnd + "\n";
  }
  const size_t n = msgs.size();
  for (size_t i = 0; i < n; ++i) {
    const Msg& m = msgs[i];
    std::string content = m.content;
    if (m.role == "system") {
      if (i > 0) fail("a system (or developer) message must come first");
    } else if (m.role == "assistant") {
      std::string reasoning;
      if (m.has_rc) {
        reasoning = m.rc;
      } else if (content.find(kThinkClose) != std::string::npos) {
        split_think(content, &reasoning, &content);
      }
      content = trim_ws(content);
      reasoning = trim_ws(reasoning);
      out += std::string(kImStart) + "assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
      for (size_t j = 0; j < m.calls.size(); ++j) {
        if (j == 0) {
          if (!trim_ws(content).empty())
            out += "\n\n<tool_call>\n<function=" + m.calls[j].first + ">\n";
          else
            out += "<tool_call>\n<function=" + m.calls[j].first + ">\n";
        } else {
          out += "\n<tool_call>\n<function=" + m.calls[j].first + ">\n";
        }
        for (const auto& kv : m.calls[j].second.obj) {
          out += "<parameter=" + kv.first + ">\n";
          if (kv.second.type == json::Value::kString) out += kv.second.str;
          else out += dump_json(kv.second);
          out += "\n</parameter>\n";
        }
        out += "</function>\n</tool_call>";
      }
      out += std::string(kImEnd) + "\n";
    } else if (m.role == "tool") {
      if (i > 0 && msgs[i - 1].role != "tool") out += std::string(kImStart) + "user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      if (i == n - 1 || msgs[i + 1].role != "tool") out += std::string(kImEnd) + "\n";
    } else if (!m.role.empty()) {
      out += std::string(kImStart) + m.role + "\n" + content + kImEnd + "\n";
    }
  }
  return out;
}

// ── Spark-X2.6 ───────────────────────────────────────────────────────────────────────────

const char* kSparkBos = "<｜start▁of▁sentence｜>";
const char* kSparkEos = "<｜end▁of▁sentence｜>";
const char* kSparkReasoningHigh =
    "\n`thinking_effort` guides on how much to think in your thinking channel (not including the response "
    "channel), supported values include `low` and `high`.\nNow the system is invoked with `thinking_effort=high`.";

std::string render_spark(const std::vector<Msg>& msgs, const std::vector<json::Value>& tools, bool thinking) {
  std::string out = std::string(kSparkBos) + "<|System|>\n" + "you are a helpful assistant.";
  if (thinking) out += kSparkReasoningHigh;
  const std::string initial = msgs[0].role == "system" ? msgs[0].content : "";
  if (!tools.empty()) {
    out += "\n\n## Tools\nYou have access to the following functions:\n<tools>";
    for (const json::Value& t : tools) {
      const json::Value* fn = t.find("function");
      if (!fn || fn->type != json::Value::kObject) fail("a tool needs function");
      out += "\n" + dump_json_compact(*fn);
    }
    out += "\n</tools>";
  }
  if (!initial.empty()) out += "\n\n" + initial;
  out += kSparkEos;
  const size_t n = msgs.size();
  for (size_t i = 0; i < n; ++i) {
    const Msg& m = msgs[i];
    if (m.role == "system") {
      if (i > 0) out += std::string(kSparkBos) + "<|System|>\n" + m.content + kSparkEos;
    } else if (m.role == "user") {
      out += std::string(kSparkBos) + "<|User|>" + m.content + kSparkEos;
    } else if (m.role == "assistant") {
      const std::string rc = m.has_rc ? m.rc : "";
      out += std::string(kSparkBos) + "<|Bot|>";
      if (!rc.empty()) out += "<think>" + rc + "</think>";
      else out += "</think>";
      if (!m.content.empty()) out += m.content;
      for (const auto& c : m.calls) {
        out += "<tool_call>" + c.first;
        for (const auto& kv : c.second.obj) {
          out += "<arg_key>" + kv.first + "</arg_key><arg_value>";
          if (kv.second.type == json::Value::kString) out += kv.second.str;
          else out += dump_json(kv.second);
          out += "</arg_value>";
        }
        out += "</tool_call>";
      }
      out += kSparkEos;
    } else if (m.role == "tool") {
      if (i == 0 || msgs[i - 1].role != "tool") out += std::string(kSparkBos) + "<|Tool|>";
      out += "<tool_response>" + m.content + "</tool_response>";
      if (i == n - 1 || msgs[i + 1].role != "tool") out += kSparkEos;
    }
  }
  return out;
}

const char* kDialects[] = {"qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5", "lfm3", "paddleocr_vl", "minicpm",
                           "nanbeige", "spark"};

}  // namespace

ChatFormat::ChatFormat() : think_off_(kClosedThink) {}
ChatFormat::ChatFormat(const std::string& dialect) : dialect_(dialect), think_off_(kClosedThink) {
  if (!dialect.empty()) {
    bool ok = false;
    for (const char* d : kDialects)
      if (dialect == d) ok = true;
    if (!ok) fail("unknown chat dialect \"" + dialect + "\"");
  }
}

ChatFormat ChatFormat::load_model(const std::string& model_dir) {
  const std::string path = model_dir + "/model.json";
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const json::Value root = parse_json(text, path);
  const json::Value* tok = root.find("tokenizer");
  if (!tok || tok->type != json::Value::kObject) return ChatFormat();
  const json::Value* d = tok->find("chat_dialect");
  if (!d || d->type == json::Value::kNull) return ChatFormat();
  return ChatFormat(d->string());
}

bool ChatFormat::thinks() const {
  return dialect_ == "qwen3" || dialect_ == "qwen3.5" || dialect_ == "lfm3" || dialect_ == "minicpm" ||
         dialect_ == "nanbeige" || dialect_ == "spark";
}

std::string ChatFormat::opener(bool enable_thinking) const {
  if (dialect_ == "paddleocr_vl") return "Assistant:\n";
  if (dialect_ == "spark")
    return std::string(kSparkBos) + "<|Bot|>" + (enable_thinking ? "<think>" : "</think>");
  std::string tail;
  if (dialect_ == "qwen3.5" || dialect_ == "minicpm" || dialect_ == "nanbeige") {
    tail = enable_thinking ? "<think>\n" : kClosedThink;
  } else if (dialect_ == "lfm3") {
    tail = enable_thinking ? kThinkOpen : std::string(kThinkOpen) + kThinkClose;
  } else {
    tail = enable_thinking ? think_on_ : think_off_;
  }
  return std::string(kImStart) + "assistant\n" + tail;
}

std::string ChatFormat::render_history(const std::vector<ChatMessage>& messages, bool enable_thinking,
                                       const std::vector<std::string>& tools_json) const {
  std::vector<Msg> msgs = to_msgs(messages);
  std::vector<json::Value> tools = parse_tools(tools_json);
  if (dialect_ == "lfm3") return render_lfm3(msgs, tools, system_);
  if (dialect_ == "paddleocr_vl") {
    if (!tools.empty()) fail("this model declares no tool-calling format (chat.dialect), so it cannot be given tools");
    return render_paddle(msgs);
  }
  if (!tools.empty() && dialect_.empty())
    fail("this model declares no tool-calling format (chat.dialect), so it cannot be given tools");
  if (dialect_.empty()) return render_plain(msgs);
  if (dialect_ == "qwen3.5") return render_qwen35(msgs, tools, system_);
  if (dialect_ == "minicpm") return render_minicpm(msgs, tools);
  if (dialect_ == "nanbeige") return render_nanbeige(msgs, tools);
  if (dialect_ == "spark") return render_spark(msgs, tools, enable_thinking);
  return render_hermes(dialect_, msgs, tools, system_);
}

std::string ChatFormat::render(const std::vector<ChatMessage>& messages, bool enable_thinking,
                               const std::vector<std::string>& tools_json) const {
  return render_history(messages, enable_thinking, tools_json) + opener(enable_thinking);
}

}  // namespace rcdl::llm
