// Test driver for rcdl::llm::ChatFormat, used by tests/test_llm_chatfmt_cpp.py.
// Pure logic (no NPU), builds anywhere:
//
//   c++ -std=c++17 -O2 -I include -I src/llm src/llm/chat_format.cc \
//       tests/native/chatfmt_driver.cc -o chatfmt_driver
//
// stdin: one JSON request per line:
//   {"dialect": "...", "thinking": false,
//    "messages": [{"role": ..., "content": ..., "reasoning_content": ...,
//                  "tool_calls": [{"function": {"name": ..., "arguments": <object or JSON string>}}]}],
//    "tools_json": ["<JSON of a tool object>", ...]}
// stdout: "OK <hex UTF-8 of render()>" or "ERR <hex of the error message>".
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "json.h"
#include "rcdl/llm/chat_format.h"

static std::string tohex(const std::string& s) {
  static const char* d = "0123456789abcdef";
  std::string o;
  for (const unsigned char c : s) {
    o += d[c >> 4];
    o += d[c & 15];
  }
  return o;
}

// Python-compatible dump for an object-valued arguments field (json.dumps,
// ensure_ascii=False, default separators); the test passes objects as JSON.
static std::string dump(const rcdl::llm::json::Value& v) {
  using T = rcdl::llm::json::Value;
  switch (v.type) {
    case T::kNull: return "null";
    case T::kBool: return v.b ? "true" : "false";
    case T::kNumber: {
      char buf[64];
      if (v.is_int) std::snprintf(buf, sizeof buf, "%.0f", v.num);
      else std::snprintf(buf, sizeof buf, "%.17g", v.num);
      return buf;
    }
    case T::kString: {
      std::string o = "\"";
      for (unsigned char c : v.str) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o += char(c);
      }
      return o + "\"";
    }
    case T::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) o += (i ? ", " : "") + dump(v.arr[i]);
      return o + "]";
    }
    case T::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i)
        o += (i ? ", " : "") + dump(rcdl::llm::json::Value{T::kString, false, 0, false, v.obj[i].first, {}, {}}) + ": " +
             dump(v.obj[i].second);
      return o + "}";
    }
  }
  return "null";
}

int main() {
  using namespace rcdl::llm;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    try {
      const json::Value req = json::parse(line);
      const std::string dialect = req.find("dialect") ? req.find("dialect")->string() : "";
      const bool thinking = req.find("thinking") && req.find("thinking")->b;
      const ChatFormat fmt(dialect);
      std::vector<ChatMessage> msgs;
      if (const json::Value* mv = req.find("messages")) {
        for (const json::Value& m : mv->arr) {
          ChatMessage cm;
          cm.role = m.find("role")->string();
          const json::Value* c = m.find("content");
          if (c && c->type == json::Value::kString) cm.content = c->str;
          if (const json::Value* rc = m.find("reasoning_content")) {
            if (rc->type == json::Value::kString) {
              cm.has_reasoning_content = true;
              cm.reasoning_content = rc->str;
            }
          }
          if (const json::Value* tcs = m.find("tool_calls")) {
            for (const json::Value& tc : tcs->arr) {
              const json::Value* fn = tc.find("function");
              if (!fn) fn = &tc;
              ChatMessage::ToolCall call;
              call.name = fn->find("name")->string();
              const json::Value* args = fn->find("arguments");
              if (args) call.arguments = args->type == json::Value::kString ? args->str : dump(*args);
              cm.tool_calls.push_back(call);
            }
          }
          msgs.push_back(cm);
        }
      }
      std::vector<std::string> tools;
      if (const json::Value* tv = req.find("tools_json"))
        for (const json::Value& t : tv->arr) tools.push_back(t.string());
      try {
        std::printf("OK %s\n", tohex(fmt.render(msgs, thinking, tools)).c_str());
      } catch (const std::exception& e) {
        std::printf("ERR %s\n", tohex(e.what()).c_str());
      }
    } catch (const std::exception& e) {
      std::printf("FATAL %s\n", e.what());
    }
    std::fflush(stdout);
  }
  return 0;
}
