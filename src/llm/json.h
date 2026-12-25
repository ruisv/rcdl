// SPDX-License-Identifier: Apache-2.0
//
// A small JSON reader for the language-model directory (model.json, the
// tokenizer's files, a safetensors file's header) and for a request's JSON,
// which nobody has checked: it follows the JSON grammar, limits the depth and
// throws rcdl::Error for anything else. Objects keep their keys in file order.
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "rcdl/core/status.h"

namespace rcdl::llm::json {

struct Value {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
  bool b = false;
  double num = 0;
  bool is_int = false;  // written without a fraction or exponent
  std::string str;      // a string's text; a number's as it was written
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  const Value* find(const std::string& key) const {
    for (auto it = obj.rbegin(); it != obj.rend(); ++it)  // (a key given twice: the last one, as in Python)
      if (it->first == key) return &it->second;
    return nullptr;
  }
  const Value& at(const std::string& key) const {
    const Value* v = find(key);
    if (!v) throw Error(-1, "RCDL llm: \"" + key + "\" missing in JSON");
    return *v;
  }
  const Value& operator[](size_t i) const {
    if (i >= arr.size()) throw Error(-1, "RCDL llm: a JSON array too short");
    return arr[i];
  }
  size_t size() const { return type == kArray ? arr.size() : obj.size(); }
  double number() const {
    if (type != kNumber) throw Error(-1, "RCDL llm: a JSON number expected");
    return num;
  }
  /// A whole number within int (5 and 5.0; 5.5 and 1e10 throw).
  int integer() const {
    const double v = number();
    if (!(v >= INT_MIN && v <= INT_MAX) || v != std::floor(v))
      throw Error(-1, "RCDL llm: a JSON integer expected, not " + str);
    return int(v);
  }
  const std::string& string() const {
    if (type != kString) throw Error(-1, "RCDL llm: a JSON string expected");
    return str;
  }
};

class Parser {
 public:
  explicit Parser(const std::string& s) : s_(s) {}
  Value parse() {
    Value v = value();
    ws();
    if (i_ != s_.size()) fail("trailing characters");
    return v;
  }

 private:
  [[noreturn]] void fail(const char* what) const {
    throw Error(-1, std::string("RCDL llm: bad JSON (") + what + ") at byte " + std::to_string(i_));
  }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  bool eat(char c) {
    ws();
    if (i_ < s_.size() && s_[i_] == c) {
      ++i_;
      return true;
    }
    return false;
  }
  void expect(char c) {
    if (!eat(c)) fail("unexpected character");
  }
  static void utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) {
      o += char(cp);
    } else if (cp < 0x800) {
      o += char(0xc0 | (cp >> 6));
      o += char(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
      o += char(0xe0 | (cp >> 12));
      o += char(0x80 | ((cp >> 6) & 0x3f));
      o += char(0x80 | (cp & 0x3f));
    } else {
      o += char(0xf0 | (cp >> 18));
      o += char(0x80 | ((cp >> 12) & 0x3f));
      o += char(0x80 | ((cp >> 6) & 0x3f));
      o += char(0x80 | (cp & 0x3f));
    }
  }
  unsigned hex4() {
    if (s_.size() - i_ < 4) fail("short \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k, ++i_) {
      const char c = s_[i_];
      const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
      if (d < 0) fail("bad \\u escape");
      v = v * 16 + unsigned(d);
    }
    return v;
  }
  std::string string() {
    expect('"');
    std::string o;
    while (i_ < s_.size() && s_[i_] != '"') {
      char c = s_[i_++];
      if (c != '\\') {
        o += c;
        continue;
      }
      if (i_ >= s_.size()) fail("short escape");
      c = s_[i_++];
      switch (c) {
        case 'n': o += '\n'; break;
        case 't': o += '\t'; break;
        case 'r': o += '\r'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xd800 && cp < 0xe000) {  // (no character by itself: two make one)
            if (cp >= 0xdc00 || s_.compare(i_, 2, "\\u") != 0) fail("half a surrogate pair");
            i_ += 2;
            const unsigned lo = hex4();
            if (lo < 0xdc00 || lo > 0xdfff) fail("half a surrogate pair");
            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
          }
          utf8(o, cp);
          break;
        }
        case '"': case '\\': case '/': o += c; break;
        default: fail("unknown escape");
      }
    }
    if (i_ >= s_.size()) fail("unterminated string");
    ++i_;
    return o;
  }
  /// A number by JSON's grammar: no "+1", ".5", "01", "0x10", "nan".
  void number(Value& v) {
    const size_t start = i_;
    auto digits = [&] {
      const size_t a = i_;
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
      return i_ - a;
    };
    if (s_[i_] == '-') ++i_;
    const size_t first = i_, n = digits();
    if (n == 0) fail("unexpected character");
    if (n > 1 && s_[first] == '0') fail("a number with a leading 0");
    v.is_int = true;
    if (i_ < s_.size() && s_[i_] == '.') {
      ++i_;
      v.is_int = false;
      if (digits() == 0) fail("bad number");
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      ++i_;
      v.is_int = false;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      if (digits() == 0) fail("bad number");
    }
    v.type = Value::kNumber;
    v.str = s_.substr(start, i_ - start);
    v.num = std::strtod(v.str.c_str(), nullptr);
    if (!std::isfinite(v.num)) fail("a number too large");
  }
  static constexpr int kMaxDepth = 200;
  struct Deeper {
    explicit Deeper(Parser& p) : p_(p) {
      if (++p_.depth_ > kMaxDepth) p_.fail("nested too deep");
    }
    ~Deeper() { --p_.depth_; }
    Parser& p_;
  };
  Value value() {
    const Deeper deeper(*this);
    ws();
    if (i_ >= s_.size()) fail("unexpected end");
    Value v;
    const char c = s_[i_];
    if (c == '{') {
      ++i_;
      v.type = Value::kObject;
      if (eat('}')) return v;
      do {
        ws();
        std::string k = string();
        expect(':');
        v.obj.emplace_back(std::move(k), value());
      } while (eat(','));
      expect('}');
    } else if (c == '[') {
      ++i_;
      v.type = Value::kArray;
      if (eat(']')) return v;
      do v.arr.push_back(value());
      while (eat(','));
      expect(']');
    } else if (c == '"') {
      v.type = Value::kString;
      v.str = string();
    } else if (s_.compare(i_, 4, "true") == 0) {
      v.type = Value::kBool;
      v.b = true;
      i_ += 4;
    } else if (s_.compare(i_, 5, "false") == 0) {
      v.type = Value::kBool;
      i_ += 5;
    } else if (s_.compare(i_, 4, "null") == 0) {
      i_ += 4;
    } else {
      number(v);
    }
    return v;
  }
  const std::string& s_;
  size_t i_ = 0;
  int depth_ = 0;
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace rcdl::llm::json
