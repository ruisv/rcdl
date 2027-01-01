// SPDX-License-Identifier: Apache-2.0
//
// JSON values as text the way Python writes them, and Python's str.strip():
// the chat templates and StartLux-Decision's prompts were trained on text a
// Python program made, so a number or a space written otherwise is another
// prompt. Internal.
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "json.h"
#include "unicode_tables.h"

namespace rcdl::llm::json_text {

/// x in scientific form ("d.ddde+XX"), the shortest digits that read back as it —
/// what `std::to_chars(..., chars_format::scientific)` writes. gcc 10's
/// libstdc++ has no floating-point to_chars (gcc 11 got it), so there the
/// digits come from the shortest %.*e that strtod reads back as x, with
/// mantissa zeros trimmed.
///
/// The precision scan starts at zero on purpose: starting at 15 (16
/// significant digits) still round-trips, but turns 0.009 into
/// "8.999999999999999e-03" instead of Python's "9e-03" (repr "0.009"). This
/// is also the gcc10 fallback used by pyFloat(); it stays callable on new
/// compilers so tests exercise it everywhere.
inline std::string pySciFallback(double x) {
  char buf[64];
  for (int prec = 0; prec <= 16; ++prec) {
    std::snprintf(buf, sizeof buf, "%.*e", prec, x);
    if (std::strtod(buf, nullptr) == x) break;
  }
  std::string s(buf);
  const size_t e = s.find('e');
  size_t last = e;
  while (last > 2 && s[last - 1] == '0') --last;
  if (last > 2 && s[last - 1] == '.') --last;
  return s.substr(0, last) + s.substr(e);
}

inline std::string pySci(double x) {
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
  return std::string(buf, r.ptr);
#else
  return pySciFallback(x);
#endif
}

inline std::string pyFloatFromSci(double x, std::string s) {
  if (std::isnan(x)) return "NaN";  // (json.dumps' words)
  if (std::isinf(x)) return x < 0 ? "-Infinity" : "Infinity";
  const std::string sign = s[0] == '-' ? "-" : "";
  if (!sign.empty()) s.erase(0, 1);
  const size_t e = s.find('e');
  const int exp = std::atoi(s.c_str() + e + 1);
  std::string digits = s.substr(0, 1) + (e > 2 ? s.substr(2, e - 2) : "");
  const int n = int(digits.size());
  if (exp < -4 || exp >= 16) {
    char tail[16];
    std::snprintf(tail, sizeof tail, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    return sign + digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + tail;
  }
  if (exp < 0) return sign + "0." + std::string(size_t(-exp - 1), '0') + digits;
  if (n <= exp + 1) return sign + digits + std::string(size_t(exp + 1 - n), '0') + ".0";
  return sign + digits.substr(0, size_t(exp) + 1) + "." + digits.substr(size_t(exp) + 1);
}

inline std::string pyFloatFallback(double x) {
  if (std::isnan(x)) return "NaN";  // (json.dumps' words)
  if (std::isinf(x)) return x < 0 ? "-Infinity" : "Infinity";
  return pyFloatFromSci(x, pySciFallback(x));
}

/// repr() of a float: the shortest digits that read back as it, with an exponent below 1e-4 and
/// from 1e16 on.
inline std::string pyFloat(double x) {
  return pyFloatFromSci(x, pySci(x));  // scientific is d.ddde+XX
}

/// A number: an integer as it was written (Python's are exact at any length), else pyFloat().
inline std::string pyNumber(const json::Value& v) {
  if (!v.is_int) return pyFloat(v.num);
  if (!v.str.empty()) return v.str == "-0" ? "0" : v.str;
  char buf[32];  // (one made here, not read)
  std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(v.num));
  return buf;
}

inline std::string dumpString(const std::string& s) {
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

/// json.dumps(v, ensure_ascii=False); compact: with separators=(',', ':').
inline std::string dumpJson(const json::Value& v, bool compact = false) {
  using T = json::Value;
  const char* comma = compact ? "," : ", ";
  const char* colon = compact ? ":" : ": ";
  switch (v.type) {
    case T::kNull: return "null";
    case T::kBool: return v.b ? "true" : "false";
    case T::kNumber: return pyNumber(v);
    case T::kString: return dumpString(v.str);
    case T::kArray: {
      std::string o = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) o += comma;
        o += dumpJson(v.arr[i], compact);
      }
      return o + "]";
    }
    case T::kObject: {
      std::string o = "{";
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i) o += comma;
        o += dumpString(v.obj[i].first) + colon + dumpJson(v.obj[i].second, compact);
      }
      return o + "}";
    }
  }
  return "null";
}

/// The code point at byte i and its length (a malformed byte: itself, 1).
inline uint32_t codePointAt(const std::string& s, size_t i, size_t* len) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
  *len = 1;
  if (n == 1 || i + n > s.size()) return c;
  uint32_t v = c & (0xFFu >> (n + 1));
  for (size_t k = 1; k < n; ++k) {
    const unsigned char d = static_cast<unsigned char>(s[i + k]);
    if ((d & 0xC0) != 0x80) return c;
    v = (v << 6) | (d & 0x3Fu);
  }
  *len = n;
  return v;
}

/// str.isspace(): Unicode's white space and the four ASCII separators.
inline bool pySpace(uint32_t cp) { return (cp >= 0x1C && cp <= 0x1F) || unicode::is_space(cp); }

/// The code points of s.
inline size_t lengthOf(const std::string& s) {
  size_t n = 0;
  for (const char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
  return n;
}

inline std::string lstrip(const std::string& s) {
  size_t i = 0, n = 0;
  while (i < s.size() && pySpace(codePointAt(s, i, &n))) i += n;
  return s.substr(i);
}
inline std::string rstrip(const std::string& s) {
  size_t e = s.size();
  while (e > 0) {
    size_t p = e - 1, n = 0;
    while (p > 0 && (static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) --p;
    if (!pySpace(codePointAt(s, p, &n)) || p + n != e) break;
    e = p;
  }
  return s.substr(0, e);
}
inline std::string strip(const std::string& s) { return lstrip(rstrip(s)); }

}  // namespace rcdl::llm::json_text
