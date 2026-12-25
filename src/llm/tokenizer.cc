// SPDX-License-Identifier: Apache-2.0
//
// Hugging Face tokenizer.json -> text <-> token ids on the board, in C++.
// See include/rcdl/llm/tokenizer.h for what is supported and why.
#include "rcdl/llm/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.h"
#include "unicode_categories.h"
#include "unicode_tables.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("RCDL llm tokenizer: " + what); }

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (f.bad()) fail("cannot read " + path);
  return s;
}

// ── UTF-8 ──────────────────────────────────────────────────────────────────────────────

constexpr uint32_t kRawByte = 0x110000;  // a byte that was not valid UTF-8, plus its value

uint32_t decode_one(const std::string& s, size_t i, size_t* len) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) {
    *len = 1;
    return c;
  }
  int n = 0;
  uint32_t cp = 0, minv = 0;
  if (c >= 0xC2 && c <= 0xDF) { n = 2; cp = c & 0x1F; minv = 0x80; }
  else if (c >= 0xE0 && c <= 0xEF) { n = 3; cp = c & 0x0F; minv = 0x800; }
  else if (c >= 0xF0 && c <= 0xF4) { n = 4; cp = c & 0x07; minv = 0x10000; }
  else { *len = 1; return kRawByte + c; }
  if (i + size_t(n) > s.size()) { *len = 1; return kRawByte + c; }
  for (int k = 1; k < n; ++k) {
    const unsigned char d = static_cast<unsigned char>(s[i + size_t(k)]);
    if ((d & 0xC0) != 0x80) { *len = 1; return kRawByte + c; }
    cp = (cp << 6) | (d & 0x3F);
  }
  if (cp < minv || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) { *len = 1; return kRawByte + c; }
  *len = size_t(n);
  return cp;
}

std::vector<uint32_t> utf8_cps(const std::string& s) {
  std::vector<uint32_t> out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    out.push_back(decode_one(s, i, &n));
    i += n;
  }
  return out;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp >= kRawByte) {
    out += char(cp - kRawByte);
  } else if (cp < 0x80) {
    out += char(cp);
  } else if (cp < 0x800) {
    out += char(0xC0 | (cp >> 6));
    out += char(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += char(0xE0 | (cp >> 12));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  } else {
    out += char(0xF0 | (cp >> 18));
    out += char(0x80 | ((cp >> 12) & 0x3F));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  }
}

std::string utf8_slice(const std::vector<uint32_t>& cps, const std::vector<size_t>& off,
                       const std::string& src, size_t a, size_t b) {
  if (a >= b) return "";
  const size_t sa = off[a], sb = b < cps.size() ? off[b] : src.size();
  return src.substr(sa, sb - sa);
}

// What Rust's String::from_utf8_lossy gives: every ill-formed subsequence
// replaced by U+FFFD (an incomplete trailing sequence is one U+FFFD).
std::string lossy_utf8(const std::string& b) {
  static const char kFffd[] = "\xEF\xBF\xBD";
  std::string out;
  out.reserve(b.size());
  for (size_t i = 0; i < b.size();) {
    const unsigned char c = static_cast<unsigned char>(b[i]);
    if (c < 0x80) {
      out += char(c);
      ++i;
      continue;
    }
    int len;
    uint32_t cp, minv;
    if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; minv = 0x80; }
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; minv = 0x800; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; minv = 0x10000; }
    else { out += kFffd; ++i; continue; }
    size_t j = i + 1;
    bool ok = true;
    while (j < b.size() && j < i + size_t(len)) {
      const unsigned char d = static_cast<unsigned char>(b[j]);
      if ((d & 0xC0) != 0x80) { ok = false; break; }
      cp = (cp << 6) | (d & 0x3F);
      ++j;
    }
    if (j < i + size_t(len)) {
      // Truncated at the end (j == b.size()) or an invalid continuation byte.
      out += kFffd;
      (void)ok;
      i = j;
      continue;
    }
    if (cp < minv || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      out += kFffd;
      i = j;          // consume the whole ill-formed sequence (what from_utf8_lossy does here for these)
      continue;
    }
    append_utf8(out, cp);
    i = j;
  }
  return out;
}

bool valid_utf8(const std::string& s) {
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    if (decode_one(s, i, &n) >= kRawByte) return false;
    i += n;
  }
  return true;
}

// ── ByteLevel's byte <-> unicode-character table (GPT-2's) ─────────────────────────────

const std::array<uint32_t, 256>& byte_to_unicode() {
  static const std::array<uint32_t, 256> t = [] {
    std::array<uint32_t, 256> m{};
    std::array<bool, 256> used{};
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      if (direct) { m[size_t(b)] = uint32_t(b); used[size_t(b)] = true; }
    }
    for (int b = 0; b < 256; ++b) {
      if (!used[size_t(b)]) { m[size_t(b)] = next++; }
    }
    return m;
  }();
  return t;
}

int unicode_to_byte(uint32_t cp) {
  static const std::unordered_map<uint32_t, int> rev = [] {
    std::unordered_map<uint32_t, int> m;
    const auto& fwd = byte_to_unicode();
    for (int b = 0; b < 256; ++b) m[fwd[size_t(b)]] = b;
    return m;
  }();
  const auto it = rev.find(cp);
  return it == rev.end() ? -1 : it->second;
}

// ── NFC (UAX #15) ──────────────────────────────────────────────────────────────────────

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

void decompose_cp(uint32_t cp, std::vector<uint32_t>& out) {
  if (cp >= kSBase && cp < kSBase + kSCount) {
    const uint32_t s = cp - kSBase;
    out.push_back(kLBase + s / kNCount);
    out.push_back(kVBase + (s % kNCount) / kTCount);
    if (s % kTCount) out.push_back(kTBase + s % kTCount);
    return;
  }
  uint8_t n = 0;
  const uint32_t* d = unicode::canonical_decomposition(cp, &n);
  if (!d) {
    out.push_back(cp);
    return;
  }
  for (uint8_t i = 0; i < n; ++i) decompose_cp(d[i], out);
}

bool compose_pair(uint32_t a, uint32_t b, uint32_t* out) {
  if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount) {
    *out = kSBase + (a - kLBase) * kNCount + (b - kVBase) * kTCount;
    return true;
  }
  if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount) {
    *out = a + (b - kTBase);
    return true;
  }
  return unicode::compose_pair(a, b, out);
}

std::string normalize_nfc(const std::string& s) {
  std::vector<uint32_t> d;
  d.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    const uint32_t cp = decode_one(s, i, &n);
    i += n;
    if (cp >= kRawByte) d.push_back(cp);
    else decompose_cp(cp, d);
  }
  // Canonical ordering: insertion sort each run of non-starters by combining class (stable).
  for (size_t i = 1; i < d.size(); ++i) {
    const uint8_t c = unicode::combining_class(d[i]);
    if (!c) continue;
    size_t j = i;
    while (j > 0) {
      const uint8_t p = unicode::combining_class(d[j - 1]);
      if (!p || p <= c) break;
      std::swap(d[j], d[j - 1]);
      --j;
    }
  }
  // Canonical composition.
  std::vector<uint32_t> out;
  out.reserve(d.size());
  long starter = -1;
  uint8_t last_cc = 0;
  for (const uint32_t cp : d) {
    const uint8_t cc = cp >= kRawByte ? 0 : unicode::combining_class(cp);
    if (starter >= 0 && (last_cc < cc || last_cc == 0)) {
      uint32_t comp;
      if (compose_pair(out[size_t(starter)], cp, &comp)) {
        out[size_t(starter)] = comp;
        continue;
      }
    }
    if (cc == 0) {
      starter = long(out.size());
      last_cc = 0;
    } else {
      last_cc = cc;
    }
    out.push_back(cp);
  }
  std::string r;
  r.reserve(s.size());
  for (const uint32_t cp : out) append_utf8(r, cp);
  return r;
}

// ── The GPT-style pre-tokenizer split regexes ──────────────────────────────────────────

struct SplitCfg {
  bool marks = false;     // [\p{L}\p{M}]+ and alt4 excluding \p{M} (Qwen3.5)
  int num = 0;            // 0: \p{N}, 1: \p{N}{1,3}, 2: \p{N}+
  bool cjk = false;       // [一-龥぀-ゟ゠-ヿ]+ (Spark)
  bool spark = false;     // Spark's letter / punctuation / whitespace split
};

const char* kContractionHead = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|";

std::string gpt_pattern(bool marks, int num) {
  std::string p = kContractionHead;
  p += "[^\\r\\n\\p{L}\\p{N}]?";
  p += marks ? "[\\p{L}\\p{M}]+" : "\\p{L}+";
  p += "|";
  p += num == 0 ? "\\p{N}" : (num == 1 ? "\\p{N}{1,3}" : "\\p{N}+");
  p += marks ? "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" : "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*";
  p += "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  return p;
}

bool classify_split(const std::string& pat, SplitCfg* gpt, int* numbers_max) {
  *numbers_max = 0;
  for (int num = 0; num < 3; ++num)
    for (int marks = 0; marks < 2; ++marks)
      if (pat == gpt_pattern(marks != 0, num)) {
        gpt->marks = marks != 0;
        gpt->num = num;
        return true;
      }
  if (pat == "\\p{N}{1,3}") { *numbers_max = 3; return true; }
  if (pat == "\\p{N}+") { *numbers_max = -1; return true; }
  if (pat == "\\p{N}") { *numbers_max = 1; return true; }
  if (pat == "[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+") {
    gpt->cjk = true;
    return true;
  }
  static const char* kSpark =
      "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+";
  if (pat == kSpark) {
    gpt->spark = true;
    return true;
  }
  return false;
}

bool cls_letter(uint32_t cp) { return cp < kRawByte && unicode::is_letter(cp); }
bool cls_number(uint32_t cp) { return cp < kRawByte && unicode::is_number(cp); }
bool cls_space(uint32_t cp) { return cp < kRawByte && unicode::is_space(cp); }
bool cls_mark(uint32_t cp) { return cp < kRawByte && unicode::is_mark(cp); }

size_t gpt_match_at(const std::vector<uint32_t>& c, size_t i, const SplitCfg& cfg) {
  const size_t n = c.size();
  const uint32_t ch = c[i];
  auto letter_class = [&](uint32_t x) { return cls_letter(x) || (cfg.marks && cls_mark(x)); };
  auto eqi = [](uint32_t x, char lo) {
    if (x == uint32_t(lo)) return true;
    return x >= 'A' && x <= 'Z' && uint32_t(x - 'A' + 'a') == uint32_t(lo);
  };
  // 1. contractions
  if (ch == '\'' && i + 1 < n) {
    if (i + 2 < n) {
      if (eqi(c[i + 1], 'r') && eqi(c[i + 2], 'e')) return i + 3;
      if (eqi(c[i + 1], 'v') && eqi(c[i + 2], 'e')) return i + 3;
      if (eqi(c[i + 1], 'l') && eqi(c[i + 2], 'l')) return i + 3;
    }
    if (eqi(c[i + 1], 's') || eqi(c[i + 1], 't') || eqi(c[i + 1], 'm') || eqi(c[i + 1], 'd')) return i + 2;
  }
  // 2. [^\r\n\p{L}\p{N}]?[\p{L}(\p{M})]+
  if (letter_class(ch)) {
    size_t j = i;
    while (j < n && letter_class(c[j])) ++j;
    return j;
  }
  if (ch != '\r' && ch != '\n' && !cls_letter(ch) && !cls_number(ch) && i + 1 < n && letter_class(c[i + 1])) {
    size_t j = i + 1;
    while (j < n && letter_class(c[j])) ++j;
    return j;
  }
  // 3. \p{N} / \p{N}{1,3} / \p{N}+
  if (cls_number(ch)) {
    size_t j = i + 1;
    if (cfg.num == 0) return j;
    const size_t limit = cfg.num == 1 ? 3 : SIZE_MAX;
    while (j < n && j - i < limit && cls_number(c[j])) ++j;
    return j;
  }
  // 4.  ?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*
  auto punct = [&](uint32_t x) {
    return !cls_space(x) && !cls_letter(x) && !cls_number(x) && !(cfg.marks && cls_mark(x));
  };
  size_t j = 0;
  bool matched = false;
  if (ch == ' ' && i + 1 < n && punct(c[i + 1])) { j = i + 1; matched = true; }
  else if (punct(ch)) { j = i; matched = true; }
  if (matched) {
    while (j < n && punct(c[j])) ++j;
    while (j < n && (c[j] == '\r' || c[j] == '\n')) ++j;
    return j;
  }
  // 5. \s*[\r\n]+
  if (cls_space(ch)) {
    size_t e = i;
    while (e < n && cls_space(c[e])) ++e;
    long last = -1;
    for (size_t k = i; k < e; ++k)
      if (c[k] == '\r' || c[k] == '\n') last = long(k);
    if (last >= 0) return size_t(last) + 1;
    // 6. \s+(?!\S)
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    // 7. \s+
    return e;
  }
  return 0;
}

void split_gpt(const std::string& s, const SplitCfg& cfg, std::vector<std::string>& out) {
  std::vector<uint32_t> cps;
  std::vector<size_t> off;
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    cps.push_back(decode_one(s, i, &n));
    off.push_back(i);
    i += n;
  }
  size_t i = 0, seg = 0;
  while (i < cps.size()) {
    size_t e = gpt_match_at(cps, i, cfg);
    if (e > i) {
      if (off[i] > off[seg]) out.push_back(s.substr(off[seg], off[i] - off[seg]));
      out.push_back(utf8_slice(cps, off, s, i, e));
      i = e;
      seg = i;
    } else {
      ++i;
    }
  }
  if (seg < cps.size()) out.push_back(s.substr(off[seg]));
}

void split_numbers(const std::string& s, int max_digits, std::vector<std::string>& out) {
  std::vector<uint32_t> cps;
  std::vector<size_t> off;
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    cps.push_back(decode_one(s, i, &n));
    off.push_back(i);
    i += n;
  }
  const size_t limit = max_digits < 0 ? SIZE_MAX : size_t(max_digits);
  size_t i = 0, seg = 0;
  while (i < cps.size()) {
    if (cls_number(cps[i])) {
      if (off[i] > off[seg]) out.push_back(s.substr(off[seg], off[i] - off[seg]));
      size_t j = i;
      while (j < cps.size() && j - i < limit && cls_number(cps[j])) ++j;
      out.push_back(utf8_slice(cps, off, s, i, j));
      i = j;
      seg = i;
    } else {
      ++i;
    }
  }
  if (seg < cps.size()) out.push_back(s.substr(off[seg]));
}

bool cls_cjk(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF);
}

std::vector<uint32_t> codepoints_of(const std::string& s, std::vector<size_t>* off) {
  std::vector<uint32_t> cps;
  for (size_t i = 0; i < s.size();) {
    size_t n = 0;
    cps.push_back(decode_one(s, i, &n));
    if (off) off->push_back(i);
    i += n;
  }
  return cps;
}

void split_cjk(const std::string& s, std::vector<std::string>& out) {
  std::vector<size_t> off;
  const std::vector<uint32_t> cps = codepoints_of(s, &off);
  size_t i = 0, seg = 0;
  while (i < cps.size()) {
    if (cls_cjk(cps[i])) {
      if (off[i] > off[seg]) out.push_back(s.substr(off[seg], off[i] - off[seg]));
      size_t j = i;
      while (j < cps.size() && cls_cjk(cps[j])) ++j;
      out.push_back(utf8_slice(cps, off, s, i, j));
      i = seg = j;
    } else {
      ++i;
    }
  }
  if (seg < cps.size()) out.push_back(s.substr(off[seg]));
}

size_t spark_match_at(const std::vector<uint32_t>& c, size_t i) {
  const size_t n = c.size();
  const uint32_t ch = c[i];
  auto is_letter = [](uint32_t x) { return cls_letter(x); };
  auto is_mark = [](uint32_t x) { return cls_mark(x); };
  auto is_ps = [](uint32_t x) { return x < kRawByte && unicode::is_punct_or_symbol(x); };
  auto is_ascii_punct = [](uint32_t x) {
    return x >= 0x21 && x <= 0x7E && !(x >= '0' && x <= '9') && !(x >= 'A' && x <= 'Z') && !(x >= 'a' && x <= 'z');
  };
  // 1. [ASCII punctuation][A-Za-z]+
  if (is_ascii_punct(ch)) {
    size_t j = i + 1;
    while (j < n && ((c[j] >= 'A' && c[j] <= 'Z') || (c[j] >= 'a' && c[j] <= 'z'))) ++j;
    if (j > i + 1) return j;
  }
  // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
  if (is_letter(ch) || is_mark(ch)) {
    size_t j = i;
    while (j < n && (is_letter(c[j]) || is_mark(c[j]))) ++j;
    return j;
  }
  if (ch != '\r' && ch != '\n' && !is_ps(ch) && i + 1 < n && (is_letter(c[i + 1]) || is_mark(c[i + 1]))) {
    size_t j = i + 1;
    while (j < n && (is_letter(c[j]) || is_mark(c[j]))) ++j;
    return j;
  }
  // 3.  ?[\p{P}\p{S}]+
  {
    size_t j = i;
    if (c[j] == ' ') ++j;
    if (j < n && is_ps(c[j])) {
      while (j < n && is_ps(c[j])) ++j;
      return j;
    }
  }
  // 4. [\r\n]
  if (ch == '\r' || ch == '\n') return i + 1;
  // 5. \s+(?!\S)
  if (cls_space(ch)) {
    size_t e = i;
    while (e < n && cls_space(c[e])) ++e;
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    return e;  // 6. \s+ (a single whitespace before a non-space)
  }
  return 0;
}

void split_spark(const std::string& s, std::vector<std::string>& out) {
  std::vector<size_t> off;
  const std::vector<uint32_t> cps = codepoints_of(s, &off);
  size_t i = 0, seg = 0;
  while (i < cps.size()) {
    const size_t e = spark_match_at(cps, i);
    if (e > i) {
      if (off[i] > off[seg]) out.push_back(s.substr(off[seg], off[i] - off[seg]));
      out.push_back(utf8_slice(cps, off, s, i, e));
      i = seg = e;
    } else {
      ++i;
    }
  }
  if (seg < cps.size()) out.push_back(s.substr(off[seg]));
}

void split_digits_individual(const std::string& s, std::vector<std::string>& out) {
  std::vector<size_t> off;
  const std::vector<uint32_t> cps = codepoints_of(s, &off);
  size_t i = 0, seg = 0;
  while (i < cps.size()) {
    if (cls_number(cps[i])) {
      if (off[i] > off[seg]) out.push_back(s.substr(off[seg], off[i] - off[seg]));
      out.push_back(utf8_slice(cps, off, s, i, i + 1));
      i = seg = i + 1;
    } else {
      ++i;
    }
  }
  if (seg < cps.size()) out.push_back(s.substr(off[seg]));
}

// ── JSON helpers ───────────────────────────────────────────────────────────────────────

using json::Value;

const Value* field(const Value& v, const char* key) {
  if (v.type != Value::kObject) return nullptr;
  return v.find(key);
}
std::string str_field(const Value& v, const char* key, const std::string& def = "") {
  const Value* p = field(v, key);
  if (!p || p->type == Value::kNull) return def;
  return p->string();
}
bool bool_field(const Value& v, const char* key, bool def = false) {
  const Value* p = field(v, key);
  if (!p || p->type == Value::kNull) return def;
  if (p->type != Value::kBool) fail(std::string(key) + ": a boolean expected");
  return p->b;
}

}  // namespace

struct Tokenizer::Impl {
  struct Added {
    int id = -1;
    std::string content;
    bool special = false, lstrip = false, rstrip = false, single_word = false;
  };
  struct PreTok {
    enum Kind { kSplitGpt, kSplitNumbers, kSplitCjk, kSplitSpark, kDigits, kByteLevel, kMetaspace } kind;
    SplitCfg split;
    int numbers_max = 0;
    bool add_prefix_space = false;
    bool use_regex = false;
    std::string replacement = "\xE2\x96\x81";  // U+2581 ▁
    std::string prepend_scheme = "always";
    bool split_on_replacement = false;
  };
  struct Norm {
    enum Kind { kNfc, kReplace } kind;
    std::string pattern, content;
  };
  struct Decoder {
    enum Kind { kByteLevel, kReplace, kByteFallback, kFuse, kStrip, kMetaspace } kind;
    std::string pattern, content;
    int start = 0, stop = 0;
  };

  std::string path;
  std::unordered_map<std::string, int> vocab;  // the BPE vocabulary (before added tokens)
  std::vector<std::string> id_to_token;        // vocabulary + added tokens
  std::vector<uint8_t> is_special;
  std::vector<Added> added;
  std::unordered_map<unsigned char, std::vector<const Added*>> added_by_first;
  int unk_id = -1;
  bool byte_fallback = false, fuse_unk = false, ignore_merges = false;
  struct Merge {
    int rank;
    int id;
  };
  std::unordered_map<uint64_t, Merge> merges;
  std::vector<int> byte_token_id;  // 256: <0xXX> tokens, or -1
  std::vector<Norm> normalizers;
  std::vector<PreTok> pretoks;
  std::vector<Decoder> decoders;

  // ── loading ──
  void load_json(const Value& root);
  void rebuild_added_index();
  /// Adds the added tokens tokenizer_config.json's added_tokens_decoder lists that the
  /// tokenizer.json does not (Hugging Face's AutoTokenizer reads both files).
  void merge_config_added(const Value& config);

  // ── encode ──
  std::vector<int> encode(const std::string& text) const;
  void process_segment(std::string seg, bool at_input_start, std::vector<int>& out) const;
  void bpe_piece(const std::string& piece, std::vector<int>& out) const;
  int any_token_id(const std::string& tok) const {
    const auto it = vocab.find(tok);
    if (it != vocab.end()) return it->second;
    for (const Added& a : added)
      if (a.content == tok) return a.id;
    return -1;
  }
  const Added* added_at(const std::string& text, size_t pos) const;
  std::string normalize(const std::string& s) const;
  std::vector<std::string> pretokenize(const std::string& s, bool at_input_start) const;
  void apply_pretok(const PreTok& p, const std::string& s, bool at_input_start,
                    std::vector<std::string>& out) const;

  // ── decode ──
  std::string decode_ids(const std::vector<int>& ids, bool skip_special) const;
  std::string run_decoders(const std::vector<std::string>& tokens) const;
};

void Tokenizer::Impl::load_json(const Value& root) {
  const Value* model = field(root, "model");
  if (!model || model->type != Value::kObject) fail("model missing in " + path);
  const std::string type = str_field(*model, "type");
  if (type != "BPE") fail("model type \"" + type + "\" (only BPE tokenizers are supported)");
  const Value* vocabv = field(*model, "vocab");
  if (!vocabv || vocabv->type != Value::kObject) fail("model.vocab missing");
  int max_id = -1;
  vocab.reserve(vocabv->obj.size() * 2);
  std::unordered_map<int, std::string> id_token;
  id_token.reserve(vocabv->obj.size() * 2);
  for (const auto& kv : vocabv->obj) {
    const int id = int(kv.second.number());
    vocab[kv.first] = id;
    id_token[id] = kv.first;
    if (id > max_id) max_id = id;
  }
  byte_fallback = bool_field(*model, "byte_fallback");
  fuse_unk = bool_field(*model, "fuse_unk");
  ignore_merges = bool_field(*model, "ignore_merges");
  const Value* drop = field(*model, "dropout");
  if (drop && drop->type != Value::kNull) {
    const Value* r = field(*drop, "p");
    if (r && r->number() != 0.0) fail("model.dropout is not supported");
  }
  const std::string cpre = str_field(*model, "continuing_subword_prefix");
  const std::string esuf = str_field(*model, "end_of_word_suffix");
  if (!cpre.empty()) fail("continuing_subword_prefix \"" + cpre + "\" is not supported");
  if (!esuf.empty()) fail("end_of_word_suffix \"" + esuf + "\" is not supported");
  // merges
  const Value* merv = field(*model, "merges");
  if (merv && merv->type == Value::kArray) {
    merges.reserve(merv->arr.size() * 2);
    for (size_t rank = 0; rank < merv->arr.size(); ++rank) {
      const Value& m = merv->arr[rank];
      std::string a, b;
      if (m.type == Value::kString) {
        const std::string& s = m.str;
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) continue;
        a = s.substr(0, sp);
        b = s.substr(sp + 1);
      } else if (m.type == Value::kArray && m.arr.size() == 2) {
        a = m.arr[0].string();
        b = m.arr[1].string();
      } else {
        continue;
      }
      const auto ia = vocab.find(a), ib = vocab.find(b);
      if (ia == vocab.end() || ib == vocab.end()) continue;
      const auto im = vocab.find(a + b);
      if (im == vocab.end()) continue;
      const uint64_t key = (uint64_t(uint32_t(ia->second)) << 32) | uint32_t(ib->second);
      // Hugging Face keeps the first occurrence of a pair.
      merges.emplace(key, Merge{int(rank), im->second});
    }
  }
  // added tokens
  const Value* addv = field(root, "added_tokens");
  if (addv && addv->type == Value::kArray) {
    added.reserve(addv->arr.size());
    for (const Value& a : addv->arr) {
      if (a.type != Value::kObject) continue;
      Added t;
      const Value* idv = field(a, "id");
      const Value* cv = field(a, "content");
      if (!idv || !cv || cv->type != Value::kString) continue;
      t.id = int(idv->number());
      t.content = cv->str;
      t.special = bool_field(a, "special", false);
      t.lstrip = bool_field(a, "lstrip", false);
      t.rstrip = bool_field(a, "rstrip", false);
      t.single_word = bool_field(a, "single_word", false);
      added.push_back(std::move(t));
    }
  }
  for (const Added& a : added) {
    if (a.id > max_id) max_id = a.id;
  }
  rebuild_added_index();
  id_to_token.assign(size_t(max_id + 1), "");
  is_special.assign(size_t(max_id + 1), 0);
  for (const auto& kv : id_token) id_to_token[size_t(kv.first)] = kv.second;
  for (const Added& a : added) {
    if (a.id < 0 || a.id > max_id) continue;
    id_to_token[size_t(a.id)] = a.content;
    is_special[size_t(a.id)] = a.special ? 1 : 0;
  }
  const std::string unk_tok = str_field(*model, "unk_token");
  if (!unk_tok.empty()) unk_id = any_token_id(unk_tok);
  byte_token_id.assign(256, -1);
  if (byte_fallback) {
    char buf[16];
    for (int b = 0; b < 256; ++b) {
      std::snprintf(buf, sizeof buf, "<0x%02X>", b);
      byte_token_id[size_t(b)] = any_token_id(buf);
    }
  }
  // normalizer
  const Value* norm = field(root, "normalizer");
  if (norm && norm->type != Value::kNull) {
    struct Walk {
      static void norm(Tokenizer::Impl& self, const Value& n) {
        if (n.type != Value::kObject) return;
        const std::string t = str_field(n, "type");
        if (t == "Sequence") {
          const Value* ns = field(n, "normalizers");
          if (ns && ns->type == Value::kArray)
            for (const Value& c : ns->arr) norm(self, c);
        } else if (t == "NFC") {
          self.normalizers.push_back({Norm::kNfc, "", ""});
        } else if (t == "Replace") {
          const Value* pat = field(n, "pattern");
          if (!pat || pat->type != Value::kObject) fail("normalizer Replace: pattern missing");
          const Value* strp = field(*pat, "String");
          if (!strp) fail("normalizer Replace: only a String pattern is supported");
          self.normalizers.push_back({Norm::kReplace, strp->string(), str_field(n, "content")});
        } else {
          fail("normalizer " + t + " is not supported");
        }
      }
    };
    Walk::norm(*this, *norm);
  }
  // pre-tokenizer
  const Value* pre = field(root, "pre_tokenizer");
  if (pre && pre->type != Value::kNull) {
    struct Walk {
      static void pre(Tokenizer::Impl& self, const Value& n) {
        if (n.type != Value::kObject) return;
        const std::string t = str_field(n, "type");
        if (t == "Sequence") {
          const Value* ps = field(n, "pretokenizers");
          if (ps && ps->type == Value::kArray)
            for (const Value& c : ps->arr) pre(self, c);
        } else if (t == "Split") {
          const Value* pat = field(n, "pattern");
          if (!pat || pat->type != Value::kObject) fail("Split: pattern missing");
          const Value* rx = field(*pat, "Regex");
          if (!rx) fail("Split: only a Regex pattern is supported");
          const std::string behavior = str_field(n, "behavior", "Isolated");
          if (behavior != "Isolated") fail("Split behavior " + behavior + " is not supported");
          if (bool_field(n, "invert", false)) fail("Split with invert: true is not supported");
          PreTok p{};
          if (classify_split(rx->string(), &p.split, &p.numbers_max)) {
            if (p.split.cjk) p.kind = PreTok::kSplitCjk;
            else if (p.split.spark) p.kind = PreTok::kSplitSpark;
            else p.kind = p.numbers_max != 0 ? PreTok::kSplitNumbers : PreTok::kSplitGpt;
            self.pretoks.push_back(p);
          } else {
            fail("unsupported Split regex: " + rx->string());
          }
        } else if (t == "Digits") {
          PreTok p{};
          p.kind = PreTok::kDigits;
          if (!bool_field(n, "individual_digits", false))
            fail("Digits pre-tokenizer: only individual_digits: true is supported");
          self.pretoks.push_back(p);
        } else if (t == "ByteLevel") {
          PreTok p{};
          p.kind = PreTok::kByteLevel;
          p.add_prefix_space = bool_field(n, "add_prefix_space", true);
          p.use_regex = bool_field(n, "use_regex", true);
          if (p.use_regex) fail("ByteLevel pre-tokenizer with use_regex: true is not supported");
          self.pretoks.push_back(p);
        } else if (t == "Metaspace") {
          PreTok p{};
          p.kind = PreTok::kMetaspace;
          p.replacement = str_field(n, "replacement", "\xE2\x96\x81");
          p.prepend_scheme = str_field(n, "prepend_scheme", "always");
          p.split_on_replacement = bool_field(n, "split", true);
          if (p.split_on_replacement) fail("Metaspace pre-tokenizer with split: true is not supported");
          self.pretoks.push_back(p);
        } else {
          fail("pre-tokenizer " + t + " is not supported");
        }
      }
    };
    Walk::pre(*this, *pre);
  }
  // decoder
  const Value* dec = field(root, "decoder");
  if (dec && dec->type != Value::kNull) {
    struct Walk {
      static void dec(Tokenizer::Impl& self, const Value& n) {
        if (n.type != Value::kObject) return;
        const std::string t = str_field(n, "type");
        if (t == "Sequence") {
          const Value* ds = field(n, "decoders");
          if (ds && ds->type == Value::kArray)
            for (const Value& c : ds->arr) dec(self, c);
        } else if (t == "ByteLevel") {
          self.decoders.push_back({Decoder::kByteLevel, "", "", 0, 0});
        } else if (t == "ByteFallback") {
          self.decoders.push_back({Decoder::kByteFallback, "", "", 0, 0});
        } else if (t == "Fuse") {
          self.decoders.push_back({Decoder::kFuse, "", "", 0, 0});
        } else if (t == "Replace") {
          const Value* pat = field(n, "pattern");
          if (!pat || pat->type != Value::kObject) fail("decoder Replace: pattern missing");
          const Value* strp = field(*pat, "String");
          if (!strp) fail("decoder Replace: only a String pattern is supported");
          self.decoders.push_back({Decoder::kReplace, strp->string(), str_field(n, "content"), 0, 0});
        } else if (t == "Strip") {
          const Value* stv = field(n, "start");
          const Value* spv = field(n, "stop");
          self.decoders.push_back({Decoder::kStrip, "",
                                   str_field(n, "content"), stv ? int(stv->number()) : 0,
                                   spv ? int(spv->number()) : 0});
        } else if (t == "Metaspace") {
          Decoder d{Decoder::kMetaspace, "", str_field(n, "replacement", "\xE2\x96\x81"), 0, 0};
          self.decoders.push_back(d);
        } else {
          fail("decoder " + t + " is not supported");
        }
      }
    };
    Walk::dec(*this, *dec);
  }
}

void Tokenizer::Impl::rebuild_added_index() {
  added_by_first.clear();
  for (const Added& a : added)
    if (!a.content.empty()) added_by_first[static_cast<unsigned char>(a.content[0])].push_back(&a);
  for (auto& kv : added_by_first) {
    std::stable_sort(kv.second.begin(), kv.second.end(),
                     [](const Added* x, const Added* y) { return x->content.size() > y->content.size(); });
  }
}

void Tokenizer::Impl::merge_config_added(const Value& config) {
  const Value* dec = field(config, "added_tokens_decoder");
  if (!dec) return;
  std::vector<std::pair<int, const Value*>> entries;
  if (dec->type == Value::kObject) {
    for (const auto& kv : dec->obj) {
      char* end = nullptr;
      const long id = std::strtol(kv.first.c_str(), &end, 10);
      if (end == kv.first.c_str() || *end != '\0' || id < 0) continue;
      entries.emplace_back(int(id), &kv.second);
    }
  } else if (dec->type == Value::kArray) {
    for (size_t k = 0; k < dec->arr.size(); ++k) {
      const Value* idv = field(dec->arr[k], "id");
      const int id = idv && idv->type == Value::kNumber ? int(idv->number()) : int(k);
      entries.emplace_back(id, &dec->arr[k]);
    }
  } else {
    return;
  }
  std::stable_sort(entries.begin(), entries.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  bool changed = false;
  for (const auto& e : entries) {
    const Value& ev = *e.second;
    if (ev.type != Value::kObject) continue;
    const Value* cv = field(ev, "content");
    if (!cv || cv->type != Value::kString || cv->str.empty()) continue;
    const int id = e.first;
    bool exists = false;
    for (const Added& a : added)
      if (a.id == id || a.content == cv->str) {
        exists = true;
        break;
      }
    if (exists) continue;
    Added t;
    t.id = id;
    t.content = cv->str;
    t.special = bool_field(ev, "special", false);
    t.lstrip = bool_field(ev, "lstrip", false);
    t.rstrip = bool_field(ev, "rstrip", false);
    t.single_word = bool_field(ev, "single_word", false);
    added.push_back(std::move(t));
    changed = true;
  }
  if (!changed) return;
  int max_id = -1;
  for (const Added& a : added) max_id = std::max(max_id, a.id);
  if (int(id_to_token.size()) <= max_id) {
    id_to_token.resize(size_t(max_id + 1));
    is_special.resize(size_t(max_id + 1), 0);
  }
  for (const Added& a : added) {
    if (a.id < 0 || a.id > max_id) continue;
    id_to_token[size_t(a.id)] = a.content;
    is_special[size_t(a.id)] = a.special ? 1 : 0;
  }
  rebuild_added_index();
}

const Tokenizer::Impl::Added* Tokenizer::Impl::added_at(const std::string& text, size_t pos) const {
  const auto it = added_by_first.find(static_cast<unsigned char>(text[pos]));
  if (it == added_by_first.end()) return nullptr;
  for (const Added* a : it->second) {
    if (pos + a->content.size() > text.size()) continue;
    if (text.compare(pos, a->content.size(), a->content) != 0) continue;
    if (a->single_word) {
      bool ok = true;
      if (pos > 0) {  // previous codepoint: walk back over UTF-8 continuation bytes
        size_t p = pos - 1;
        while (p > 0 && (static_cast<unsigned char>(text[p]) & 0xC0) == 0x80) --p;
        size_t n = 0;
        const uint32_t cp = decode_one(text, p, &n);
        if (cls_letter(cp) || cls_number(cp)) ok = false;
      }
      const size_t end = pos + a->content.size();
      if (ok && end < text.size()) {
        size_t n = 0;
        const uint32_t cp = decode_one(text, end, &n);
        if (cls_letter(cp) || cls_number(cp)) ok = false;
      }
      if (!ok) continue;
    }
    return a;
  }
  return nullptr;
}

std::string Tokenizer::Impl::normalize(const std::string& s) const {
  std::string cur = s;
  for (const Norm& n : normalizers) {
    if (n.kind == Norm::kNfc) {
      cur = normalize_nfc(cur);
    } else if (n.kind == Norm::kReplace) {
      if (n.pattern.empty()) continue;
      std::string out;
      out.reserve(cur.size());
      size_t p = 0;
      for (;;) {
        const size_t k = cur.find(n.pattern, p);
        if (k == std::string::npos) {
          out.append(cur, p, std::string::npos);
          break;
        }
        out.append(cur, p, k - p);
        out += n.content;
        p = k + n.pattern.size();
      }
      cur.swap(out);
    }
  }
  return cur;
}

void Tokenizer::Impl::apply_pretok(const PreTok& p, const std::string& s, bool at_input_start,
                                   std::vector<std::string>& out) const {
  switch (p.kind) {
    case PreTok::kSplitGpt:
      split_gpt(s, p.split, out);
      break;
    case PreTok::kSplitNumbers:
      split_numbers(s, p.numbers_max, out);
      break;
    case PreTok::kSplitCjk:
      split_cjk(s, out);
      break;
    case PreTok::kSplitSpark:
      split_spark(s, out);
      break;
    case PreTok::kDigits:
      split_digits_individual(s, out);
      break;
    case PreTok::kByteLevel: {
      std::string t = s;
      if (p.add_prefix_space && (t.empty() || t[0] != ' ')) t.insert(t.begin(), ' ');
      const auto& fwd = byte_to_unicode();
      std::string mapped;
      mapped.reserve(t.size() * 3);
      for (const unsigned char b : t) append_utf8(mapped, fwd[size_t(b)]);
      out.push_back(std::move(mapped));
      break;
    }
    case PreTok::kMetaspace: {
      std::string t = s;
      // spaces -> replacement
      std::string r;
      r.reserve(t.size() + p.replacement.size());
      for (char c : t) {
        if (c == ' ') r += p.replacement;
        else r += c;
      }
      t.swap(r);
      if (p.prepend_scheme == "always" ||
          (p.prepend_scheme == "first" && at_input_start &&
           (t.size() < p.replacement.size() || t.compare(0, p.replacement.size(), p.replacement) != 0))) {
        t = p.replacement + t;
      }
      out.push_back(std::move(t));
      break;
    }
  }
}

std::vector<std::string> Tokenizer::Impl::pretokenize(const std::string& s, bool at_input_start) const {
  std::vector<std::string> pieces{s};
  for (const PreTok& p : pretoks) {
    std::vector<std::string> next;
    for (const std::string& piece : pieces) apply_pretok(p, piece, at_input_start, next);
    pieces.swap(next);
  }
  return pieces;
}

void Tokenizer::Impl::bpe_piece(const std::string& piece, std::vector<int>& out) const {
  if (piece.empty()) return;
  std::vector<int> ids;
  if (ignore_merges) {
    const auto it = vocab.find(piece);
    if (it != vocab.end()) {
      out.push_back(it->second);
      return;
    }
  }
  struct Sym {
    int id;
    std::string s;
  };
  std::vector<Sym> syms;
  for (size_t i = 0; i < piece.size();) {
    size_t n = 0;
    decode_one(piece, i, &n);
    std::string s = piece.substr(i, n);
    i += n;
    const auto it = vocab.find(s);
    syms.push_back({it == vocab.end() ? -1 : it->second, std::move(s)});
  }
  while (syms.size() >= 2) {
    int best_rank = INT_MAX, best_pos = -1, best_id = -1;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      if (syms[i].id < 0 || syms[i + 1].id < 0) continue;
      const uint64_t key = (uint64_t(uint32_t(syms[i].id)) << 32) | uint32_t(syms[i + 1].id);
      const auto it = merges.find(key);
      if (it == merges.end()) continue;
      if (it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_pos = int(i);
        best_id = it->second.id;
      }
    }
    if (best_pos < 0) break;
    Sym m{best_id, id_to_token[size_t(best_id)]};
    syms[size_t(best_pos)] = std::move(m);
    syms.erase(syms.begin() + best_pos + 1);
  }
  for (const Sym& sym : syms) {
    if (sym.id >= 0) {
      ids.push_back(sym.id);
    } else if (byte_fallback) {
      for (const unsigned char b : sym.s) {
        const int id = byte_token_id[size_t(b)];
        if (id >= 0) ids.push_back(id);
        else if (unk_id >= 0) ids.push_back(unk_id);
        else fail("no token for byte 0x" + std::to_string(int(b)));
      }
    } else if (unk_id >= 0) {
      ids.push_back(unk_id);
    } else {
      fail("no token for \"" + sym.s + "\" and no unk_token");
    }
  }
  if (fuse_unk && unk_id >= 0) {
    for (const int id : ids) {
      if (id == unk_id && !out.empty() && out.back() == unk_id) continue;
      out.push_back(id);
    }
  } else {
    out.insert(out.end(), ids.begin(), ids.end());
  }
}

void Tokenizer::Impl::process_segment(std::string seg, bool at_input_start, std::vector<int>& out) const {
  if (seg.empty()) return;
  seg = normalize(seg);
  const std::vector<std::string> pieces = pretokenize(seg, at_input_start);
  for (const std::string& piece : pieces) bpe_piece(piece, out);
}

std::vector<int> Tokenizer::Impl::encode(const std::string& text) const {
  std::vector<int> out;
  const size_t n = text.size();
  size_t seg_start = 0, pos = 0;
  while (pos < n) {
    const Added* a = added_at(text, pos);
    if (!a) {
      ++pos;
      continue;
    }
    std::string seg = text.substr(seg_start, pos - seg_start);
    if (a->lstrip) {
      while (!seg.empty() && cls_space(utf8_cps(seg).back())) {
        // trim one trailing whitespace codepoint
        size_t p = seg.size() - 1;
        while (p > 0 && (static_cast<unsigned char>(seg[p]) & 0xC0) == 0x80) --p;
        seg.erase(p);
      }
    }
    process_segment(seg, seg_start == 0, out);
    out.push_back(a->id);
    pos += a->content.size();
    if (a->rstrip) {
      while (pos < n) {
        size_t len = 0;
        const uint32_t cp = decode_one(text, pos, &len);
        if (!cls_space(cp)) break;
        pos += len;
      }
    }
    seg_start = pos;
  }
  if (seg_start < n) process_segment(text.substr(seg_start), seg_start == 0, out);
  return out;
}

std::string Tokenizer::Impl::decode_ids(const std::vector<int>& ids, bool skip_special) const {
  std::vector<std::string> tokens;
  tokens.reserve(ids.size());
  for (const int id : ids) {
    if (id < 0 || size_t(id) >= id_to_token.size()) continue;
    if (skip_special && is_special[size_t(id)]) continue;
    tokens.push_back(id_to_token[size_t(id)]);
  }
  return run_decoders(tokens);
}

std::string Tokenizer::Impl::run_decoders(const std::vector<std::string>& input) const {
  std::vector<std::string> toks = input;
  for (const Decoder& d : decoders) {
    switch (d.kind) {
      case Decoder::kByteLevel: {
        std::string bytes;
        for (const std::string& t : toks)
          for (const uint32_t cp : utf8_cps(t)) {
            const int b = unicode_to_byte(cp);
            if (b >= 0) bytes += char(b);
            else append_utf8(bytes, cp);
          }
        toks.assign(1, lossy_utf8(bytes));
        break;
      }
      case Decoder::kReplace: {
        if (d.pattern.empty()) break;
        for (std::string& t : toks) {
          std::string o;
          size_t p = 0;
          for (;;) {
            const size_t k = t.find(d.pattern, p);
            if (k == std::string::npos) { o.append(t, p, std::string::npos); break; }
            o.append(t, p, k - p);
            o += d.content;
            p = k + d.pattern.size();
          }
          t.swap(o);
        }
        break;
      }
      case Decoder::kByteFallback: {
        std::vector<std::string> out;
        std::string bytes;
        bool pending = false;
        auto is_byte_tok = [](const std::string& t, int* value) {
          if (t.size() != 6 || t[0] != '<' || t[1] != '0' || (t[2] != 'x' && t[2] != 'X') || t[5] != '>') return false;
          auto hv = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
          };
          const int hi = hv(t[3]), lo = hv(t[4]);
          if (hi < 0 || lo < 0) return false;
          *value = hi * 16 + lo;
          return true;
        };
        // Hugging Face's ByteFallback decoder: a run of byte tokens that is
        // valid UTF-8 decodes to that text; a run that is not becomes one
        // U+FFFD per byte.
        auto flush = [&]() {
          if (!pending) return;
          if (valid_utf8(bytes)) {
            out.push_back(bytes);
          } else {
            std::string rep;
            rep.reserve(bytes.size() * 3);
            for (size_t k = 0; k < bytes.size(); ++k) rep += "\xEF\xBF\xBD";
            out.push_back(std::move(rep));
          }
          bytes.clear();
          pending = false;
        };
        for (const std::string& t : toks) {
          int v = 0;
          if (is_byte_tok(t, &v)) {
            bytes += char(v);
            pending = true;
          } else {
            flush();
            out.push_back(t);
          }
        }
        flush();
        toks.swap(out);
        break;
      }
      case Decoder::kFuse: {
        std::string all;
        for (const std::string& t : toks) all += t;
        toks.assign(1, std::move(all));
        break;
      }
      case Decoder::kStrip: {
        for (std::string& t : toks) {
          if (d.content.empty()) continue;
          for (int i = 0; i < d.start; ++i) {
            if (t.size() >= d.content.size() && t.compare(0, d.content.size(), d.content) == 0)
              t.erase(0, d.content.size());
          }
          for (int i = 0; i < d.stop; ++i) {
            if (t.size() >= d.content.size() &&
                t.compare(t.size() - d.content.size(), d.content.size(), d.content) == 0)
              t.erase(t.size() - d.content.size());
          }
        }
        break;
      }
      case Decoder::kMetaspace: {
        for (std::string& t : toks) {
          std::string o;
          size_t p = 0;
          for (;;) {
            const size_t k = t.find(d.content, p);
            if (k == std::string::npos) { o.append(t, p, std::string::npos); break; }
            o.append(t, p, k - p);
            o += " ";
            p = k + d.content.size();
          }
          t.swap(o);
        }
        break;
      }
    }
  }
  std::string out;
  for (const std::string& t : toks) out += t;
  return out;
}

// ── public interface ───────────────────────────────────────────────────────────────────

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::load(const std::string& path) {
  auto impl = std::make_unique<Impl>();
  impl->path = path;
  const std::string text = read_file(path);
  const Value root = json::parse(text);
  impl->load_json(root);
  return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::load_model(const std::string& model_dir) {
  const std::string manifest_path = model_dir + "/model.json";
  const std::string text = read_file(manifest_path);
  const Value root = json::parse(text);
  const Value* tok = field(root, "tokenizer");
  if (!tok || tok->type != Value::kObject) fail(manifest_path + ": tokenizer block missing");
  const std::string file = str_field(*tok, "file", "tokenizer.json");
  Tokenizer t = load(model_dir + "/" + file);
  const std::string cfg_path = model_dir + "/tokenizer_config.json";
  std::ifstream f(cfg_path);
  if (f) {
    const std::string ctext((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!ctext.empty()) t.p_->merge_config_added(json::parse(ctext));
  }
  return t;
}

std::vector<int> Tokenizer::encode(const std::string& text) const { return p_->encode(text); }
std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
  return p_->decode_ids(ids, skip_special_tokens);
}
int Tokenizer::size() const { return int(p_->id_to_token.size()); }
int Tokenizer::token_to_id(const std::string& token) const { return p_->any_token_id(token); }
std::string Tokenizer::id_to_token(int id) const {
  if (id < 0 || size_t(id) >= p_->id_to_token.size()) return "";
  return p_->id_to_token[size_t(id)];
}

}  // namespace rcdl::llm
