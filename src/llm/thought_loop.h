// SPDX-License-Identifier: Apache-2.0
//
// Does a thought end in a loop? A model that has its answer sometimes does not close the thought and
// writes the same letter, value, sentence or paragraph until its budget is gone. The rules and their
// numbers are those of StartLux-Decision's reference package (loops.py, "version 3"; see NOTICE), so
// that a thought is cut where it cuts it. Everything counts characters (code points). A text ends in
// a loop when one of these holds for its end:
//
//   short   a unit of up to 80 characters, 4 times or more and over at least 60 characters
//           (last 400 characters; a run of digits counts as one "#"; white space as it is, or as " ")
//   digits  of the last 150 characters, 135 are digits
//   long    a unit of 81 to 400 characters, 3 times (last 1,600 characters; digits "#", white space " ")
//   lines   the last 20 lines that are not empty are at most 8 different ones (last 1,600 characters)
//   words   the last 60 words are at most 6 different ones (last 720 characters; digits "#")
//
// Internal.
#pragma once

#include <algorithm>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

#include "json_text.h"
#include "unicode_tables.h"

namespace rcdl::llm::thought_loop {

using Text = std::u32string;

inline Text toText(const std::string& utf8) {
  Text t;
  for (size_t i = 0, n = 0; i < utf8.size(); i += n) t += char32_t(json_text::codePointAt(utf8, i, &n));
  return t;
}

/// The bytes of the first `count` characters of utf8.
inline size_t bytesOf(const std::string& utf8, size_t count) {
  size_t i = 0;
  for (size_t n = 0; count > 0 && i < utf8.size(); --count, i += n) json_text::codePointAt(utf8, i, &n);
  return i;
}

inline Text tail(const Text& t, size_t n) { return t.size() > n ? t.substr(t.size() - n) : t; }

/// Every run of characters `is` accepts becomes the one character `by`.
template <class Is>
Text squeeze(const Text& t, Is is, char32_t by) {
  Text out;
  bool in = false;
  for (const char32_t c : t) {
    const bool now = is(uint32_t(c));
    if (!now) out += c;
    else if (!in) out += by;
    in = now;
  }
  return out;
}
inline Text plainDigits(const Text& t) { return squeeze(t, unicode::is_decimal, U'#'); }
inline Text plainSpaces(const Text& t) { return squeeze(t, json_text::pySpace, U' '); }

/// t ends in a unit of lo..hi characters, `times` times or more and over at least `span` characters.
inline bool repeats(const Text& t, size_t lo, size_t hi, size_t times, size_t span) {
  for (size_t unit = lo; unit <= hi; ++unit) {
    const size_t len = std::max(times, (span + unit - 1) / unit) * unit;
    if (len > t.size()) continue;
    // (a text of period `unit` is the same as itself moved by `unit`)
    if (std::equal(t.end() - std::ptrdiff_t(len - unit), t.end(), t.end() - std::ptrdiff_t(len))) return true;
  }
  return false;
}

/// The last `count` of more than `count` pieces are at most `kinds` different ones.
inline bool fewKinds(const std::vector<Text>& pieces, size_t count, size_t kinds) {
  if (pieces.size() <= count) return false;  // (the first piece may be cut, so one more is asked for)
  return std::set<Text>(pieces.end() - std::ptrdiff_t(count), pieces.end()).size() <= kinds;
}

inline std::vector<Text> split(const Text& t, bool (*at)(uint32_t)) {
  std::vector<Text> out(1);
  for (const char32_t c : t) {
    if (at(uint32_t(c))) out.emplace_back();
    else out.back() += c;
  }
  return out;
}
inline void dropEmpty(std::vector<Text>* v) {
  v->erase(std::remove_if(v->begin(), v->end(), [](const Text& x) { return x.empty(); }), v->end());
}

inline bool looping(const Text& t) {
  const Text near = plainDigits(tail(t, 400));
  if (repeats(near, 1, 80, 4, 60) || repeats(plainSpaces(near), 1, 80, 4, 60)) return true;

  const Text last = tail(t, 150);
  if (last.size() == 150 &&
      std::count_if(last.begin(), last.end(), [](char32_t c) { return unicode::is_digit(uint32_t(c)); }) >= 135)
    return true;

  if (repeats(plainSpaces(plainDigits(tail(t, 1600))), 81, 400, 3, 0)) return true;

  std::vector<Text> lines = split(tail(t, 1600), [](uint32_t c) { return c == '\n'; });
  for (Text& l : lines) {
    l = plainSpaces(l);
    if (!l.empty() && l.front() == U' ') l.erase(0, 1);
    if (!l.empty() && l.back() == U' ') l.pop_back();
  }
  dropEmpty(&lines);
  if (fewKinds(lines, 20, 8)) return true;

  std::vector<Text> words = split(plainDigits(tail(t, 720)), json_text::pySpace);
  dropEmpty(&words);
  return fewKinds(words, 60, 6);
}

/// Cuts a thought that ends in a loop to where the loop can first be told, to within 8 characters: the
/// reasoning and the first repeats stay. False, and nothing changed, for a thought without one.
inline bool cutLoop(std::string* thought) {
  const Text t = toText(*thought);
  if (!looping(t)) return false;
  size_t without = 0, with = t.size();
  while (with - without > 8) {
    const size_t mid = (without + with) / 2;
    (looping(t.substr(0, mid)) ? with : without) = mid;
  }
  thought->resize(bytesOf(*thought, with));
  return true;
}

}  // namespace rcdl::llm::thought_loop
