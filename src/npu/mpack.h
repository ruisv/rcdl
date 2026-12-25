// SPDX-License-Identifier: Apache-2.0
//
// Reader for the .rnpu container (scripts/rnpu/mpack.py): "RNPU", a u32
// version, then one tagged little-endian value tree.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/core/status.h"

namespace rcdl::npu::mpack {

struct Value {
  enum Kind : uint8_t { kNil = 0, kInt = 1, kFloat = 2, kStr = 3, kBytes = 4, kList = 5, kMap = 6 } kind = kNil;
  int64_t i = 0;
  double f = 0;
  std::string s;             // kStr; kBytes: the bytes (a short value)
  // kBytes of Parser::kInPlace bytes or more: where they are in the file's
  // bytes, which the tree does not own (Model maps the file while it loads).
  const char* at = nullptr;
  size_t at_n = 0;
  std::vector<Value> list;   // kList
  std::map<std::string, Value> map;

  struct Span {
    const char* data;
    size_t size;
  };

  [[noreturn]] static void fail(const std::string& m) { throw Error(-1, "RCDL npu model: " + m); }

  bool has(const std::string& k) const { return kind == kMap && map.count(k) != 0; }
  const Value& operator[](const std::string& k) const {
    if (kind != kMap) fail("expected a map looking up '" + k + "'");
    auto it = map.find(k);
    if (it == map.end()) fail("missing field '" + k + "'");
    return it->second;
  }
  const Value& operator[](size_t k) const {
    if (kind != kList || k >= list.size()) fail("list index out of range");
    return list[k];
  }
  size_t size() const { return kind == kList ? list.size() : kind == kMap ? map.size() : 0; }
  int64_t asInt() const {
    if (kind == kInt) return i;
    if (kind == kFloat && f > -9.2e18 && f < 9.2e18) return int64_t(f);
    fail("expected an integer");
  }
  double asFloat() const {
    if (kind == kFloat) return f;
    if (kind == kInt) return double(i);
    fail("expected a number");
  }
  /// A string, or a short bytes value (a large one: bytes()).
  const std::string& asStr() const {
    if (kind != kStr && kind != kBytes) fail("expected a string");
    if (at) fail("expected a string, not a large blob");
    return s;
  }
  /// A bytes (or string) value's bytes, wherever they are.
  Span bytes() const {
    if (kind != kStr && kind != kBytes) fail("expected bytes");
    return at ? Span{at, at_n} : Span{s.data(), s.size()};
  }
  bool inFile() const { return at != nullptr; }
  std::vector<int64_t> ints() const {
    if (kind != kList) fail("expected a list");
    std::vector<int64_t> v;
    for (const Value& x : list) v.push_back(x.asInt());
    return v;
  }
  std::vector<float> floats() const {
    if (kind != kList) fail("expected a list");
    std::vector<float> v;
    for (const Value& x : list) v.push_back(float(x.asFloat()));
    return v;
  }
  // Field with a default.
  int64_t getInt(const std::string& k, int64_t d) const { return has(k) ? (*this)[k].asInt() : d; }
  double getFloat(const std::string& k, double d) const { return has(k) ? (*this)[k].asFloat() : d; }
  std::string getStr(const std::string& k, const std::string& d) const { return has(k) ? (*this)[k].asStr() : d; }
};

class Parser {
 public:
  /// The tree of [p, p + n). Bytes values of kInPlace bytes or more stay
  /// where they are (Value::at): the bytes must outlive every read of them.
  /// `refs`: the file is format 4 (a large blob may be named again by reference).
  Parser(const char* p, size_t n, bool refs = false) : refs_(refs), p_(p), n_(n) {}
  Value parse() {
    // (a file's tree is 5 deep: what goes on and on would end the stack)
    if (depth_ >= kDepth) Value::fail("corrupt model file (nested too deeply)");
    ++depth_;
    Value v = one();
    --depth_;
    return v;
  }

  static constexpr int kDepth = 64;
  static constexpr size_t kShared = size_t(1) << 16;  // (mpack.py's SHARED)
  static constexpr size_t kInPlace = kShared;          // (every blob a reference may name is in place)
  static constexpr uint8_t kRef = 7;

 private:
  int depth_ = 0;
  Value one() {
    Value v;
    const uint8_t tag = get<uint8_t>();
    v.kind = Value::Kind(tag);
    switch (tag) {
      case Value::kNil: break;
      case Value::kInt: v.i = get<int64_t>(); break;
      case Value::kFloat: v.f = get<double>(); break;
      case Value::kStr: v.s = bytes(get<uint32_t>()); break;
      case Value::kBytes: {
        const size_t n = size_t(get<uint64_t>());
        if (n < kInPlace) {
          v.s = bytes(n);
          break;
        }
        v.at = take(n);
        v.at_n = n;
        if (refs_ && n >= kShared) shared_.push_back({v.at, n});
        break;
      }
      case kRef: {  // (format 4: the same bytes as an earlier large blob)
        const uint32_t k = get<uint32_t>();
        if (!refs_ || k >= shared_.size()) Value::fail("corrupt model file (bad reference)");
        v.kind = Value::kBytes;
        v.at = shared_[k].data;
        v.at_n = shared_[k].size;
        break;
      }
      case Value::kList: {
        const uint32_t n = get<uint32_t>();
        if (n > n_ - pos_) Value::fail("truncated model file");  // (a value is a byte at least)
        v.list.reserve(n);
        for (uint32_t k = 0; k < n; ++k) v.list.push_back(parse());
        break;
      }
      case Value::kMap: {
        const uint32_t n = get<uint32_t>();
        for (uint32_t k = 0; k < n; ++k) {
          std::string key = bytes(get<uint32_t>());
          v.map.emplace(std::move(key), parse());
        }
        break;
      }
      default: Value::fail("corrupt model file (bad tag)");
    }
    return v;
  }

  // Format 4 (refs): the blobs a reference may name, in file order.
  bool refs_ = false;
  std::vector<Value::Span> shared_;
  template <typename T>
  T get() {
    if (pos_ + sizeof(T) > n_) Value::fail("truncated model file");
    T v;
    std::memcpy(&v, p_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }
  const char* take(size_t n) {
    if (n > n_ - pos_) Value::fail("truncated model file");
    const char* at = p_ + pos_;
    pos_ += n;
    return at;
  }
  std::string bytes(size_t n) {
    const char* at = take(n);
    return std::string(at, n);
  }
  const char* p_;
  size_t n_;
  size_t pos_ = 0;
};

}  // namespace rcdl::npu::mpack
