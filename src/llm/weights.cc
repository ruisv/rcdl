// SPDX-License-Identifier: Apache-2.0
#include "weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

#include "json.h"
#include "rcdl/core/status.h"

namespace rcdl::llm {

WeightFile::WeightFile(const std::string& path) : path_(path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw Error(-1, "RCDL llm: cannot open " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    throw Error(-1, "RCDL llm: " + path + " is not a safetensors file");
  }
  size_ = size_t(st.st_size);
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    throw Error(-1, "RCDL llm: cannot map " + path);
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  uint64_t n = 0;
  std::memcpy(&n, base, 8);
  if (n == 0 || 8 + n > size_) throw Error(-1, "RCDL llm: " + path + ": bad safetensors header");
  const json::Value head = json::parse(std::string(reinterpret_cast<const char*>(base + 8), size_t(n)));
  const uint8_t* data = base + 8 + n;
  const size_t data_size = size_ - 8 - size_t(n);
  for (const auto& kv : head.obj) {
    if (kv.first == "__metadata__") continue;
    Tensor t;
    t.name = kv.first;
    t.dtype = kv.second.at("dtype").string();
    for (const json::Value& d : kv.second.at("shape").arr) t.shape.push_back(int64_t(d.number()));
    const json::Value& off = kv.second.at("data_offsets");
    const size_t a = size_t(off[0].number()), b = size_t(off[1].number());
    if (b < a || b > data_size) throw Error(-1, "RCDL llm: " + t.name + ": data past the end of " + path);
    t.data = data + a;
    t.bytes = b - a;
    tensors_.push_back(std::move(t));
  }
}

WeightFile::~WeightFile() {
  if (map_) ::munmap(map_, size_);
}

bool WeightFile::has(const std::string& name) const {
  for (const Tensor& t : tensors_)
    if (t.name == name) return true;
  return false;
}

const Tensor& WeightFile::get(const std::string& name, const char* dtype, const std::vector<int64_t>& shape) const {
  for (const Tensor& t : tensors_) {
    if (t.name != name) continue;
    if (t.dtype != dtype) throw Error(-1, "RCDL llm: " + name + " is " + t.dtype + ", " + dtype + " expected");
    if (!shape.empty() && t.shape != shape) throw Error(-1, "RCDL llm: " + name + " has an unexpected shape");
    const size_t el = t.dtype == "F32" ? 4 : (t.dtype == "F16" || t.dtype == "BF16") ? 2 : 1;
    if (size_t(t.numel()) * el != t.bytes) throw Error(-1, "RCDL llm: " + name + ": size and shape disagree");
    return t;
  }
  throw Error(-1, "RCDL llm: tensor " + name + " missing in " + path_);
}

}  // namespace rcdl::llm
