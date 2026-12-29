// SPDX-License-Identifier: Apache-2.0
//
// A safetensors file mapped read-only: the language model's weights, read in
// place (the NPU packs its linear layers from it at load; the embedding table
// is looked up in it a row per token).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rcdl::llm {

struct Tensor {
  std::string name, dtype;  // "F16", "BF16", "F32", "I8"
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  template <class T>
  const T* as() const {
    return reinterpret_cast<const T*>(data);
  }
};

class WeightFile {
 public:
  explicit WeightFile(const std::string& path);
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  /// The tensor `name`; throws when it is missing or its dtype / shape differ
  /// from the ones given (an empty shape is not checked).
  const Tensor& get(const std::string& name, const char* dtype, const std::vector<int64_t>& shape = {}) const;
  bool has(const std::string& name) const;
  size_t size() const { return size_; }

 private:
  std::string path_;
  void* map_ = nullptr;
  size_t size_ = 0;
  std::vector<Tensor> tensors_;
};

}  // namespace rcdl::llm
