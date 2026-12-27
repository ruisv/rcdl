// Test driver for rcdl::llm::Tokenizer, used by tests/test_llm_tokenizer_cpp.py.
// Pure logic (no NPU): builds anywhere with a C++17 compiler:
//
//   c++ -std=c++17 -O2 -I include -I src/llm src/llm/tokenizer.cc src/core/status.cc \
//       tests/native/tokenizer_driver.cc -o tokenizer_driver
//
// stdin: one command per line
//   E <hex UTF-8>     -> encoded ids, comma separated ("-" is the empty string)
//   D <ids>           -> decode(ids, skip_special_tokens=false), lowercase hex UTF-8
//   S                 -> the tokenizer's size (ids 0..size-1)
//   --model DIR       -> load a model directory (Tokenizer::loadModel: tokenizer.json
//                        plus tokenizer_config.json's added_tokens_decoder) instead of a file
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#include "rcdl/llm/tokenizer.h"

static std::string unhex(const std::string& h) {
  std::string o;
  for (size_t i = 0; i + 1 < h.size(); i += 2) o += char(std::strtol(h.substr(i, 2).c_str(), nullptr, 16));
  return o;
}

static std::string tohex(const std::string& s) {
  static const char* d = "0123456789abcdef";
  std::string o;
  for (const unsigned char c : s) {
    o += d[c >> 4];
    o += d[c & 15];
  }
  return o;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s TOKENIZER.json | --model DIR < commands\n", argv[0]);
    return 2;
  }
  try {
    const bool model = std::string(argv[1]) == "--model";
    if (model && argc < 3) return 2;
    const rcdl::llm::Tokenizer tok =
        model ? rcdl::llm::Tokenizer::loadModel(argv[2]) : rcdl::llm::Tokenizer::load(argv[1]);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.size() < 1) continue;
      if (line[0] == 'S') {
        std::printf("%d\n", tok.size());
        continue;
      }
      const std::string body = line.size() > 2 ? line.substr(2) : "";
      if (line[0] == 'E') {
        const std::vector<int> ids = tok.encode(body == "-" ? "" : unhex(body));
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
      } else if (line[0] == 'D') {
        std::vector<int> ids;
        std::istringstream is(body);
        std::string part;
        while (std::getline(is, part, ','))
          if (!part.empty()) ids.push_back(std::atoi(part.c_str()));
        std::printf("%s\n", tohex(tok.decode(ids, false)).c_str());
      }
      std::fflush(stdout);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
  return 0;
}
