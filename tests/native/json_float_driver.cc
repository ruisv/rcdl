// Test driver for rcdl::llm::json_text::pyFloat(), including the gcc10 fallback.
// Header-only: no library is linked.
//
//   c++ -std=c++17 -O2 -I include -I src/llm tests/native/json_float_driver.cc -o json_float_driver
//
// stdin: one "<normal|fallback> <number>" per line. stdout: the formatted number.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "json_text.h"

int main() {
  std::string mode, text;
  while (std::cin >> mode >> text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') {
      std::printf("BAD_INPUT\n");
      continue;
    }
    const std::string out = mode == "fallback" ? rcdl::llm::json_text::pyFloatFallback(value)
                                               : rcdl::llm::json_text::pyFloat(value);
    std::printf("%s\n", out.c_str());
  }
  return 0;
}
