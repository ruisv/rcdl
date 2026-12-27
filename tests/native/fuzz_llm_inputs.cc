// The readers of files and requests from outside, fed with damaged ones. Build with the sanitizers:
//
//   g++ -std=gnu++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -DRCDL_HAVE_ZLIB=1
//       -Iinclude -Isrc/llm tests/native/fuzz_llm_inputs.cc src/llm/{tokenizer,chat_format,image}.cc
//       src/core/status.cc -lz -o fuzz
//   ./fuzz json|tokenizer|image|base64|text SEED_FILE... -- RUNS RANDOM_SEED
//
// Each run takes a seed file, damages it and reads it: an rcdl::Error is right, anything else is not.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "json.h"
#include "json_text.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/tokenizer.h"

using namespace rcdl::llm;

int main(int argc, char** argv) {
  std::vector<std::string> seeds;
  int a = 2;
  for (; a < argc && std::string(argv[a]) != "--"; ++a) {
    std::ifstream f(argv[a], std::ios::binary);
    seeds.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  if (seeds.empty() || a + 2 >= argc) return 2;
  const std::string what = argv[1];
  const long runs = std::atol(argv[a + 1]);
  const std::string tmp = "fuzz." + what + "." + argv[a + 2];
  std::mt19937 rng(unsigned(std::atol(argv[a + 2])));
  auto pick = [&](size_t n) { return size_t(rng() % (n ? n : 1)); };
  static const char* const kTokens[] = {"-1", "4294967296", "1e999", "-0", "1e-400", "2147483648", "\\ud800", "\"", "{", "}",
                                        "[", "]", "null", "\xF0\x9F", "\xED\xA0\x80", "\\u0000", "\xFF\xFF\xFF\xFF",
                                        "\x7F\xFF\xFF\xFF", ",", ":", "0.5", "true", "<0x41>", "\xE2\x96\x81"};
  const Tokenizer* tok = nullptr;
  Tokenizer* held = nullptr;
  if (what == "text") tok = held = new Tokenizer(Tokenizer::load(argv[2]));
  long taken = 0, refused = 0;
  double slowest = 0;
  for (long r = 0; r < runs; ++r) {
    std::string s = seeds[pick(seeds.size())];
    if (what == "text" && s.size() > 400) s = s.substr(pick(s.size() - 400), 400);
    for (size_t k = 1 + pick(6); k > 0; --k) {
      const size_t at = pick(s.size() + 1);
      switch (pick(7)) {
        case 0: if (at < s.size()) s[at] = char(rng()); break;
        case 1: if (at < s.size()) s[at] = char(s[at] ^ (1 << pick(8))); break;
        case 2: s.insert(at, kTokens[pick(sizeof kTokens / sizeof *kTokens)]); break;
        case 3: s.erase(at, pick(16)); break;
        case 4: s.insert(at, s.substr(pick(s.size() + 1), pick(64))); break;
        case 5: if (pick(8) == 0) s.resize(at); break;
        default: {
          const std::string t = kTokens[pick(sizeof kTokens / sizeof *kTokens)];
          if (at + t.size() <= s.size()) s.replace(at, t.size(), t);
        }
      }
    }
    {  // the input of a run that crashes stays behind
      std::ofstream f(tmp, std::ios::binary);
      f.write(s.data(), std::streamsize(s.size()));
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      if (what == "json") {
        const std::string out = json_text::dumpJson(json::parse(s));
        if (json_text::dumpJson(json::parse(out)) != out) {
          std::fprintf(stderr, "json: what is written is not read the same (%s)\n", tmp.c_str());
          return 1;
        }
      } else if (what == "tokenizer") {
        const Tokenizer t = Tokenizer::load(tmp);
        t.decode(t.encode("Hello  world 123\n<think>\xE4\xBD\xA0 e\xCC\x81"));
      } else if (what == "image") {
        RgbImage img = decodeImage(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
        if (img.rgb.size() != size_t(img.width) * size_t(img.height) * 3) return 1;
        if (img.rgb.size() < 3000000) resizeBicubic(img, 1 + int(pick(80)), 1 + int(pick(80)));
      } else if (what == "base64") {
        decodeBase64(s);
      } else if (what == "text") {
        tok->decode(tok->encode(s));
      } else {
        return 2;
      }
      ++taken;
    } catch (const rcdl::Error&) {
      ++refused;
    }
    slowest = std::max(slowest, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::remove(tmp.c_str());
  delete held;
  std::printf("%s: %ld runs, %ld read, %ld refused, the slowest %.3f s\n", what.c_str(), runs, taken, refused, slowest);
}
