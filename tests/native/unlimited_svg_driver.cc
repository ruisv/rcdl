// SPDX-License-Identifier: Apache-2.0
// Exercise CPU helpers with tiny tensors, no checkpoint or device.
#include <iostream>
#include "../../src/llm/unlimited_svg.cc"

using namespace rcdl::llm;
using Svg = UnlimitedSvgGenerator::Impl;

static void require(bool test) {
  if (!test) throw std::runtime_error("incorrect result");
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) return 2;
    const std::string cmd = argv[1];
    if (cmd == "config") {
      const Value model = json::parse(readFile(std::string(argv[2]) + "/model.json"));
      require(isUnlimitedSvgModel(argv[2]));
      checkConfig(model, model.at("unlimited_svg"));
    } else if (cmd == "limit") {
      std::printf("%d\n", generationLimit(std::stoull(argv[2]), std::stoi(argv[3]), std::stoi(argv[4])));
    } else if (cmd == "weights") {
      WeightFile file(argv[2]);
      const QMat m = qmat(file, "q", 3, 4, std::stoi(argv[3]));
      require(m.out == 3 * std::stoi(argv[3]) && m.in == 4);
      for (int r = 0; r < m.out; ++r)
        require(m.scale[r] == r + 1 && m.w[4 * r] == 4 * r);
    } else if (cmd == "prompt") {
      auto tok = Tokenizer::load(argv[2]);
      int first = -1;
      auto ids = Svg::tokenizePrompt(tok, argv[3], 0, 128815, &first);
      std::printf("%d", first);
      for (int id : ids) std::printf(" %d", id);
      std::puts("");
    } else if (cmd == "stream") {
      auto tok = Tokenizer::load(argv[2]);
      std::vector<int> ids;
      size_t count = 0;
      std::string seen;
      auto emit = [&](const std::string& piece) { seen += piece; };
      for (int i = 3; i < argc; ++i) {
        ids.push_back(std::stoi(argv[i]));
        emitAvailable(tok.decode(ids), count, false, emit);
      }
      const std::string final = tok.decode(ids);
      emitAvailable(final, count, true, emit);
      require(seen == final);
      std::cout << seen;
    } else if (cmd == "patches") {
      const auto prep = prepareImage(argv[2], 1024);
      const auto rows = buildPatchRows(prep);
      std::fwrite(rows.data(), sizeof(float), rows.size(), stdout);
    } else if (cmd == "rows") {
      std::vector<float> proj(256 * 1280);
      std::iota(proj.begin(), proj.end(), 0.0f);
      std::vector<float> newline(1280, -1), sep(1280, -2);
      const auto rows = assembleImageRows(proj, newline, sep);
      require(rows.size() == 273 * 1280);
      for (int i = 0; i < 273; ++i)
        for (int j = 0; j < 1280; ++j) {
          const float value = i == 272 ? -2 : i % 17 == 16 ? -1 : (i - i / 17) * 1280 + j;
          require(rows[i * 1280 + j] == value);
        }
      if (argc > 2) assembleImageRows(proj, {}, sep);
    } else if (cmd == "towers") {
      rcdl::npu::cpu::setThreads(1);
      // Equal scores give the mean of all 14x14 V vectors, including
      // projected padding. Change the V of each window to check ordering.
      SamBlock block;
      block.relH.resize(27 * 64);
      block.relW.resize(27 * 64);
      std::vector<float> sam(4096 * 2304), bias(2304);
      std::fill_n(bias.data() + 1536, 768, -1.0f);
      for (int t = 0; t < 4096; ++t)
        std::fill_n(&sam[t * 2304 + 1536], 768, float(t / 64 / 14 * 5 + t % 64 / 14) / 32);
      auto mix = samWindowAttention(sam, bias, block);
      for (int t = 0; t < 4096; ++t) {
        const int valid = (t / 64 >= 56 ? 8 : 14) * (t % 64 >= 56 ? 8 : 14);
        const float mean = (valid * sam[t * 2304 + 1536] - (196 - valid)) / 196;
        for (int c = 0; c < 768; ++c)
          require(std::abs(mix[t * 768 + c] - mean) < 5e-6f);
      }
      // CLIP includes the leading class token in its 257-key attention.
      std::vector<float> clip(257 * 3072);
      for (int c = 0; c < 1024; ++c) clip[2048 + c] = float(c);
      auto out = clipAttention(clip);
      for (int i = 0; i < 257 * 1024; ++i)
        require(std::abs(out[i] - float(i % 1024) / 257) < 1e-6f);
    } else if (cmd == "attention") {
      constexpr int n = 515, d = 8;
      std::vector<float> q(n*d), kt(n*d), v(n*d), out(n*d), work;
      for (int i = 0; i < n*d; ++i) {
        q[i] = float(i % 7 - 3) / 4;
        kt[i] = float(i % 13 - 6) / 8;
        v[i] = float(i % 17 - 8) / 4;
      }
      rcdl::npu::cpu::setThreads(1);
      Svg::causalHead(q.data(), kt.data(), v.data(), n, d, out.data(), work);
      require(work.size() < n*n);
      std::fwrite(out.data(), sizeof(float), out.size(), stdout);
    } else if (cmd == "quant") {
      float x[] = {0, 1.5f, -1.5f, 3.0f, -3.0f};
      int8_t q[5];
      if (argc > 2) x[2] = std::numeric_limits<float>::quiet_NaN();
      const float scale = Svg::quantize(x, 5, q);
      require(scale == 3.0f / 127.0f && q[0] == 0 && q[3] == 127 && q[4] == -127);
      require(dotI8Scalar(q,q,5) == float(2 * 127 * 127 + 2 * q[1] * q[1]));
    } else return 2;
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
