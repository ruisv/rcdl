// Runs a converted model through every way the engine computes (npu_on_cpu.cc in place of the NPU)
// and writes each result's bytes to a file: "name count" lines, then the floats. Two builds of the
// engine, or two settings of one, compare by their files (tests/test_llm_engine_host.py).
//   llm_engine_dump MODEL_DIR OUT THREADS OVERLAP(0|1) CHUNK [checks|window]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"

using rcdl::llm::Model;
void npuOnCpuRows(long* rows, long* runs);  // npu_on_cpu.cc

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) return 2;
  std::FILE* f = std::fopen(argv[2], "wb");
  if (!f) return 2;
  auto put = [&](const std::string& name, const float* x, size_t n) {
    std::fprintf(f, "%s %zu\n", name.c_str(), n);
    std::fwrite(x, sizeof(float), n, f);
  };
  rcdl::llm::LoadOptions o;
  const bool window = argc == 7 && !std::strcmp(argv[6], "window");
  o.max_context = window ? 1280 : 512;
  o.threads = std::atoi(argv[3]);
  o.overlap = std::atoi(argv[4]) != 0;
  o.prefill_chunk = std::atoi(argv[5]);
  o.pin_threads = false;
  o.all_logits = true;
  Model m = Model::load(argv[1], o);
  const int V = m.info().vocab, H = m.info().hidden;
  std::mt19937 rng(5);
  auto pick = [&](int lo, int hi) { return lo + int(rng() % unsigned(hi - lo + 1)); };
  auto tokens = [&](int n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t& x : t) x = pick(0, V - 1);
    return t;
  };

  if (window) {
    // Two ordinary prompts differ only in their first token. In a single
    // sliding layer the first token must have no effect after eviction.
    auto t = tokens(o.max_context);
    std::vector<float> logits(t.size() * size_t(V));
    for (int i = 0; i < 2; ++i) {
      m.reset();
      m.feedAll(t.data(), int(t.size()), logits.data());
      if (std::fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) return 1;
      t[0] = (t[0] + 1) % V;
    }
    return std::fclose(f) != 0;
  }

  for (int n : {1, 2, 3, 5, 16, 17, 64, 65, 200}) {  // prompts, then decoding after them
    m.reset();
    const auto t = tokens(n);
    put("feed" + std::to_string(n), m.feed(t.data(), n), size_t(V));
    put("hidden" + std::to_string(n), m.lastHidden().data(), m.lastHidden().size());
    const auto s = m.save();
    for (int i = 0; i < 4; ++i) {
      const int32_t id = pick(0, V - 1);
      put("decode", m.feed(&id, 1), size_t(V));
    }
    m.restore(*s);
    const int32_t id = 3;
    put("restored", m.feed(&id, 1), size_t(V));
  }
  {
    m.reset();
    const auto t = tokens(150);
    std::vector<float> all(150 * size_t(V));
    m.feedAll(t.data(), 150, all.data());
    put("feedAll", all.data(), all.size());
  }
  if (m.info().speculative) {
    m.reset();
    const auto t = tokens(40);
    m.feed(t.data(), 40);
    rcdl::llm::Sampler greedy{rcdl::llm::SamplingParams{}};
    int32_t cur = 1, out[2];
    std::vector<float> got;
    for (int i = 0; i < 12; ++i) {
      const int k = m.speculativeStep(cur, greedy, out);
      for (int j = 0; j < k; ++j) got.push_back(float(out[j]));
      cur = out[k - 1];
    }
    put("speculative", got.data(), got.size());
  }

  std::vector<float> rows(64 * size_t(H));
  std::normal_distribution<float> nd(0.f, 1.f);
  for (float& x : rows) x = nd(rng);
  for (int c = 0; c < 60; ++c) {  // whole sequences, causal and under the set mask
    const int n = c < 6 ? c + 1 : pick(2, 330);
    auto ids = tokens(n);
    for (int e = 0, i = 0; i < n && e < 64; ++i)
      if (rng() % 7 == 0) ids[size_t(i)] = -1, ++e;
    const int state = c % 4 == 0 ? -1 : c % 9 == 1 ? 0 : c % 9 == 2 ? n : pick(0, n);
    std::vector<int32_t> group(size_t(n), -1);
    if (state >= 0)
      for (int p = state, g = 0; p < n; ++g)
        for (int e = std::min(n, p + pick(1, 40)); p < e; ++p) group[size_t(p)] = g;
    std::vector<int32_t> want;
    if (c % 5 == 0)
      for (int i = 0; i < n; ++i) want.push_back(i);  // every position: nothing to leave out
    else if (c % 5 == 1)
      want = {n - 1, 0, n - 1};  // unsorted, twice, both edges
    else
      for (int i = pick(1, 12); i > 0; --i) want.push_back(pick(0, n - 1));
    std::vector<float> out(want.size() * size_t(H));
    m.encode(ids.data(), n, rows.data(), state, group.data(), want.data(), int(want.size()), out.data());
    put("encode" + std::to_string(c), out.data(), out.size());
    // the wanted rows are the ones a run that leaves nothing out gives
    std::vector<int32_t> every(static_cast<size_t>(n));
    std::iota(every.begin(), every.end(), 0);
    std::vector<float> all(size_t(n) * size_t(H));
    m.encode(ids.data(), n, rows.data(), state, group.data(), every.data(), n, all.data());
    for (size_t i = 0; i < want.size(); ++i)
      if (std::memcmp(&out[i * size_t(H)], &all[size_t(want[i]) * size_t(H)], size_t(H) * sizeof(float))) {
        std::fprintf(stderr, "encode %d: row %d of %d differs when only %zu are wanted\n", c, want[i], n, want.size());
        return 1;
      }
  }
  if (argc == 7) {
    // state -2: every position sees the whole sequence (its blocks, its pruning)
    for (const int n : {1, 15, 16, 17, 150}) {
      const auto ids = tokens(n);
      std::vector<int32_t> every(static_cast<size_t>(n));
      std::iota(every.begin(), every.end(), 0);
      std::vector<float> all(size_t(n) * size_t(H)), last(static_cast<size_t>(H));
      m.encode(ids.data(), n, nullptr, -2, nullptr, every.data(), n, all.data());
      put("both ways" + std::to_string(n), all.data(), all.size());
      const int32_t end = n - 1;
      m.encode(ids.data(), n, nullptr, -2, nullptr, &end, 1, last.data());
      if (std::memcmp(last.data(), &all[size_t(end) * size_t(H)], size_t(H) * sizeof(float))) {
        std::fprintf(stderr, "encode both ways: the last of %d rows differs when it alone is wanted\n", n);
        return 1;
      }
      // d1's set mask with every position in the state is the same mask
      const std::vector<int32_t> none(static_cast<size_t>(n), -1);
      std::vector<float> set(size_t(n) * size_t(H));
      m.encode(ids.data(), n, nullptr, n, none.data(), every.data(), n, set.data());
      if (set != all) {
        std::fprintf(stderr, "encode both ways: %d positions differ from a state of them all\n", n);
        return 1;
      }
    }
  }
  if (argc == 7) {  // (the engine under test only: an older one may accept or refuse these differently)
    const std::vector<int32_t> none, group(2, -1);
    m.encode(tokens(2).data(), 2, nullptr, -1, group.data(), none.data(), 0, nullptr);  // no position wanted
    for (const int32_t bad : {-1, V}) {  // refused whatever is wanted
      const int32_t ids[2] = {1, bad};
      try {
        m.encode(ids, 2, nullptr, -1, group.data(), none.data(), 0, nullptr);
      } catch (const std::exception&) {
        continue;
      }
      std::fprintf(stderr, "encode took the id %d\n", bad);
      return 1;
    }
  }
  if (argc == 7) {
    // A block of any number of rows gives each token the bits it gets fed alone, and the NPU sees no
    // row of the longer block before it.
    long live, runs;
    for (int n = 70; n > 0; --n) {
      const auto t = tokens(n);
      std::vector<float> all(size_t(n) * size_t(V));
      m.reset();
      npuOnCpuRows(&live, &runs);
      m.feedAll(t.data(), n, all.data());
      npuOnCpuRows(&live, &runs);
      if (live > n * runs) {
        std::fprintf(stderr, "%d tokens: %ld rows in %ld NPU runs\n", n, live, runs);
        return 1;
      }
      m.reset();
      for (int i = 0; i < n; ++i)
        if (std::memcmp(m.feed(&t[size_t(i)], 1), &all[size_t(i) * size_t(V)], size_t(V) * sizeof(float))) {
          std::fprintf(stderr, "%d tokens: token %d differs from the one fed alone\n", n, i);
          return 1;
        }
    }
  }
  if (argc == 7) {
    // The calls for a sliding window: a tail read and taken back leaves no trace, whether by
    // truncatePosition() or by deleting it; a model they do not know refuses them.
    if (m.info().speculative) {
      try {
        m.truncatePosition(0);
        std::fprintf(stderr, "truncatePosition with a draft layer\n");
        return 1;
      } catch (const std::exception&) {
      }
    }
    o.speculative = false;
    Model w = Model::load(argv[1], o);
    const auto base = tokens(70), junk = tokens(9), tail = tokens(21);
    w.feed(base.data(), 70);
    std::vector<float> state;
    try {
      state = w.saveRecurrent();
    } catch (const std::exception&) {
      std::puts("streaming refused");
      return std::fclose(f) == 0 ? 0 : 1;
    }
    const float* p = w.feed(tail.data(), 21);
    const std::vector<float> want(p, p + V);
    for (int way = 0; way < 2; ++way) {
      w.reset();
      w.feed(base.data(), 70);
      w.feed(junk.data(), 9);
      w.restoreRecurrent(state);
      if (way) w.deleteKVRange(70, 9, 9);
      else w.truncatePosition(70);
      p = w.feed(tail.data(), 21);
      if (std::memcmp(p, want.data(), want.size() * sizeof(float))) {
        std::fprintf(stderr, "streaming: a tail taken back (%d) changes what follows\n", way);
        return 1;
      }
    }
    w.deleteKVRange(10, 20, 20);
    if (w.position() != 71 || w.ropePosition() != 71) return 1;
    p = w.feed(tail.data(), 21);
    put("window", p, size_t(V));
    for (const auto& bad : {std::vector<int>{-1, 1, 1}, {0, 0, 0}, {0, 1 << 30, 1}, {1 << 30, 1 << 30, 1}, {0, 5, -1}}) {
      try {
        w.deleteKVRange(bad[0], bad[1], bad[2]);
      } catch (const std::exception&) {
        continue;
      }
      std::fprintf(stderr, "deleteKVRange took %d, %d, %d\n", bad[0], bad[1], bad[2]);
      return 1;
    }
    std::puts("streaming works");
  }
  return std::fclose(f) == 0 ? 0 : 1;
}
