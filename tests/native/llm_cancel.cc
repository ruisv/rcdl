// SPDX-License-Identifier: Apache-2.0
// The real engine on npu_on_cpu.cc. Check both prefill schedules, including an in-flight
// successor, a separate live sequence and a saved prefix. Each run compares every logit.
#include <algorithm>
#include <cassert>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"

using namespace rcdl::llm;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  for (bool overlap : {false, true}) {
    for (bool speculative : {false, true}) {
      LoadOptions o;
      o.max_context = 512;
      o.threads = 2;
      o.pin_threads = false;
      o.sequences = 2;
      o.overlap = overlap;
      o.speculative = speculative;
      Model m = Model::load(argv[1], o);
      assert(m.info().speculative == speculative);
      const int V = m.info().vocab, H = m.info().hidden, C = o.prefill_chunk, n = 4 * C + 2;
      std::vector<int32_t> ids(n), mixed(n), pos(3 * n);
      for (int i = 0; i < n; ++i) {
        ids[i] = (31 * i + 7) % V;
        mixed[i] = i % 2 ? -1 : ids[i];
        pos[3 * i] = pos[3 * i + 1] = pos[3 * i + 2] = 10 + i / 2;
      }
      std::vector<float> rows(n / 2 * H, 0.5f), ds(n * H, 0.25f);
      auto run = [&](bool images, const std::function<bool()>& stop) {
        if (images) {
          if (stop)
            return m.feedMixedCancellable(mixed.data(), n, rows.data(), pos.data(), 1, stop, ds.data(), 2);
          return m.feedMixedDeepStack(mixed.data(), n, rows.data(), pos.data(), 1, ds.data(), 2);
        }
        return stop ? m.feedCancellable(ids.data(), n, stop) : m.feed(ids.data(), n);
      };
      auto continuation = [&](const float* first) {
        assert(first);
        std::vector<float> results(first, first + V);
        Sampler sampler{SamplingParams{}};
        int32_t cur = int(std::max_element(first, first + V) - first);
        for (int step = 0; step < 8; ++step) {
          if (speculative) {
            int32_t out[2];
            const int count = m.speculativeStep(cur, sampler, out);
            for (int j = 0; j < count; ++j) results.push_back(float(out[j]));
            cur = out[count - 1];
          } else {
            const float* l = m.feed(&cur, 1);
            cur = int(std::max_element(l, l + V) - l);
            results.push_back(float(cur));
          }
          results.insert(results.end(), m.logits(), m.logits() + V);
        }
        return results;
      };
      auto same = [](const auto& a, const auto& b) {
        assert(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
      };
      const auto caller = std::this_thread::get_id();
      for (int size : {C + 1, 2 * C, 4 * C}) {
        int polls = 0;
        assert(!m.feedCancellable(ids.data(), size, [&] {
          assert(std::this_thread::get_id() == caller);
          return ++polls == 1 + (size + C - 1) / C;
        }));
        assert(m.position() == 0);
      }
      m.feed(ids.data(), 7);
      auto prefix = m.save();
      m.use(1);
      m.feed(ids.data(), 7);
      const auto after_prefix = continuation(m.feed(ids.data() + 7, 11));
      for (bool images : {false, true}) {
        m.reset();
        m.resetTiming();
        const auto expected = continuation(run(images, {}));
        const int submissions = m.timing().npu_submissions;
        m.reset();
        m.resetTiming();
        int polls = 0;
        same(expected, continuation(run(images, [&] { ++polls; return false; })));
        assert(polls == 6 && m.timing().npu_submissions == submissions);
        for (int stop_at : {0, 1, 2, 5}) {
          m.restore(*prefix);
          m.resetTiming();
          polls = 0;
          assert(!run(images, [&] { return polls++ == stop_at; }));
          assert(polls == stop_at + 1);
          assert(m.position() == 0 && m.ropePosition() == 0 && m.lastHidden().empty());
          assert(std::all_of(m.logits(), m.logits() + V, [](float x) { return x == 0; }));
          assert(m.position(0) == 7 && m.current() == 1);
          assert((m.timing().npu_submissions == 0) == (stop_at == 0));
          same(expected, continuation(run(images, {})));
          m.restore(*prefix);
          same(after_prefix, continuation(m.feed(ids.data() + 7, 11)));
        }
      }
      m.reset();
      int polls = 0;
      try {
        run(false, [&] {
          if (++polls == 3) throw std::runtime_error("poll failed");
          return false;
        });
        return 1;
      } catch (const std::runtime_error& e) {
        assert(!std::strcmp(e.what(), "poll failed") && m.position() == 0);
      }
      m.use(0);
      same(after_prefix, continuation(m.feed(ids.data() + 7, 11)));
    }
  }
}
