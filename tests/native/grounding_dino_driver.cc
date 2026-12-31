// Host driver for src/tasks/grounding_dino.cc: the prompt parser and the pure
// decode, without an Engine or a board. Built and driven by
// tests/test_grounding_dino.py.
//
// stdin:
//   queries tokens img_w img_h box_thresh text_thresh max_dets apply_sigmoid nphrases
//   nphrases lines "<begin> <end> <label>"      (only when no prompt file is given)
//   queries lines: 4 box floats then `tokens` logits
//
// argv[1]: optional prompt file (GroundingDinoPrompt::fromFile), or "-" for
//          the spans on stdin (which is also what no argument means).
// argv[2]: "require" -> also call prompt.requireWithin(tokens).
//
// stdout:
//   prompt <n>
//   span <begin> <end> <label>
//   count <n>
//   det <class_id> <score> <x1> <y1> <x2> <y2> <label>
//   error <what>     (exit 3)
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/tasks/grounding_dino.h"

namespace {

std::string trimLeading(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  return b == std::string::npos ? std::string() : s.substr(b);
}

}  // namespace

int main(int argc, char** argv) {
  int queries = 0, tokens = 0, max_dets = 0, apply_sigmoid = 1, nphrases = 0;
  float img_w = 0, img_h = 0, box_thresh = 0, text_thresh = 0;
  if (!(std::cin >> queries >> tokens >> img_w >> img_h >> box_thresh >> text_thresh >> max_dets >>
        apply_sigmoid >> nphrases))
    return 2;
  try {
    rcdl::GroundingDinoPrompt prompt;
    if (argc > 1 && std::string(argv[1]) != "-") {
      prompt = rcdl::GroundingDinoPrompt::fromFile(argv[1]);
    } else {
      std::vector<std::string> labels;
      std::vector<rcdl::PhraseSpan> spans;
      for (int i = 0; i < nphrases; ++i) {
        int b = 0, e = 0;
        std::string rest;
        if (!(std::cin >> b >> e)) return 2;
        std::getline(std::cin, rest);
        labels.push_back(trimLeading(rest));
        spans.push_back(rcdl::PhraseSpan{b, e});
      }
      prompt = rcdl::GroundingDinoPrompt::fromList(labels, spans);
    }
    if (argc > 2 && std::string(argv[2]) == "require") prompt.requireWithin(tokens);
    std::printf("prompt %zu\n", prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i)
      std::printf("span %d %d %s\n", prompt.spans[i].begin, prompt.spans[i].end, prompt.labels[i].c_str());
    if (queries > 0 && tokens > 0) {
      std::vector<float> boxes(static_cast<std::size_t>(queries) * 4);
      std::vector<float> logits(static_cast<std::size_t>(queries) * tokens);
      for (int q = 0; q < queries; ++q) {
        for (int k = 0; k < 4; ++k) std::cin >> boxes[static_cast<std::size_t>(q) * 4 + k];
        for (int t = 0; t < tokens; ++t) std::cin >> logits[static_cast<std::size_t>(q) * tokens + t];
      }
      rcdl::GroundingDinoConfig cfg;
      cfg.box_thresh = box_thresh;
      cfg.text_thresh = text_thresh;
      cfg.max_dets = max_dets;
      cfg.apply_sigmoid = apply_sigmoid != 0;
      const std::vector<rcdl::Detection> dets = rcdl::decodeGroundingDino(
          boxes.data(), logits.data(), queries, tokens, prompt, cfg, img_w, img_h);
      std::printf("count %zu\n", dets.size());
      for (const rcdl::Detection& d : dets)
        std::printf("det %d %.6f %.4f %.4f %.4f %.4f %s\n", d.class_id, d.score, d.x1, d.y1, d.x2, d.y2,
                    prompt.label(d.class_id).c_str());
    } else {
      std::printf("count 0\n");
    }
    return 0;
  } catch (const rcdl::Error& e) {
    std::printf("error %s\n", e.what());
    return 3;
  }
}
