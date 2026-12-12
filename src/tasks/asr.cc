#include "rcdl/tasks/asr.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

#include "rcdl/backend/engine.h"
#include "float_io.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {

constexpr char kWho[] = "ParaformerAsr";  // prefixes float-input errors

/// Append one UTF-8 encoded code point.
void putUtf8(std::string& s, unsigned cp) {
  if (cp < 0x80) {
    s += static_cast<char>(cp);
  } else if (cp < 0x800) {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    s += static_cast<char>(0xE0 | (cp >> 12));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    s += static_cast<char>(0xF0 | (cp >> 18));
    s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

/// Parse a JSON array of strings. Deliberately just that: a token list is the
/// only JSON this library reads, and a general parser is not worth carrying.
std::vector<std::string> parseJsonStringArray(const std::string& t, const std::string& path) {
  std::vector<std::string> out;
  std::size_t i = t.find('[');
  auto fail = [&](const char* why) {
    throw Error(-1, std::string("RCDL loadTokenList: ") + why + " in " + path);
  };
  if (i == std::string::npos) fail("no '['");
  ++i;
  auto skipWs = [&] {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) ++i;
  };
  skipWs();
  if (i < t.size() && t[i] == ']') return out;
  while (true) {
    skipWs();
    if (i >= t.size() || t[i] != '"') fail("expected a string");
    ++i;
    std::string s;
    while (true) {
      if (i >= t.size()) fail("unterminated string");
      const char c = t[i++];
      if (c == '"') break;
      if (c != '\\') {
        s += c;
        continue;
      }
      if (i >= t.size()) fail("dangling escape");
      const char e = t[i++];
      switch (e) {
        case '"': s += '"'; break;
        case '\\': s += '\\'; break;
        case '/': s += '/'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case 'u': {
          auto hex4 = [&]() -> unsigned {
            if (i + 4 > t.size()) fail("short \\u escape");
            unsigned v = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = t[i++];
              v <<= 4;
              if (h >= '0' && h <= '9') v |= h - '0';
              else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
              else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10;
              else fail("bad \\u escape");
            }
            return v;
          };
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00) {
            if (!(i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u')) fail("lone surrogate");
            i += 2;
            const unsigned lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("bad low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("lone surrogate");
          }
          putUtf8(s, cp);
          break;
        }
        default: fail("unknown escape");
      }
    }
    out.push_back(std::move(s));
    skipWs();
    if (i < t.size() && t[i] == ',') {
      ++i;
      continue;
    }
    if (i < t.size() && t[i] == ']') break;
    fail("expected ',' or ']'");
  }
  return out;
}

bool isSpecial(const std::string& tok) {
  return tok.size() >= 2 && tok.front() == '<' && tok.back() == '>';
}

bool isLatinWord(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (c >= 0x80) return false;
  }
  return std::any_of(s.begin(), s.end(),
                     [](unsigned char c) { return (c | 0x20) >= 'a' && (c | 0x20) <= 'z'; });
}

bool shapeIs(const std::vector<int>& s, std::initializer_list<int> want) {
  return s.size() == want.size() && std::equal(s.begin(), s.end(), want.begin());
}

}  // namespace

int cifIntegrate(const float* alphas, const float* hidden, int frames, int dim,
                 int valid_frames, const CifConfig& cfg, std::vector<float>& embeds) {
  if (alphas == nullptr || hidden == nullptr || frames <= 0 || dim <= 0) {
    throw Error(-1, "RCDL cifIntegrate: null or empty predictor output");
  }
  if (cfg.max_tokens <= 0 || !(cfg.threshold > 0)) {
    throw Error(-1, "RCDL cifIntegrate: max_tokens and threshold must be > 0");
  }
  if (valid_frames < 0 || valid_frames > frames) {
    throw Error(-1, "RCDL cifIntegrate: valid_frames " + std::to_string(valid_frames) +
                        " outside [0, " + std::to_string(frames) + "]");
  }
  const bool tail = cfg.tail_threshold > 0;
  if (tail && valid_frames >= frames) {
    throw Error(-1, "RCDL cifIntegrate: no frame left after valid_frames for the tail weight");
  }
  embeds.assign(static_cast<std::size_t>(cfg.max_tokens) * dim, 0.0f);

  // The FunASR loop, frame by frame: accumulate weight * hidden until the
  // running sum crosses the threshold, emit, and carry the overshoot of that
  // frame into the next token. At most one fire per frame — every Paraformer
  // keeps each alpha below 1.
  const int last = valid_frames + (tail ? 1 : 0);
  std::vector<double> frame(dim, 0.0);
  double integrate = 0.0;
  int count = 0;
  for (int t = 0; t < last; ++t) {
    const bool is_tail = t == valid_frames;
    const double a = is_tail ? cfg.tail_threshold : std::max(0.0f, alphas[t]);
    const float* h = hidden + static_cast<std::size_t>(t) * dim;
    const double completion = 1.0 - integrate;
    integrate += a;
    const bool fire = integrate >= cfg.threshold;
    const double cur = fire ? completion : a;
    for (int d = 0; d < dim; ++d) frame[d] += cur * (is_tail ? 0.0 : h[d]);
    if (fire) {
      if (count < cfg.max_tokens) {
        float* o = embeds.data() + static_cast<std::size_t>(count) * dim;
        for (int d = 0; d < dim; ++d) o[d] = static_cast<float>(frame[d]);
      }
      ++count;
      integrate -= 1.0;
      const double rem = a - cur;
      for (int d = 0; d < dim; ++d) frame[d] = rem * (is_tail ? 0.0 : h[d]);
    }
  }
  return std::min(count, cfg.max_tokens);
}

std::vector<std::string> loadTokenList(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Error(-1, "RCDL loadTokenList: cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string t = ss.str();
  const std::size_t first = t.find_first_not_of(" \t\r\n\xEF\xBB\xBF");
  std::vector<std::string> out;
  if (first != std::string::npos && t[first] == '[') {
    out = parseJsonStringArray(t, path);
  } else {
    // A UTF-8 BOM would otherwise stick to the first token (usually <blank>).
    const bool bom = t.compare(0, 3, "\xEF\xBB\xBF") == 0;
    std::istringstream in(bom ? t.substr(3) : t);
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      // "token<space>id" (k2/sherpa tokens.txt) or a bare token per line.
      const std::size_t sp = line.rfind(' ');
      if (sp != std::string::npos && sp + 1 < line.size() &&
          line.find_first_not_of("0123456789", sp + 1) == std::string::npos) {
        line.resize(sp);
      }
      if (!line.empty()) out.push_back(line);
    }
  }
  if (out.empty()) throw Error(-1, "RCDL loadTokenList: no tokens in " + path);
  return out;
}

std::vector<int> argmaxTokens(const float* logits, int rows, int vocab) {
  if (rows < 0 || vocab <= 0) throw Error(-1, "RCDL argmaxTokens: bad shape");
  std::vector<int> ids(rows);
  if (rows > 0 && logits == nullptr) throw Error(-1, "RCDL argmaxTokens: null logits");
  for (int r = 0; r < rows; ++r) {
    const float* row = logits + static_cast<std::size_t>(r) * vocab;
    ids[r] = static_cast<int>(std::max_element(row, row + vocab) - row);
  }
  return ids;
}

std::string tokensToText(const std::vector<int>& ids, const std::vector<std::string>& vocab) {
  std::string text;
  bool glue = false;        // previous piece ended in "@@"
  bool prev_latin = false;  // previous piece was a Latin word
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(vocab.size())) {
      throw Error(-1, "RCDL tokensToText: token id " + std::to_string(id) +
                          " outside a vocabulary of " + std::to_string(vocab.size()));
    }
    std::string tok = vocab[id];
    if (isSpecial(tok)) continue;
    bool next_glue = false;
    if (tok.size() >= 2 && tok.compare(tok.size() - 2, 2, "@@") == 0) {
      tok.resize(tok.size() - 2);
      next_glue = true;
    }
    const bool latin = isLatinWord(tok);
    if (!glue && latin && prev_latin) text += ' ';
    text += tok;
    glue = next_glue;
    prev_latin = latin;
  }
  return text;
}

ParaformerAsr::ParaformerAsr(Engine& encoder, Engine& predictor, Engine& decoder,
                             std::vector<std::string> vocab, Cmvn cmvn, ParaformerConfig cfg)
    : vocab_(std::move(vocab)), cmvn_(std::move(cmvn)), cfg_(cfg), fbank_(cfg.fbank) {
  user_max_tokens_ = cfg_.cif.max_tokens;
  windows_.push_back(bind(encoder, predictor, decoder, true));
  frames_ = windows_.back().frames;
  max_tokens_ = windows_.back().max_tokens;
  cfg_.cif.max_tokens = std::min(user_max_tokens_, max_tokens_);
  bias_.assign(hid_dim_, 0.0f);
}

void ParaformerAsr::addWindow(Engine& encoder, Engine& predictor, Engine& decoder) {
  const Window w = bind(encoder, predictor, decoder, false);
  for (const Window& o : windows_)
    if (o.frames == w.frames)
      throw Error(-1, "RCDL ParaformerAsr: a window of " + std::to_string(w.frames) + " frames is there already");
  windows_.push_back(w);
  std::sort(windows_.begin(), windows_.end(), [](const Window& a, const Window& b) { return a.frames < b.frames; });
  frames_ = windows_.back().frames;
  max_tokens_ = windows_.back().max_tokens;
  cfg_.cif.max_tokens = std::min(user_max_tokens_, max_tokens_);
}

std::vector<int> ParaformerAsr::windows() const {
  std::vector<int> out;
  for (const Window& w : windows_) out.push_back(w.frames);
  return out;
}

ParaformerAsr::Window ParaformerAsr::bind(Engine& encoder, Engine& predictor, Engine& decoder, bool first) {
  const char* who = "RCDL ParaformerAsr: ";
  Window w;
  w.enc = &encoder;
  w.pred = &predictor;
  w.dec = &decoder;
  Engine& enc_ = encoder;
  Engine& pred_ = predictor;
  Engine& dec_ = decoder;
  // Encoder: [1,T,F] -> [1,T,D].
  if (enc_.numInputs() != 1 || enc_.numOutputs() < 1) {
    throw Error(-1, std::string(who) + "encoder must have 1 input and an output");
  }
  const std::vector<int> ei = detail::logicalInputShape(enc_, 0), eo = detail::logicalOutputShape(enc_, 0);
  if (ei.size() != 3 || ei[0] != 1 || eo.size() != 3 || eo[0] != 1 || eo[1] != ei[1]) {
    throw Error(-1, std::string(who) + "encoder wants [1,T,F] -> [1,T,D], got " +
                        detail::shapeStr(ei) + " -> " + detail::shapeStr(eo));
  }
  const int frames = ei[1];
  w.frames = frames;
  if (first) {
    feat_dim_ = ei[2];
    hid_dim_ = eo[2];
  } else if (ei[2] != feat_dim_ || eo[2] != hid_dim_) {
    throw Error(-1, std::string(who) + "this window's encoder is [1,T," + std::to_string(ei[2]) + "] -> [1,T," +
                        std::to_string(eo[2]) + "], the first one's [1,T," + std::to_string(feat_dim_) +
                        "] -> [1,T," + std::to_string(hid_dim_) + "]: not the same model");
  }
  if (feat_dim_ != cfg_.fbank.num_mel_bins * cfg_.lfr_m) {
    throw Error(-1, std::string(who) + "encoder feature dim " + std::to_string(feat_dim_) +
                        " != num_mel_bins * lfr_m = " +
                        std::to_string(cfg_.fbank.num_mel_bins * cfg_.lfr_m));
  }
  if (cmvn_.dim() != feat_dim_) {
    throw Error(-1, std::string(who) + "CMVN has " + std::to_string(cmvn_.dim()) +
                        " dims, the encoder wants " + std::to_string(feat_dim_));
  }

  // Predictor: [1,T,D] -> alphas [1,T+1] + hidden [1,T+1,D].
  if (pred_.numInputs() != 1 || !shapeIs(detail::logicalInputShape(pred_, 0), {1, frames, hid_dim_})) {
    throw Error(-1, std::string(who) + "predictor input must be " +
                        detail::shapeStr({1, frames, hid_dim_}));
  }
  w.pred_alpha = w.pred_hidden = -1;
  for (int i = 0; i < pred_.numOutputs(); ++i) {
    const std::vector<int> s = detail::logicalOutputShape(pred_, i);
    if (shapeIs(s, {1, frames + 1})) w.pred_alpha = i;
    if (shapeIs(s, {1, frames + 1, hid_dim_})) w.pred_hidden = i;
  }
  if (w.pred_alpha < 0 || w.pred_hidden < 0) {
    throw Error(-1, std::string(who) + "predictor must output alphas " +
                        detail::shapeStr({1, frames + 1}) + " and hidden " +
                        detail::shapeStr({1, frames + 1, hid_dim_}));
  }

  // Decoder: four inputs told apart by shape.
  w.dec_ctx = w.dec_count = w.dec_bias = w.dec_acoustic = -1;
  for (int i = 0; i < dec_.numInputs(); ++i) {
    const std::vector<int> s = detail::logicalInputShape(dec_, i);
    if (shapeIs(s, {1, frames, hid_dim_})) w.dec_ctx = i;
    else if (s.size() == 1 && s[0] == 1) w.dec_count = i;
    else if (shapeIs(s, {1, 1, hid_dim_})) w.dec_bias = i;
    else if (s.size() == 3 && s[0] == 1 && s[2] == hid_dim_) w.dec_acoustic = i;
  }
  if (dec_.numInputs() != 4 || w.dec_ctx < 0 || w.dec_count < 0 || w.dec_bias < 0 ||
      w.dec_acoustic < 0) {
    throw Error(-1, std::string(who) +
                        "decoder must take context [1,T,D], token count [1], bias [1,1,D] "
                        "and acoustic embeddings [1,N,D]");
  }
  w.max_tokens = detail::logicalInputShape(dec_, w.dec_acoustic)[1];
  const std::vector<int> lo = detail::logicalOutputShape(dec_, 0);
  if (lo.size() != 3 || lo[0] != 1 || lo[1] != w.max_tokens) {
    throw Error(-1, std::string(who) + "decoder logits must be [1," +
                        std::to_string(w.max_tokens) + ",V], got " + detail::shapeStr(lo));
  }
  if (lo[2] != static_cast<int>(vocab_.size())) {
    throw Error(-1, std::string(who) + "decoder has " + std::to_string(lo[2]) +
                        " classes but the token list has " + std::to_string(vocab_.size()) +
                        " — wrong tokens file for this model");
  }
  return w;
}

float ParaformerAsr::maxSeconds() const noexcept {
  // Each LFR frame advances lfr_n fbank hops.
  return static_cast<float>(frames_) * cfg_.lfr_n * cfg_.fbank.frame_shift_ms / 1000.0f;
}

int ParaformerAsr::features(const float* pcm, std::size_t samples, std::vector<float>& out) {
  const int nfb = fbank_.compute(pcm, samples, fb_);
  const int n = lfrStack(fb_.data(), nfb, cfg_.fbank.num_mel_bins, cfg_.lfr_m, cfg_.lfr_n, out);
  cmvn_.apply(out.data(), n);
  return n;
}

AsrResult ParaformerAsr::transcribe(const float* pcm, std::size_t samples) {
  // Only the first frames_ LFR frames reach the encoder. Fbank is per frame,
  // so cut the PCM to the fbank frames those need - one past frames_ * lfr_n,
  // which also keeps the truncation visible - and leave a long recording's
  // tail uncomputed.
  const int lfr_n = cfg_.lfr_n, left = (cfg_.lfr_m - 1) / 2;
  const int need = std::max(frames_ * lfr_n + 1, (frames_ - 1) * lfr_n + cfg_.lfr_m - left);
  const std::size_t cap = static_cast<std::size_t>(fbank_.frameLength()) +
                          static_cast<std::size_t>(need - 1) * fbank_.frameShift();
  const int n = features(pcm, std::min(samples, cap), lfr_);
  AsrResult r = transcribeFeatures(lfr_.data(), n);
  const int nfb = fbank_.numFrames(samples);
  r.feature_frames = (nfb + lfr_n - 1) / lfr_n;  // what the whole recording would give
  return r;
}

AsrResult ParaformerAsr::transcribeFeatures(const float* feats, int frames) {
  if (frames <= 0) {  // shorter than one fbank frame: nothing to say
    AsrResult r;
    r.feature_frames = frames;
    return r;
  }
  if (feats == nullptr) throw Error(-1, "RCDL ParaformerAsr: null features");
  // The smallest window the utterance fits; the next one up when it fired all of a smaller
  // window's tokens (a cut-off count, not necessarily the utterance's).
  size_t i = 0;
  while (i + 1 < windows_.size() && windows_[i].frames < frames) ++i;
  for (;; ++i) {
    AsrResult r = run(windows_[i], feats, frames);
    last_window_ = windows_[i].frames;
    const int cap = std::min(user_max_tokens_, windows_[i].max_tokens);
    if (i + 1 == windows_.size() || static_cast<int>(r.token_ids.size()) < cap) return r;
  }
}

AsrResult ParaformerAsr::run(const Window& w, const float* feats, int frames) {
  AsrResult r;
  r.feature_frames = frames;
  Engine& enc_ = *w.enc;
  Engine& pred_ = *w.pred;
  Engine& dec_ = *w.dec;
  const int T = w.frames;
  const int valid = std::min(frames, T);
  r.truncated = frames > T;

  // Encoder input: the utterance, zero-padded to the fixed window.
  x_.assign(static_cast<std::size_t>(T) * feat_dim_, 0.0f);
  std::copy_n(feats, static_cast<std::size_t>(valid) * feat_dim_, x_.data());
  detail::setInputFloat(enc_, 0, x_.data(), x_.size(), stage_, kWho);
  enc_.infer();
  std::vector<int> shape;
  std::vector<float> scratch;
  const float* ctx = detail::outputFloat(enc_, 0, scratch, shape);
  ctx_.assign(ctx, ctx + static_cast<std::size_t>(T) * hid_dim_);

  detail::setInputFloat(pred_, 0, ctx_.data(), ctx_.size(), stage_, kWho);
  pred_.infer();
  const float* al = detail::outputFloat(pred_, w.pred_alpha, scratch, shape);
  alphas_.assign(al, al + T + 1);
  std::vector<float> scratch2;
  const float* hd = detail::outputFloat(pred_, w.pred_hidden, scratch2, shape);
  hidden_.assign(hd, hd + static_cast<std::size_t>(T + 1) * hid_dim_);

  // The count is capped at this window's decoder capacity; the decoder input itself is always
  // the full [max_tokens, D], zero past count.
  CifConfig cif = cfg_.cif;
  cif.max_tokens = std::min(user_max_tokens_, w.max_tokens);
  const int count = cifIntegrate(alphas_.data(), hidden_.data(), T + 1, hid_dim_, valid, cif, embeds_);
  if (count == 0) return r;
  embeds_.resize(static_cast<std::size_t>(w.max_tokens) * hid_dim_, 0.0f);

  const float cnt = static_cast<float>(count);
  detail::setInputFloat(dec_, w.dec_ctx, ctx_.data(), ctx_.size(), stage_, kWho);
  detail::setInputFloat(dec_, w.dec_count, &cnt, 1, stage_, kWho);
  detail::setInputFloat(dec_, w.dec_bias, bias_.data(), bias_.size(), stage_, kWho);
  detail::setInputFloat(dec_, w.dec_acoustic, embeds_.data(), embeds_.size(), stage_, kWho);
  dec_.infer();
  const float* logits = detail::outputFloat(dec_, 0, scratch, shape);
  r.token_ids = argmaxTokens(logits, count, static_cast<int>(vocab_.size()));
  r.text = tokensToText(r.token_ids, vocab_);
  return r;
}

// ---------------------------------------------------------------------------
// SenseVoice
// ---------------------------------------------------------------------------

std::vector<int> ctcCollapse(const std::vector<int>& ids, int blank) {
  std::vector<int> out;
  int prev = -1;
  for (int id : ids) {
    if (id != prev && id != blank) out.push_back(id);
    prev = id;
  }
  return out;
}

std::string sentencePieceText(const std::vector<int>& ids, const std::vector<std::string>& vocab) {
  static const std::string kWordStart = "\xE2\x96\x81";  // U+2581
  std::string t;
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(vocab.size())) continue;
    const std::string& p = vocab[static_cast<std::size_t>(id)];
    if (p.size() == 6 && p.compare(0, 3, "<0x") == 0 && p.back() == '>' && std::isxdigit(static_cast<unsigned char>(p[3])) &&
        std::isxdigit(static_cast<unsigned char>(p[4]))) {  // byte fallback: <0x41>
      t += static_cast<char>(std::stoi(p.substr(3, 2), nullptr, 16));
      continue;
    }
    if (p.size() >= 2 && p.front() == '<' && p.back() == '>') continue;  // <unk>, <|zh|>, ...
    for (std::size_t k = 0; k < p.size();) {
      if (p.compare(k, kWordStart.size(), kWordStart) == 0) {
        t += ' ';
        k += kWordStart.size();
      } else {
        t += p[k++];
      }
    }
  }
  const std::size_t a = t.find_first_not_of(' '), b = t.find_last_not_of(' ');
  return a == std::string::npos ? std::string() : t.substr(a, b - a + 1);
}

std::vector<int> senseVoiceTags(const std::vector<int>& ids, const std::vector<std::string>& vocab,
                                SenseVoiceResult& out) {
  static const char* kLangs[] = {"zh", "en", "yue", "ja", "ko", "nospeech"};
  std::size_t k = 0;
  for (; k < ids.size(); ++k) {
    const int id = ids[k];
    if (id < 0 || id >= static_cast<int>(vocab.size())) break;
    const std::string& p = vocab[static_cast<std::size_t>(id)];
    if (p.size() < 5 || p.compare(0, 2, "<|") != 0 || p.compare(p.size() - 2, 2, "|>") != 0) break;
    const std::string tag = p.substr(2, p.size() - 4);
    bool lang = false;
    for (const char* l : kLangs) lang = lang || tag == l;
    if (lang) out.language = tag;
    else if (tag == "withitn" || tag == "woitn") {}
    else if (out.emotion.empty() && !tag.empty() && std::all_of(tag.begin(), tag.end(), [](char c) {
               return (c >= 'A' && c <= 'Z') || c == '_';
             })) out.emotion = tag;  // (emotions are upper case: NEUTRAL, HAPPY, EMO_UNKNOWN)
    else if (out.event.empty()) out.event = tag;
  }
  return std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end());
}

namespace {
constexpr char kSvWho[] = "SenseVoiceAsr";
int svLanguageId(const std::string& l) {
  if (l == "auto") return 0;
  if (l == "zh") return 3;
  if (l == "en") return 4;
  if (l == "yue") return 7;
  if (l == "ja") return 11;
  if (l == "ko") return 12;
  throw Error(-1, "RCDL SenseVoiceAsr: language must be auto, zh, en, yue, ja or ko, not " + l);
}
}  // namespace

SenseVoiceAsr::SenseVoiceAsr(Engine& model, std::vector<std::string> vocab, Cmvn cmvn, SenseVoiceConfig cfg)
    : model_(model), vocab_(std::move(vocab)), cmvn_(std::move(cmvn)), cfg_(std::move(cfg)), fbank_(cfg_.fbank) {
  const std::string who = std::string("RCDL ") + kSvWho + ": ";
  for (int i = 0; i < model_.numInputs(); ++i) {
    const std::vector<int> s = detail::logicalInputShape(model_, i);
    const std::string n = model_.inputName(i);
    if (s.size() == 3 && s[0] == 1) {
      in_feats_ = i;
      frames_ = s[1];
      feat_dim_ = s[2];
    } else if (n.find("language") != std::string::npos) {
      in_lang_ = i;
    } else if (n.find("text_norm") != std::string::npos) {
      in_norm_ = i;
    }
  }
  if (in_feats_ < 0 || in_lang_ < 0 || in_norm_ < 0) {
    throw Error(-1, who + "the model must take features [1,T,F], \"language\" and \"text_norm\" "
                          "(its length compiled in)");
  }
  if (feat_dim_ != cfg_.fbank.num_mel_bins * cfg_.lfr_m) {
    throw Error(-1, who + "features of " + std::to_string(feat_dim_) + " values, the front end makes " +
                        std::to_string(cfg_.fbank.num_mel_bins * cfg_.lfr_m));
  }
  if (cmvn_.dim() != feat_dim_) {
    throw Error(-1, who + "CMVN has " + std::to_string(cmvn_.dim()) + " values, the features " +
                        std::to_string(feat_dim_));
  }
  const std::vector<int> o = detail::logicalOutputShape(model_, 0);
  if (o.size() != 3 || o[1] != frames_ + 4 || o[2] != static_cast<int>(vocab_.size())) {
    throw Error(-1, who + "logits must be [1, T+4, " + std::to_string(vocab_.size()) + "], got " +
                        detail::shapeStr(o) + " (wrong tokens file?)");
  }
}

float SenseVoiceAsr::maxSeconds() const noexcept {
  return static_cast<float>(frames_) * cfg_.lfr_n * cfg_.fbank.frame_shift_ms / 1000.0f;
}

int SenseVoiceAsr::features(const float* pcm, std::size_t samples, std::vector<float>& out) {
  const int nfb = fbank_.compute(pcm, samples, fb_);
  const int n = lfrStack(fb_.data(), nfb, cfg_.fbank.num_mel_bins, cfg_.lfr_m, cfg_.lfr_n, out);
  cmvn_.apply(out.data(), n);
  return n;
}

SenseVoiceResult SenseVoiceAsr::transcribe(const float* pcm, std::size_t samples, const std::string& language,
                                           bool itn) {
  const int lfr_n = cfg_.lfr_n, left = (cfg_.lfr_m - 1) / 2;
  const int need = std::max(frames_ * lfr_n + 1, (frames_ - 1) * lfr_n + cfg_.lfr_m - left);
  const std::size_t cap = static_cast<std::size_t>(fbank_.frameLength()) +
                          static_cast<std::size_t>(need - 1) * fbank_.frameShift();
  const int n = features(pcm, std::min(samples, cap), lfr_);
  SenseVoiceResult r = transcribeFeatures(lfr_.data(), n, language, itn);
  r.feature_frames = (fbank_.numFrames(samples) + lfr_n - 1) / lfr_n;
  return r;
}

SenseVoiceResult SenseVoiceAsr::transcribeFeatures(const float* feats, int frames, const std::string& language,
                                                   bool itn) {
  SenseVoiceResult r;
  r.feature_frames = frames;
  const float lang = static_cast<float>(svLanguageId(language)), norm = itn ? 14.0f : 15.0f;
  if (frames <= 0) return r;
  if (feats == nullptr) throw Error(-1, "RCDL SenseVoiceAsr: null features");
  const int valid = std::min(frames, frames_);
  r.truncated = frames > frames_;
  x_.assign(static_cast<std::size_t>(frames_) * feat_dim_, 0.0f);
  std::copy_n(feats, static_cast<std::size_t>(valid) * feat_dim_, x_.data());
  detail::setInputFloat(model_, in_feats_, x_.data(), x_.size(), stage_, kSvWho);
  detail::setInputFloat(model_, in_lang_, &lang, 1, stage_, kSvWho);
  detail::setInputFloat(model_, in_norm_, &norm, 1, stage_, kSvWho);
  model_.infer();
  std::vector<int> shape;
  std::vector<float> scratch;
  const float* logits = detail::outputFloat(model_, 0, scratch, shape);
  // The four tag rows, then the recording's rows; the padding's are not read.
  const std::vector<int> ids = argmaxTokens(logits, 4 + valid, static_cast<int>(vocab_.size()));
  r.token_ids = ctcCollapse(ids, 0);
  r.text = sentencePieceText(senseVoiceTags(r.token_ids, vocab_, r), vocab_);
  return r;
}

// ---------------------------------------------------------------------------
// Moonshine
// ---------------------------------------------------------------------------

MoonshineAsr::MoonshineAsr(Engine& encoder, Engine& decoder, std::vector<std::string> vocab, MoonshineConfig cfg)
    : enc_(encoder), dec_(decoder), vocab_(std::move(vocab)), cfg_(cfg) {
  const std::string who = "RCDL MoonshineAsr: ";
  const std::vector<int> a = detail::logicalInputShape(enc_, 0);
  if (enc_.numInputs() != 1 || a.size() != 2 || a[0] != 1) throw Error(-1, who + "the encoder takes audio [1, N]");
  window_ = a[1];
  const std::vector<int> ck = detail::logicalOutputShape(enc_, 0);
  if (enc_.numOutputs() != 2 || ck.size() != 4) throw Error(-1, who + "the encoder gives cross_k, cross_v [layers, heads, T, d]");
  layers_ = ck[0], heads_ = ck[1], frames_ = ck[2], dim_ = ck[3];
  auto in = [&](const char* name) {
    const int i = detail::inputIndex(dec_, name);
    if (i < 0) throw Error(-1, who + "the decoder has no input " + name);
    return i;
  };
  in_token_ = in("token"), in_pos_ = in("pos"), in_self_mask_ = in("self_mask"), in_self_k_ = in("self_k"),
  in_self_v_ = in("self_v"), in_cross_mask_ = in("cross_mask"), in_cross_k_ = in("cross_k"), in_cross_v_ = in("cross_v");
  auto out = [&](const char* name) {
    const int i = detail::outputIndex(dec_, name);
    if (i < 0) throw Error(-1, who + "the decoder has no output " + name);
    return i;
  };
  out_logits_ = out("logits"), out_k_ = out("new_k"), out_v_ = out("new_v");
  const std::vector<int> sk = detail::logicalInputShape(dec_, in_self_k_);
  if (sk.size() != 4 || sk[0] != layers_ || sk[1] != heads_ || sk[3] != dim_)
    throw Error(-1, who + "self_k " + detail::shapeStr(sk) + " does not match the encoder's cross_k " + detail::shapeStr(ck));
  lmax_ = sk[2];
  if (detail::logicalInputShape(dec_, in_cross_k_) != ck)
    throw Error(-1, who + "the decoder's cross_k is not the encoder's " + detail::shapeStr(ck));
  const std::vector<int> lg = detail::logicalOutputShape(dec_, out_logits_);
  vocab_size_ = lg.back();
  if (static_cast<int>(vocab_.size()) < vocab_size_)
    throw Error(-1, who + "the vocabulary has " + std::to_string(vocab_.size()) + " pieces for " + std::to_string(vocab_size_) + " logits");
}

std::vector<int> MoonshineAsr::decodeWindow(const float* pcm, std::size_t samples) {
  samples = std::min(samples, static_cast<std::size_t>(window_));
  audio_.assign(static_cast<std::size_t>(window_), 0.0f);
  std::copy_n(pcm, samples, audio_.begin());
  detail::setInputFloat(enc_, 0, audio_.data(), audio_.size(), stage_, "MoonshineAsr");
  enc_.infer();
  std::vector<float> s0, s1;
  std::vector<int> shape;
  const std::size_t cross = static_cast<std::size_t>(layers_) * heads_ * frames_ * dim_;
  const float* ck = detail::outputFloat(enc_, 0, s0, shape);
  detail::setInputFloat(dec_, in_cross_k_, ck, cross, stage_, "MoonshineAsr");
  const float* cv = detail::outputFloat(enc_, 1, s1, shape);
  detail::setInputFloat(dec_, in_cross_v_, cv, cross, stage_, "MoonshineAsr");
  // the window's padding hidden from the cross-attention: one row per 320 samples
  const int valid = static_cast<int>((samples + 319) / 320);
  cmask_.assign(static_cast<std::size_t>(frames_), -1e9f);
  std::fill_n(cmask_.begin(), std::min(valid, frames_), 0.0f);
  detail::setInputFloat(dec_, in_cross_mask_, cmask_.data(), cmask_.size(), stage_, "MoonshineAsr");
  const std::size_t row = static_cast<std::size_t>(dim_), plane = static_cast<std::size_t>(lmax_) * row;
  sk_.assign(static_cast<std::size_t>(layers_) * heads_ * plane, 0.0f);
  sv_.assign(sk_.size(), 0.0f);
  const int limit = std::min(lmax_, static_cast<int>(cfg_.tokens_per_second * static_cast<float>(samples) / 16000.0f) + 8);
  std::vector<int> out;
  int token = cfg_.bos;
  for (int p = 0; p < limit; ++p) {
    one_.assign(1, static_cast<float>(token));
    detail::setInputFloat(dec_, in_token_, one_.data(), 1, stage_, "MoonshineAsr");
    one_.assign(1, static_cast<float>(p));
    detail::setInputFloat(dec_, in_pos_, one_.data(), 1, stage_, "MoonshineAsr");
    mask_.assign(static_cast<std::size_t>(lmax_), -1e9f);
    std::fill_n(mask_.begin(), p, 0.0f);
    detail::setInputFloat(dec_, in_self_mask_, mask_.data(), mask_.size(), stage_, "MoonshineAsr");
    detail::setInputFloat(dec_, in_self_k_, sk_.data(), sk_.size(), stage_, "MoonshineAsr");
    detail::setInputFloat(dec_, in_self_v_, sv_.data(), sv_.size(), stage_, "MoonshineAsr");
    dec_.infer();
    std::vector<float> a0, a1, a2;
    const float* lg = detail::outputFloat(dec_, out_logits_, a0, shape);
    const float* nk = detail::outputFloat(dec_, out_k_, a1, shape);
    const float* nv = detail::outputFloat(dec_, out_v_, a2, shape);
    for (int lh = 0; lh < layers_ * heads_; ++lh) {  // the step's own row of the cache
      std::copy_n(nk + static_cast<std::size_t>(lh) * row, row, sk_.begin() + static_cast<std::ptrdiff_t>(lh * plane + p * row));
      std::copy_n(nv + static_cast<std::size_t>(lh) * row, row, sv_.begin() + static_cast<std::ptrdiff_t>(lh * plane + p * row));
    }
    token = static_cast<int>(std::max_element(lg, lg + vocab_size_) - lg);
    if (token == cfg_.eos) break;
    out.push_back(token);
  }
  return out;
}

std::size_t quietCut(const float* pcm, std::size_t samples, std::size_t window, std::size_t search, std::size_t frame) {
  if (samples <= window) return samples;
  const std::size_t hi = window - window % frame, lo = hi > search ? hi - search : 0;
  std::size_t best = hi;
  double least = -1.0;
  for (std::size_t s = lo; s + frame <= hi; s += frame) {  // the quietest frame's start, the latest of equals
    double e = 0.0;
    for (std::size_t k = 0; k < frame; ++k) e += double(pcm[s + k]) * pcm[s + k];
    if (least < 0.0 || e <= least) least = e, best = s;
  }
  return std::max<std::size_t>(best, frame);
}

std::string MoonshineAsr::transcribe(const float* pcm, std::size_t samples) {
  std::string text;
  const std::size_t w = static_cast<std::size_t>(window_);
  for (std::size_t a = 0; a < samples;) {
    // a longer remainder cut at its quietest 20 ms of the window's last 2 s
    const std::size_t n = quietCut(pcm + a, samples - a, w, 32000, 320);
    const std::string t = sentencePieceText(decodeWindow(pcm + a, n), vocab_);
    if (!t.empty()) text += (text.empty() ? "" : " ") + t;
    a += n;
  }
  return text;
}

}  // namespace rcdl

