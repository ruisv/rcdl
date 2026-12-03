#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Speech synthesis: Kokoro-82M v1.1-zh (Mandarin and English, 24 kHz)
// ===========================================================================
//
// Kokoro (StyleTTS 2's text side and an iSTFTNet vocoder, 82M parameters)
// turns a phoneme string and a voice into speech in one pass: no sampling
// loop, no separate vocoder. It is three fixed-shape models
// (scripts/kokoro_export.py) with the CPU between them:
//
//   phonemes -> ids -> [text]  durations, d, t_en          (L tokens)
//            -> frames = round(duration / speed), at least 1; d and t_en
//               repeated frame by frame                    (F frames of 25 ms)
//            -> [f0n]  pitch and energy                     (2F values)
//            -> the harmonic source from the pitch, its STFT
//            -> [decoder]  log magnitudes and phases        (120F + 1 frames)
//            -> exp, sin, inverse STFT -> 600F samples at 24 kHz
//
// A voice is a [510, 256] table: row k is the style for k + 1 phonemes, its
// first half the decoder's, its second the text side's. The models are
// padded to L tokens and T frames; their padding takes no part (masked
// statistics, lengths to the LSTMs), so a short sentence is exactly the
// unpadded model's.

/// Frames per token: round(dur / speed) (ties to even, as torch.round), at
/// least 1. `dur` is the text model's output for the `tokens` real tokens.
std::vector<int> kokoroFrames(const float* dur, int tokens, float speed);

/// The generator's harmonic source on 2F pitch values (Hz, a value per
/// half frame): the fundamental and 8 overtones of amplitude 0.1 where the
/// pitch passes 10 Hz, their phase accumulated at the half-frame rate and
/// interpolated linearly to the sample rate (300 samples a value, as the
/// model's upsample and downsample of it), noise of std 0.003 where voiced
/// and 0.033 where not (seed 0: none), merged by the source's linear layer
/// (`w` 9 weights, `b`) and a tanh: 300 * n samples. The phase is kept in
/// double precision (the model's own float32 is rounding noise past a few
/// seconds).
std::vector<float> kokoroHarmonicSource(const float* f0, int n, const float* w, float b, std::uint32_t seed);

/// STFT of n samples as the generator takes it (n_fft 20, hop 5, a periodic
/// Hann window, the signal reflected 10 samples at each end): frames =
/// 1 + n / 5; magnitudes [11][frames] then phases [11][frames] (atan2) into
/// `out` (22 * frames values).
void kokoroStft(const float* x, int n, std::vector<float>& out, int& frames);

/// The generator's output to samples: x [22][stride] (log magnitudes, then
/// phases before their sine), the first `frames` columns of each row: the
/// inverse STFT of exp(x[:11]) * e^(i sin(x[11:])), window-normalised and
/// trimmed: 5 * (frames - 1) samples.
std::vector<float> kokoroIstft(const float* x, int frames, int stride);

/// The phoneme symbols (kokoro_tokens.json: a JSON array, the symbol of
/// each id, "" for an unused one) and the ids of a phoneme string (UTF-8; a
/// symbol the table lacks is skipped, as the model's own front end does).
class KokoroVocab {
 public:
  explicit KokoroVocab(const std::string& tokens_json);
  /// Ids of the string's symbols; `symbols` gets its length in code points
  /// (the voice row is chosen by it).
  std::vector<int> ids(const std::string& phonemes, int* symbols = nullptr) const;
  int size() const noexcept { return int(id_.size()); }

 private:
  std::unordered_map<std::uint32_t, int> id_;
};

/// Mandarin text -> Kokoro v1.1-zh's phoneme symbols, as misaki's ZHG2P
/// (version 1.1) writes them: digits read out, punctuation folded to ASCII,
/// the text cut into words over jieba's dictionary (its most probable
/// route; words it would find with its HMM stay characters), the words'
/// pinyin from the lexicon (scripts/kokoro_lexicon.py: pypinyin's, as
/// misaki looks it up), then misaki's (PaddleSpeech's) merges, tone sandhi
/// (不, 一, neutral tones, third tones) and erhua, as bopomofo-like symbols
/// with tone digits, "/" between words.
///
/// With an English lexicon (scripts/kokoro_lexicon.py --en: misaki's US
/// dictionaries, then CMUdict's names), Latin words are read as misaki's
/// English G2P reads them (the, to, a, in by the next word; capitals
/// stressed, a word in capitals amid lower case a proper noun; -s, -ed,
/// -ing built on their stems; numbers, years and money in words; parts
/// joined without a space read as misaki joins them), its spaCy tagger
/// aside: a word misaki reads by its tag (live, read, use, that) takes the
/// reading the lexicon's table of neighbours picks, else its default; one
/// the dictionaries lack is read as the fewest known words it is made of,
/// else letter by letter (misaki leaves those to espeak-ng). A text without
/// Chinese is read as English throughout. Without one, Latin words are left
/// out, as the model's own Mandarin pipeline does.
class KokoroFrontend {
 public:
  explicit KokoroFrontend(const std::string& lexicon_zh, const std::string& lexicon_en = "");
  /// The phonemes of a text.
  std::string phonemes(const std::string& text) const;
  /// English words alone, as misaki's en.G2P (an empty string without an English lexicon).
  std::string english(const std::string& text) const;
  /// The text cut at sentence ends (and, past `max_symbols`, at commas,
  /// then anywhere) into chunks of at most max_symbols phonemes each.
  std::vector<std::string> chunks(const std::string& text, int max_symbols) const;
  int lexiconSize() const noexcept;

  struct Entry;  // (the lexicon's)
  struct EnglishWord {  // (the English lexicon's: where in its text a word and its readings are)
    std::uint32_t word = 0, reading = 0, last = 0;  // (last: the reading at a phrase's end, if another)
    std::uint16_t word_len = 0, reading_len = 0, last_len = 0;
    bool gold = true;           // from misaki's gold dictionary (a proper noun is read only from it)
    bool noun_spelled = false;  // spelled out as a noun (RE, WHO)
  };

 private:
  std::string mandarin(const std::u32string& text) const;
  std::string en_text_;          // the English lexicon as read
  std::vector<EnglishWord> en_;  // its words, in byte order
  std::unordered_map<std::string, std::pair<std::string, float>> en_ctx_;  // "word\tcontext" -> reading, share
  std::unordered_map<std::u32string, int> index_;  // word -> entries_
  std::vector<std::u32string> words_;
  std::vector<int> freq_;
  std::vector<std::string> tag_, py_;
  double log_total_ = 0;
  int max_len_ = 1;
};

struct KokoroConfig {
  float speed = 1.0f;       ///< > 1 speaks faster
  std::uint32_t seed = 1;   ///< the source's noise; 0: none (deterministic, quieter consonants)
};

/// One chunk's speech.
struct KokoroResult {
  std::vector<float> pcm;          ///< 24 kHz
  int sample_rate = 24000;
  std::vector<int> durations;      ///< frames per token, the two boundary tokens included
  bool truncated = false;          ///< too many tokens or frames for the builds
};

/// The three builds and the source's linear layer (kokoro_source.npy, [1,
/// 10]: its 9 weights then its bias).
///   text     in  ids [1, L], tokens [1], style [1, 128]
///            out dur [1, L], d [1, L, 640], t_en [1, 512, L]
///   f0n      in  en [1, 640, T], frames [1], style [1, 128]
///            out f0 [1, 2T], n [1, 2T]
///   decoder  in  asr [1, 512, T], f0 [1, 2T], n [1, 2T], style [1, 128],
///                har [1, 22, 120T + 1], frames [1]
///            out x [1, 22, 120T + 1]
/// L and T are read from the Engines.
class KokoroAcoustic {
 public:
  KokoroAcoustic(Engine& text, Engine& f0n, Engine& decoder, const std::string& source_npy);

  /// `ids`: one chunk's phoneme ids (no boundary tokens; at most maxTokens()
  /// - 2), `style`: the voice's row for it (256 values). More frames than
  /// the build holds: cut, and flagged.
  KokoroResult synthesize(const int* ids, int n, const float* style, const KokoroConfig& cfg = {});

  /// Another pair of f0n and decoder builds, for another number of frames
  /// (scripts/kokoro_export.py --frames): a chunk runs on the shortest that
  /// holds its frames (a short sentence on a 256-frame pair does half the
  /// work of a 512-frame one).
  void addLength(Engine& f0n, Engine& decoder);

  int maxTokens() const noexcept { return L_; }
  /// The longest pair's frames.
  int maxFrames() const noexcept;

 private:
  struct Pair {
    Engine* f0n;
    Engine* dec;
    int T = 0;
    int f_en = -1, f_frames = -1, f_style = -1, f_f0 = -1, f_n = -1;
    int d_asr = -1, d_f0 = -1, d_n = -1, d_style = -1, d_har = -1, d_frames = -1, d_x = -1;
  };
  Pair pair(Engine& f0n, Engine& decoder) const;

  Engine& text_;
  std::vector<Pair> pairs_;  // by frames, shortest first
  float src_w_[9] = {}, src_b_ = 0;
  int L_ = 0;
  int t_ids_ = -1, t_tok_ = -1, t_style_ = -1, t_dur_ = -1, t_d_ = -1, t_ten_ = -1;
  std::vector<float> d_, ten_, en_, asr_, f0_, nn_, har_, x_, stage_;
};

/// Text in, 24 kHz speech out: the frontend's chunks (a sentence at a
/// time, each within the text build), each through the acoustic model with
/// the voice's row for its length, concatenated. A chunk whose frames
/// would pass the build is read in two halves (cut at a word).
struct KokoroTtsResult {
  std::vector<float> pcm;
  int sample_rate = 24000;
  int chunks = 0;
  bool truncated = false;
};

class KokoroTts {
 public:
  /// `voice`: a kokoro_voice_*.npy table [510, 256].
  KokoroTts(KokoroFrontend frontend, KokoroAcoustic& acoustic, const std::string& tokens_json,
            const std::string& voice);
  KokoroTtsResult synthesize(const std::string& text, const KokoroConfig& cfg = {});
  /// One chunk's phonemes (as KokoroFrontend writes them).
  KokoroResult speak(const std::string& phonemes, const KokoroConfig& cfg = {});
  void setVoice(const std::string& voice);
  const KokoroFrontend& frontend() const noexcept { return fe_; }

 private:
  KokoroFrontend fe_;
  KokoroAcoustic& am_;
  KokoroVocab vocab_;
  std::vector<float> voice_;
  int rows_ = 0;
};

}  // namespace rcdl
