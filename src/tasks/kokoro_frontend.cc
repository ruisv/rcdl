// KokoroFrontend: Mandarin text -> Kokoro v1.1-zh's phonemes, as misaki's
// ZHG2P (version 1.1) writes them.
//
// The merges, the tone sandhi and the erhua below are ported from misaki's
// zh_frontend.py and tone_sandhi.py, which adapt PaddleSpeech's
// (paddlespeech/t2s/frontend/zh_frontend.py and tone_sandhi.py, Copyright
// (c) 2021 PaddlePaddle Authors, Apache License 2.0), word lists included.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/tasks/kokoro.h"
#include "rcdl/tasks/tts.h"

namespace rcdl {

namespace {

std::u32string toU32(const std::string& s) {
  std::u32string out;
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    char32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += static_cast<std::size_t>(n);
  }
  return out;
}

std::string toU8(const std::u32string& s) {
  std::string out;
  for (char32_t c : s) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  return out;
}

bool isHan(char32_t c) { return c >= 0x4E00 && c <= 0x9FFF; }

// Python's str.isnumeric() over the characters a Mandarin word holds.
bool isNumeric(char32_t c) {
  static const std::u32string han = U"〇一七万三九二五亖亿什仟仨伍佰億兆兩八六十千卄卅卌叁参參叄四壱壹幺廾廿弌弍弎弐拾捌柒漆玖百肆萬貮貳贰阡陆陌陸零";
  return (c >= U'0' && c <= U'9') || han.find(c) != std::u32string::npos;
}

bool isSpace(char32_t c) { return c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == U'\v' || c == U'\f' || c == 0x3000; }

const std::u32string kBu = U"不", kYi = U"一";
// ZHFrontend's punctuation (one character each) and ToneSandhi's (a string searched).
const std::u32string kPunc = U";:,.!?—…\"()“”";
const std::u32string kSandhiPunc = U"、：，；。？！“”‘’':,;.?!";

bool inPunc(const std::u32string& w) { return w.size() == 1 && kPunc.find(w[0]) != std::u32string::npos; }

const std::unordered_set<std::u32string>& mustNeural() {
  static const std::unordered_set<std::u32string> s = [] {
    const char32_t* words[] = {
        U"麻烦", U"麻利", U"鸳鸯", U"高粱", U"骨头", U"骆驼", U"马虎", U"首饰", U"馒头", U"馄饨", U"风筝", U"难为", U"队伍",
        U"阔气", U"闺女", U"门道", U"锄头", U"铺盖", U"铃铛", U"铁匠", U"钥匙", U"里脊", U"里头", U"部分", U"那么", U"道士",
        U"造化", U"迷糊", U"连累", U"这么", U"这个", U"运气", U"过去", U"软和", U"转悠", U"踏实", U"跳蚤", U"跟头", U"趔趄",
        U"财主", U"豆腐", U"讲究", U"记性", U"记号", U"认识", U"规矩", U"见识", U"裁缝", U"补丁", U"衣裳", U"衣服", U"衙门",
        U"街坊", U"行李", U"行当", U"蛤蟆", U"蘑菇", U"薄荷", U"葫芦", U"葡萄", U"萝卜", U"荸荠", U"苗条", U"苗头", U"苍蝇",
        U"芝麻", U"舒服", U"舒坦", U"舌头", U"自在", U"膏药", U"脾气", U"脑袋", U"脊梁", U"能耐", U"胳膊", U"胭脂", U"胡萝",
        U"胡琴", U"胡同", U"聪明", U"耽误", U"耽搁", U"耷拉", U"耳朵", U"老爷", U"老实", U"老婆", U"戏弄", U"将军", U"翻腾",
        U"罗嗦", U"罐头", U"编辑", U"结实", U"红火", U"累赘", U"糨糊", U"糊涂", U"精神", U"粮食", U"簸箕", U"篱笆", U"算计",
        U"算盘", U"答应", U"笤帚", U"笑语", U"笑话", U"窟窿", U"窝囊", U"窗户", U"稳当", U"稀罕", U"称呼", U"秧歌", U"秀气",
        U"秀才", U"福气", U"祖宗", U"砚台", U"码头", U"石榴", U"石头", U"石匠", U"知识", U"眼睛", U"眯缝", U"眨巴", U"眉毛",
        U"相声", U"盘算", U"白净", U"痢疾", U"痛快", U"疟疾", U"疙瘩", U"疏忽", U"畜生", U"生意", U"甘蔗", U"琵琶", U"琢磨",
        U"琉璃", U"玻璃", U"玫瑰", U"玄乎", U"狐狸", U"状元", U"特务", U"牲口", U"牙碜", U"牌楼", U"爽快", U"爱人", U"热闹",
        U"烧饼", U"烟筒", U"烂糊", U"点心", U"炊帚", U"灯笼", U"火候", U"漂亮", U"滑溜", U"溜达", U"温和", U"清楚", U"消息",
        U"浪头", U"活泼", U"比方", U"正经", U"欺负", U"模糊", U"槟榔", U"棺材", U"棒槌", U"棉花", U"核桃", U"栅栏", U"柴火",
        U"架势", U"枕头", U"枇杷", U"机灵", U"本事", U"木头", U"木匠", U"朋友", U"月饼", U"月亮", U"暖和", U"明白", U"时候",
        U"新鲜", U"故事", U"收拾", U"收成", U"提防", U"挖苦", U"挑剔", U"指甲", U"指头", U"拾掇", U"拳头", U"拨弄", U"招牌",
        U"招呼", U"抬举", U"护士", U"折腾", U"扫帚", U"打量", U"打算", U"打扮", U"打听", U"打发", U"扎实", U"扁担", U"戒指",
        U"懒得", U"意识", U"意思", U"悟性", U"怪物", U"思量", U"怎么", U"念头", U"念叨", U"别人", U"快活", U"忙活", U"志气",
        U"心思", U"得罪", U"张罗", U"弟兄", U"开通", U"应酬", U"庄稼", U"干事", U"帮手", U"帐篷", U"希罕", U"师父", U"师傅",
        U"巴结", U"巴掌", U"差事", U"工夫", U"岁数", U"屁股", U"尾巴", U"少爷", U"小气", U"小伙", U"将就", U"对头", U"对付",
        U"寡妇", U"家伙", U"客气", U"实在", U"官司", U"学问", U"字号", U"嫁妆", U"媳妇", U"媒人", U"婆家", U"娘家", U"委屈",
        U"姑娘", U"姐夫", U"妯娌", U"妥当", U"妖精", U"奴才", U"女婿", U"头发", U"太阳", U"大爷", U"大方", U"大意", U"大夫",
        U"多少", U"多么", U"外甥", U"壮实", U"地道", U"地方", U"在乎", U"困难", U"嘴巴", U"嘱咐", U"嘟囔", U"嘀咕", U"喜欢",
        U"喇嘛", U"喇叭", U"商量", U"唾沫", U"哑巴", U"哈欠", U"哆嗦", U"咳嗽", U"和尚", U"告诉", U"告示", U"含糊", U"吓唬",
        U"后头", U"名字", U"名堂", U"合同", U"吆喝", U"叫唤", U"口袋", U"厚道", U"厉害", U"千斤", U"包袱", U"包涵", U"匀称",
        U"勤快", U"动静", U"动弹", U"功夫", U"力气", U"前头", U"刺猬", U"刺激", U"别扭", U"利落", U"利索", U"利害", U"分析",
        U"出息", U"凑合", U"凉快", U"冷战", U"冤枉", U"冒失", U"养活", U"关系", U"先生", U"兄弟", U"便宜", U"使唤", U"佩服",
        U"作坊", U"体面", U"位置", U"似的", U"伙计", U"休息", U"什么", U"人家", U"亲戚", U"亲家", U"交情", U"云彩", U"事情",
        U"买卖", U"主意", U"丫头", U"丧气", U"两口", U"东西", U"东家", U"世故", U"不由", U"下水", U"下巴", U"上头", U"上司",
        U"丈夫", U"丈人", U"一辈", U"那个", U"菩萨", U"父亲", U"母亲", U"咕噜", U"邋遢", U"费用", U"冤家", U"甜头", U"介绍",
        U"荒唐", U"大人", U"泥鳅", U"幸福", U"熟悉", U"计划", U"扑腾", U"蜡烛", U"姥爷", U"照顾", U"喉咙", U"吉他", U"弄堂",
        U"蚂蚱", U"凤凰", U"拖沓", U"寒碜", U"糟蹋", U"倒腾", U"报复", U"逻辑", U"盘缠", U"喽啰", U"牢骚", U"咖喱", U"扫把",
        U"惦记"};
    return std::unordered_set<std::u32string>(std::begin(words), std::end(words));
  }();
  return s;
}

const std::unordered_set<std::u32string>& mustNotNeural() {
  static const std::unordered_set<std::u32string> s = {
      U"男子", U"女子", U"分子", U"原子", U"量子", U"莲子", U"石子", U"瓜子", U"电子", U"人人", U"虎虎", U"幺幺", U"干嘛", U"学子",
      U"哈哈", U"数数", U"袅袅", U"局地", U"以下", U"娃哈哈", U"花花草草", U"留得", U"耕地", U"想想", U"熙熙", U"攘攘", U"卵子",
      U"死死", U"冉冉", U"恳恳", U"佼佼", U"吵吵", U"打打", U"考考", U"整整", U"莘莘", U"落地", U"算子", U"家家户户", U"青青"};
  return s;
}

const std::unordered_set<std::u32string>& mustErhua() {
  static const std::unordered_set<std::u32string> s = {U"小院儿", U"胡同儿", U"范儿", U"老汉儿", U"撒欢儿", U"寻老礼儿",
                                                       U"妥妥儿", U"媳妇儿"};
  return s;
}

const std::unordered_set<std::u32string>& notErhua() {
  static const std::unordered_set<std::u32string> s = {
      U"虐儿", U"为儿", U"护儿", U"瞒儿", U"救儿", U"替儿", U"有儿", U"一儿", U"我儿", U"俺儿", U"妻儿", U"拐儿", U"聋儿",
      U"乞儿", U"患儿", U"幼儿", U"孤儿", U"婴儿", U"婴幼儿", U"连体儿", U"脑瘫儿", U"流浪儿", U"体弱儿", U"混血儿", U"蜜雪儿",
      U"舫儿", U"祖儿", U"美儿", U"应采儿", U"可儿", U"侄儿", U"孙儿", U"侄孙儿", U"女儿", U"男儿", U"红孩儿", U"花儿", U"虫儿",
      U"马儿", U"鸟儿", U"猪儿", U"猫儿", U"狗儿", U"少儿"};
  return s;
}

/// misaki's ZH_MAP: initials, finals, punctuation, tones and erhua's R.
const std::unordered_map<std::string, std::string>& zhMap() {
  static const std::unordered_map<std::string, std::string> m = [] {
    std::unordered_map<std::string, std::string> r = {
        {"b", "ㄅ"},   {"p", "ㄆ"},   {"m", "ㄇ"},   {"f", "ㄈ"},   {"d", "ㄉ"},   {"t", "ㄊ"},    {"n", "ㄋ"},   {"l", "ㄌ"},
        {"g", "ㄍ"},   {"k", "ㄎ"},   {"h", "ㄏ"},   {"j", "ㄐ"},   {"q", "ㄑ"},   {"x", "ㄒ"},    {"zh", "ㄓ"},  {"ch", "ㄔ"},
        {"sh", "ㄕ"},  {"r", "ㄖ"},   {"z", "ㄗ"},   {"c", "ㄘ"},   {"s", "ㄙ"},   {"a", "ㄚ"},    {"o", "ㄛ"},   {"e", "ㄜ"},
        {"ie", "ㄝ"},  {"ai", "ㄞ"},  {"ei", "ㄟ"},  {"ao", "ㄠ"},  {"ou", "ㄡ"},  {"an", "ㄢ"},   {"en", "ㄣ"},  {"ang", "ㄤ"},
        {"eng", "ㄥ"}, {"er", "ㄦ"},  {"i", "ㄧ"},   {"u", "ㄨ"},   {"v", "ㄩ"},   {"ii", "ㄭ"},   {"iii", "十"}, {"ve", "月"},
        {"ia", "压"},  {"ian", "言"}, {"iang", "阳"}, {"iao", "要"}, {"in", "阴"},  {"ing", "应"},  {"iong", "用"}, {"iou", "又"},
        {"ong", "中"}, {"ua", "穵"},  {"uai", "外"}, {"uan", "万"}, {"uang", "王"}, {"uei", "为"},  {"uen", "文"}, {"ueng", "瓮"},
        {"uo", "我"},  {"van", "元"}, {"vn", "云"}};
    for (const char* p : {";", ":", ",", ".", "!", "?", "/", "—", "…", "\"", "(", ")", "“", "”", " ", "1", "2", "3", "4",
                          "5", "R"})
      r[p] = p;
    return r;
  }();
  return m;
}

const char kUnk[] = "❓";

struct Seg {
  std::u32string word;
  std::string pos;
  std::vector<std::string> ini, fin;  // per character (Mandarin words)
};

bool xEng(const std::string& pos) { return pos == "x" || pos == "eng"; }
bool all3(const std::vector<std::string>& f) {
  return std::all_of(f.begin(), f.end(), [](const std::string& v) { return !v.empty() && v.back() == '3'; });
}
bool redup(const std::u32string& w) { return w.size() == 2 && w[0] == w[1]; }
void tone(std::string& f, char t) {
  if (!f.empty()) f.back() = t;
}

}  // namespace

// ------------------------------------------------------------------ lexicon --

KokoroFrontend::KokoroFrontend(const std::string& lexicon_zh) {
  std::ifstream f(lexicon_zh);
  if (!f) throw Error(-1, "RCDL KokoroFrontend: cannot open " + lexicon_zh);
  std::string line;
  double total = 0;
  while (std::getline(f, line)) {
    const auto t1 = line.find('\t'), t2 = line.find('\t', t1 + 1), t3 = line.find('\t', t2 + 1);
    if (t1 == std::string::npos || t2 == std::string::npos || t3 == std::string::npos) continue;
    const std::u32string w = toU32(line.substr(0, t1));
    const int freq = std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str());
    index_.emplace(w, static_cast<int>(words_.size()));
    words_.push_back(w);
    freq_.push_back(freq);
    tag_.push_back(line.substr(t2 + 1, t3 - t2 - 1));
    py_.push_back(line.substr(t3 + 1));
    total += freq;
    max_len_ = std::max(max_len_, static_cast<int>(w.size()));
  }
  if (words_.empty()) throw Error(-1, "RCDL KokoroFrontend: no words in " + lexicon_zh);
  log_total_ = std::log(total);
}

int KokoroFrontend::lexiconSize() const noexcept { return static_cast<int>(words_.size()); }

namespace {

/// The lexicon's view the steps below need.
struct Lex {
  const std::unordered_map<std::u32string, int>& index;
  const std::vector<int>& freq;
  const std::vector<std::string>& tag;
  const std::vector<std::string>& py;
  double log_total;
  int max_len;

  int find(const std::u32string& w) const {
    const auto it = index.find(w);
    return it == index.end() ? -1 : it->second;
  }
  bool word(const std::u32string& w) const {  // a dictionary word (jieba's FREQ with a count)
    const int i = find(w);
    return i >= 0 && freq[static_cast<std::size_t>(i)] > 0;
  }
  /// jieba's route over the dictionary: each position the end that
  /// maximises log P(word) + the rest, ties to the longer.
  std::vector<std::u32string> cut(const std::u32string& s) const {
    const int n = static_cast<int>(s.size());
    std::vector<double> score(static_cast<std::size_t>(n + 1), 0.0);
    std::vector<int> next(static_cast<std::size_t>(n + 1), n);
    for (int i = n - 1; i >= 0; --i) {
      bool any = false;
      double best = 0;
      int bj = i + 1;
      for (int j = i + 1; j <= std::min(n, i + max_len); ++j) {
        const int k = find(s.substr(static_cast<std::size_t>(i), static_cast<std::size_t>(j - i)));
        if (k < 0 || freq[static_cast<std::size_t>(k)] <= 0) continue;
        const double v = std::log(static_cast<double>(freq[static_cast<std::size_t>(k)])) - log_total +
                         score[static_cast<std::size_t>(j)];
        if (!any || v >= best) best = v, bj = j, any = true;
      }
      if (!any) best = std::log(1.0) - log_total + score[static_cast<std::size_t>(i + 1)], bj = i + 1;
      score[static_cast<std::size_t>(i)] = best;
      next[static_cast<std::size_t>(i)] = bj;
    }
    std::vector<std::u32string> out;
    for (int i = 0; i < n; i = next[static_cast<std::size_t>(i)])
      out.push_back(s.substr(static_cast<std::size_t>(i), static_cast<std::size_t>(next[static_cast<std::size_t>(i)] - i)));
    return out;
  }
  /// A word's initials and finals: its own entry, else its characters'.
  void pinyin(const std::u32string& w, std::vector<std::string>& ini, std::vector<std::string>& fin) const {
    ini.clear();
    fin.clear();
    const int k = find(w);
    if (k >= 0) {
      std::istringstream ss(py[static_cast<std::size_t>(k)]);
      for (std::string p; ss >> p;) {
        const auto c = p.find(':');
        const std::string a = p.substr(0, c);
        ini.push_back(a == "-" ? "" : a);
        fin.push_back(p.substr(c + 1));
      }
      if (ini.size() == w.size()) return;
      ini.clear();
      fin.clear();
    }
    for (char32_t c : w) {
      std::vector<std::string> i1, f1;
      const int kc = find(std::u32string(1, c));
      if (kc >= 0 && w.size() > 1) {
        pinyin(std::u32string(1, c), i1, f1);
      }
      if (i1.size() == 1) {
        ini.push_back(i1[0]);
        fin.push_back(f1[0]);
      } else {
        ini.push_back("");
        fin.push_back("");
      }
    }
  }
  /// ToneSandhi._split_word: the shortest of jieba's search words of w (its
  /// cut, and the dictionary's 2- and 3-character words inside each piece
  /// of the cut) and the rest.
  std::pair<std::u32string, std::u32string> split(const std::u32string& w) const {
    std::vector<std::u32string> cands;
    for (const std::u32string& p : cut(w)) {
      if (p.size() > 2)
        for (std::size_t i = 0; i + 2 <= p.size(); ++i)
          if (word(p.substr(i, 2))) cands.push_back(p.substr(i, 2));
      if (p.size() > 3)
        for (std::size_t i = 0; i + 3 <= p.size(); ++i)
          if (word(p.substr(i, 3))) cands.push_back(p.substr(i, 3));
      cands.push_back(p);
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const std::u32string& a, const std::u32string& b) { return a.size() < b.size(); });
    const std::u32string& first = cands.front();
    if (w.find(first) == 0) return {first, w.substr(first.size())};
    return {w.substr(0, w.size() - first.size()), first};
  }
};

std::vector<Seg> mergeBu(const std::vector<Seg>& seg) {
  std::vector<Seg> out;
  for (std::size_t i = 0; i < seg.size(); ++i) {
    Seg s = seg[i];
    if (!xEng(s.pos) && i > 0 && seg[i - 1].word == kBu) {
      s.word = kBu + s.word;
      s.ini.insert(s.ini.begin(), seg[i - 1].ini.begin(), seg[i - 1].ini.end());
      s.fin.insert(s.fin.begin(), seg[i - 1].fin.begin(), seg[i - 1].fin.end());
    }
    const bool last = i + 1 >= seg.size();
    if (s.word != kBu || last || xEng(seg[i + 1].pos)) out.push_back(s);
  }
  return out;
}

void append(Seg& a, const Seg& b) {
  a.word += b.word;
  a.ini.insert(a.ini.end(), b.ini.begin(), b.ini.end());
  a.fin.insert(a.fin.end(), b.fin.begin(), b.fin.end());
}

std::vector<Seg> mergeYi(const std::vector<Seg>& seg) {
  std::vector<Seg> a;
  bool skip = false;
  for (std::size_t i = 0; i < seg.size(); ++i) {
    if (skip) {
      skip = false;
      continue;
    }
    if (i >= 1 && seg[i].word == kYi && i + 1 < seg.size() && seg[i - 1].word == seg[i + 1].word &&
        seg[i - 1].pos == "v" && !xEng(seg[i + 1].pos)) {
      append(a.back(), seg[i]);
      append(a.back(), seg[i + 1]);
      skip = true;
    } else {
      a.push_back(seg[i]);
    }
  }
  std::vector<Seg> b;
  for (const Seg& s : a) {
    if (!b.empty() && b.back().word == kYi && !xEng(s.pos))
      append(b.back(), s);
    else
      b.push_back(s);
  }
  return b;
}

std::vector<Seg> mergeReduplication(const std::vector<Seg>& seg) {
  std::vector<Seg> out;
  for (const Seg& s : seg) {
    if (!out.empty() && s.word == out.back().word && !xEng(s.pos))
      append(out.back(), s);
    else
      out.push_back(s);
  }
  return out;
}

std::vector<std::string> finalsOf(const Seg& s) { return xEng(s.pos) ? std::vector<std::string>{"0"} : s.fin; }

std::vector<Seg> mergeThree(const std::vector<Seg>& seg, bool second) {
  std::vector<Seg> out;
  std::vector<bool> merged(seg.size(), false);
  for (std::size_t i = 0; i < seg.size(); ++i) {
    bool cond = false;
    if (!xEng(seg[i].pos) && i >= 1 && !merged[i - 1]) {
      const std::vector<std::string> a = finalsOf(seg[i - 1]), b = finalsOf(seg[i]);
      if (!a.empty() && !b.empty())
        cond = second ? (a.back().back() == '3' && b.front().back() == '3') : (all3(a) && all3(b));
    }
    if (cond && !redup(seg[i - 1].word) && seg[i - 1].word.size() + seg[i].word.size() <= 3) {
      append(out.back(), seg[i]);
      merged[i] = true;
    } else {
      out.push_back(seg[i]);
    }
  }
  return out;
}

std::vector<Seg> mergeEr(const std::vector<Seg>& seg) {
  std::vector<Seg> out;
  for (std::size_t i = 0; i < seg.size(); ++i) {
    if (i >= 1 && seg[i].word == U"儿" && !xEng(out.back().pos))
      append(out.back(), seg[i]);
    else
      out.push_back(seg[i]);
  }
  return out;
}

void buSandhi(const std::u32string& w, std::vector<std::string>& f) {
  if (w.size() == 3 && w[1] == kBu[0]) {
    tone(f[1], '5');
  } else {
    for (std::size_t i = 0; i < w.size(); ++i)
      if (w[i] == kBu[0] && i + 1 < w.size() && !f[i + 1].empty() && f[i + 1].back() == '4') tone(f[i], '2');
  }
}

void yiSandhi(const std::u32string& w, std::vector<std::string>& f) {
  if (w.find(kYi[0]) != std::u32string::npos &&
      std::all_of(w.begin(), w.end(), [](char32_t c) { return c == kYi[0] || isNumeric(c); }))
    return;
  if (w.size() == 3 && w[1] == kYi[0] && w[0] == w[2]) {
    tone(f[1], '5');
  } else if (w.rfind(U"第一", 0) == 0) {
    tone(f[1], '1');
  } else {
    for (std::size_t i = 0; i < w.size(); ++i)
      if (w[i] == kYi[0] && i + 1 < w.size()) {
        const char t = f[i + 1].empty() ? '\0' : f[i + 1].back();
        if (t == '4' || t == '5')
          tone(f[i], '2');
        else if (kSandhiPunc.find(w[i + 1]) == std::u32string::npos)
          tone(f[i], '4');
      }
  }
}

bool neuralWord(const std::u32string& w) {
  return mustNeural().count(w) || (w.size() >= 2 && mustNeural().count(w.substr(w.size() - 2)));
}

void neuralSandhi(const Lex& lex, const std::u32string& w, const std::string& pos, std::vector<std::string>& f) {
  if (mustNotNeural().count(w)) return;
  const char p0 = pos.empty() ? '\0' : pos[0];
  for (std::size_t j = 1; j < w.size(); ++j)
    if (w[j] == w[j - 1] && (p0 == 'n' || p0 == 'v' || p0 == 'a')) tone(f[j], '5');
  const std::size_t ge = w.find(U'个');
  const std::u32string modal = U"吧呢啊呐噻嘛吖嗨呐哦哒滴哩哟喽啰耶喔诶";
  auto isIn = [](char32_t c, const char32_t* s) { return std::u32string(s).find(c) != std::u32string::npos; };
  const std::size_t n = w.size();
  if (n >= 1 && modal.find(w.back()) != std::u32string::npos) {
    tone(f.back(), '5');
  } else if (n >= 1 && isIn(w.back(), U"的地得")) {
    tone(f.back(), '5');
  } else if (n == 1 && isIn(w[0], U"了着过") && (pos == "ul" || pos == "uz" || pos == "ug")) {
    tone(f.back(), '5');
  } else if (n > 1 && isIn(w.back(), U"们子") && (pos == "r" || pos == "n")) {
    tone(f.back(), '5');
  } else if (n > 1 && isIn(w.back(), U"上下") && (pos == "s" || pos == "l" || pos == "f")) {
    tone(f.back(), '5');
  } else if (n > 1 && isIn(w.back(), U"来去") && isIn(w[n - 2], U"上下进出回过起开")) {
    tone(f.back(), '5');
  } else if ((ge != std::u32string::npos && ge >= 1 && (isNumeric(w[ge - 1]) || isIn(w[ge - 1], U"几有两半多各整每做是"))) ||
             w == U"个") {
    tone(f[ge], '5');
  } else if (neuralWord(w)) {
    tone(f.back(), '5');
  }
  const auto parts = lex.split(w);
  const std::size_t a = parts.first.size();
  if (neuralWord(parts.first) && a >= 1) tone(f[a - 1], '5');
  if (neuralWord(parts.second) && f.size() > a) tone(f.back(), '5');
}

void threeSandhi(const Lex& lex, const std::u32string& w, std::vector<std::string>& f) {
  if (w.size() == 2 && all3(f)) {
    tone(f[0], '2');
  } else if (w.size() == 3) {
    const auto parts = lex.split(w);
    if (all3(f)) {
      if (parts.first.size() == 2) {
        tone(f[0], '2');
        tone(f[1], '2');
      } else if (parts.first.size() == 1) {
        tone(f[1], '2');
      }
    } else {
      const std::size_t a = parts.first.size();
      std::vector<std::string> l(f.begin(), f.begin() + static_cast<std::ptrdiff_t>(a)), r(f.begin() + static_cast<std::ptrdiff_t>(a), f.end());
      for (int i = 0; i < 2; ++i) {
        std::vector<std::string>& sub = i == 0 ? l : r;
        if (all3(sub) && sub.size() == 2)
          tone(sub[0], '2');
        else if (i == 1 && !all3(sub) && !sub.empty() && sub[0].back() == '3' && !l.empty() && l.back().back() == '3')
          tone(l.back(), '2');
      }
      f = l;
      f.insert(f.end(), r.begin(), r.end());
    }
  } else if (w.size() == 4) {
    for (std::size_t k = 0; k < 4; k += 2)
      if (f[k].back() == '3' && f[k + 1].back() == '3') tone(f[k], '2');
  }
}

/// ZHFrontend._merge_erhua.
void erhua(const std::u32string& w, const std::string& pos, std::vector<std::string>& ini, std::vector<std::string>& fin) {
  for (std::size_t i = 0; i < fin.size(); ++i)
    if (i + 1 == fin.size() && i < w.size() && w[i] == U'儿' && fin[i] == "er1") fin[i] = "er2";
  if (!mustErhua().count(w) && (notErhua().count(w) || pos == "a" || pos == "j" || pos == "nr")) return;
  if (fin.size() != w.size()) return;
  std::vector<std::string> ni, nf;
  for (std::size_t i = 0; i < fin.size(); ++i) {
    const std::u32string tail = w.size() >= 2 ? w.substr(w.size() - 2) : w;
    if (i + 1 == fin.size() && w[i] == U'儿' && (fin[i] == "er2" || fin[i] == "er5") && !notErhua().count(tail) && !nf.empty()) {
      std::string& p = nf.back();
      p = p.substr(0, p.size() - 1) + "R" + p.back();
    } else {
      ni.push_back(ini[i]);
      nf.push_back(fin[i]);
    }
  }
  ini = ni;
  fin = nf;
}

std::string symbols(const std::vector<std::string>& ini, const std::vector<std::string>& fin) {
  std::vector<std::string> phones;
  for (std::size_t i = 0; i < ini.size(); ++i) {
    if (!ini[i].empty()) phones.push_back(ini[i]);
    const std::string& v = fin[i];
    if (!v.empty() && (!(toU32(v).size() == 1 && kPunc.find(toU32(v)[0]) != std::u32string::npos) || v != ini[i]))
      phones.push_back(v);
  }
  std::string j;
  for (std::size_t i = 0; i < phones.size(); ++i) j += (i ? "_" : "") + phones[i];
  auto replaceAll = [](std::string s, const std::string& a, const std::string& b) {
    for (std::size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
    return s;
  };
  j = replaceAll(j, "_eR", "_er");
  j = replaceAll(j, "R", "_R");
  std::string k;
  for (char c : j) {
    if (c >= '0' && c <= '9') k += '_';
    k += c;
  }
  std::string out;
  std::size_t s = 0;
  for (std::size_t e = 0; e <= k.size(); ++e) {
    if (e < k.size() && k[e] != '_') continue;
    const std::string p = k.substr(s, e - s);
    const auto it = zhMap().find(p);
    out += it == zhMap().end() ? kUnk : it->second;
    s = e + 1;
  }
  return out;
}

std::string replace(std::string s, const std::string& a, const std::string& b) {
  for (std::size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
  return s;
}

/// ZHG2P.map_punctuation.
std::string mapPunctuation(std::string t) {
  const std::pair<const char*, const char*> m[] = {{"、", ", "}, {"，", ", "}, {"。", ". "}, {"．", ". "}, {"！", "! "},
                                                   {"：", ": "}, {"；", "; "}, {"？", "? "}, {"«", " “"},  {"»", "” "},
                                                   {"《", " “"}, {"》", "” "}, {"「", " “"}, {"」", "” "}, {"【", " “"},
                                                   {"】", "” "}, {"（", " ("}, {"）", ") "}};
  for (const auto& p : m) t = replace(t, p.first, p.second);
  const auto a = t.find_first_not_of(" \t\n\r"), b = t.find_last_not_of(" \t\n\r");
  return a == std::string::npos ? std::string() : t.substr(a, b - a + 1);
}

}  // namespace

std::string KokoroFrontend::mandarin(const std::u32string& text) const {
  const Lex lex{index_, freq_, tag_, py_, log_total_, max_len_};
  // jieba.posseg without its HMM: dictionary words over runs of Chinese
  // characters, the dictionary's tags; anything else a character, "x"
  std::vector<Seg> seg;
  for (std::size_t i = 0; i < text.size();) {
    if (isHan(text[i])) {
      std::size_t j = i;
      while (j < text.size() && isHan(text[j])) ++j;
      for (const std::u32string& w : lex.cut(text.substr(i, j - i))) {
        Seg s;
        s.word = w;
        const int k = lex.find(w);
        s.pos = k >= 0 && freq_[static_cast<std::size_t>(k)] > 0 ? tag_[static_cast<std::size_t>(k)] : "x";
        lex.pinyin(w, s.ini, s.fin);
        seg.push_back(s);
      }
      i = j;
    } else {
      Seg s;
      s.word = std::u32string(1, text[i]);
      s.pos = "x";
      seg.push_back(s);
      ++i;
    }
  }
  seg = mergeBu(seg);
  seg = mergeYi(seg);
  seg = mergeReduplication(seg);
  seg = mergeThree(seg, false);
  seg = mergeThree(seg, true);
  seg = mergeEr(seg);

  struct Tok {
    std::string ph;
    bool has = false;
    std::string tag;
    std::string ws;
  };
  std::vector<Tok> toks;
  for (Seg& s : seg) {
    std::string pos = s.pos;
    const bool han = !s.word.empty() && std::all_of(s.word.begin(), s.word.end(), isHan);
    if (pos == "x" && han)
      pos = "X";
    else if (pos != "x" && inPunc(s.word))
      pos = "x";
    if (xEng(pos)) {
      const bool space = !s.word.empty() && std::all_of(s.word.begin(), s.word.end(), isSpace);
      if (!space) {
        Tok t;
        t.tag = pos;
        if (pos == "x" && inPunc(s.word)) t.ph = toU8(s.word), t.has = true;
        toks.push_back(t);
      } else if (!toks.empty()) {
        toks.back().ws += toU8(s.word);
      }
      continue;
    } else if (!toks.empty() && !xEng(toks.back().tag) && toks.back().ws.empty()) {
      toks.back().ws = "/";
    }
    std::vector<std::string> ini = s.ini, fin = s.fin;
    if (fin.size() != s.word.size() || std::any_of(fin.begin(), fin.end(), [](const std::string& v) { return v.empty(); })) {
      Tok t;
      t.tag = pos;
      toks.push_back(t);  // (a character the lexicon lacks: the unknown symbol, as misaki's)
      continue;
    }
    buSandhi(s.word, fin);
    yiSandhi(s.word, fin);
    neuralSandhi(lex, s.word, pos, fin);
    threeSandhi(lex, s.word, fin);
    erhua(s.word, pos, ini, fin);
    Tok t;
    t.tag = pos;
    t.ph = symbols(ini, fin);
    t.has = true;
    toks.push_back(t);
  }
  std::string out;
  for (const Tok& t : toks) out += (t.has ? t.ph : kUnk) + t.ws;
  return out;
}

std::string KokoroFrontend::phonemes(const std::string& text) const {
  // cn2an's an2cn: the digits read out (MatchaFrontend's reading, the same
  // rules), the punctuation folded, then the Latin runs apart from the rest
  const std::string t = mapPunctuation(MatchaFrontend::readNumbers(text));
  static const std::regex parts("([A-Za-z '-]*[A-Za-z][A-Za-z '-]*)|([^A-Za-z]+)");
  std::string out;
  for (std::sregex_iterator it(t.begin(), t.end(), parts), end; it != end; ++it) {
    std::string en = (*it)[1].str(), zh = (*it)[2].str();
    auto trim = [](std::string s) {
      const auto a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
      return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    en = trim(en);
    zh = trim(zh);
    std::string seg;
    if (!zh.empty())
      seg = mandarin(toU32(zh));
    else
      seg = kUnk;  // (Latin: misaki's Mandarin pipeline has no English reader)
    out += (out.empty() ? "" : " ") + seg;
  }
  return out;
}

std::vector<std::string> KokoroFrontend::chunks(const std::string& text, int max_symbols) const {
  // sentences first (KPipeline cuts at . ! ?), each read on its own
  std::vector<std::string> sent;
  std::string cur;
  const std::u32string u = toU32(text);
  const std::u32string ends = U"。！？.!?；;\n";
  for (char32_t c : u) {
    cur += toU8(std::u32string(1, c));
    if (ends.find(c) != std::u32string::npos) {
      sent.push_back(cur);
      cur.clear();
    }
  }
  if (!cur.empty()) sent.push_back(cur);
  std::vector<std::string> out;
  for (const std::string& s : sent) {
    std::string ph = phonemes(s);
    std::u32string p = toU32(ph);
    while (static_cast<int>(p.size()) > max_symbols) {
      // past the build: cut at the last comma (else word, else anywhere) that fits
      std::size_t at = std::u32string::npos;
      for (const char32_t* sep : {U",", U"/", U" "}) {
        const std::size_t k = p.rfind(sep, static_cast<std::size_t>(max_symbols) - 1);
        if (k != std::u32string::npos && k > 0) {
          at = k + 1;
          break;
        }
      }
      if (at == std::u32string::npos) at = static_cast<std::size_t>(max_symbols);
      out.push_back(toU8(p.substr(0, at)));
      p = p.substr(at);
    }
    std::u32string trimmed = p;
    while (!trimmed.empty() && trimmed.back() == U' ') trimmed.pop_back();
    if (!trimmed.empty()) out.push_back(toU8(trimmed));
  }
  return out;
}

}  // namespace rcdl
