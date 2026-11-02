/**
 * @file textpost.cpp
 * @brief Term dictionary: alias pass, katakana fuzzy correction, hotwords.
 *
 * Mirrors python/asr_sherpa_lfm/textpost.py exactly (tests compare them).
 */
#include "asr_sherpa_lfm/textpost.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace asr_sherpa_lfm {

std::u32string Utf8ToU32(const std::string& s) {
  std::u32string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    char32_t cp = 0;
    int n = 1;
    if (c < 0x80) cp = c;
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else { cp = c & 0x07; n = 4; }
    for (int k = 1; k < n && i + k < s.size(); ++k)
      cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += n;
  }
  return out;
}

std::string U32ToUtf8(const std::u32string& u) {
  std::string out;
  for (char32_t c : u) {
    if (c < 0x80) {
      out.push_back(static_cast<char>(c));
    } else if (c < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (c >> 6)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (c >> 12)));
      out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (c >> 18)));
      out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
  }
  return out;
}

namespace {

constexpr size_t kFuzzyMinLen = 4;

bool IsAsciiAlnum(char32_t c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
/* python _KATAKANA: [゠-ヿー] */
bool IsKatakanaBlock(char32_t c) { return c >= 0x30A0 && c <= 0x30FF; }
/* python _KATAKANA_RUN: [ァ-ヺー] */
bool IsKatakanaRunChar(char32_t c) { return (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC; }
bool AllOf(const std::u32string& s, bool (*pred)(char32_t)) {
  if (s.empty()) return false;
  for (char32_t c : s)
    if (!pred(c)) return false;
  return true;
}
/* python str.isspace subset relevant to dictionary terms. */
bool IsSpace(char32_t c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C ||
         c == 0x3000 || c == 0xA0;
}
std::u32string ToKatakana(const std::u32string& s) {
  std::u32string out = s;
  for (char32_t& c : out)
    if (c >= 0x3041 && c <= 0x3096) c += 0x60;
  return out;
}
std::u32string Strip(const std::u32string& s) {
  size_t a = 0, b = s.size();
  while (a < b && IsSpace(s[a])) ++a;
  while (b > a && IsSpace(s[b - 1])) --b;
  return s.substr(a, b - a);
}
int32_t FuzzyLimit(size_t n) { return n < 8 ? 1 : 2; }

/* ---- minimal JSON reader (objects, arrays, strings; others skipped) ---- */
struct JsonValue {
  enum Kind { kNull, kBool, kNumber, kString, kArray, kObject } kind = kNull;
  std::string str;
  std::vector<JsonValue> items;
  std::vector<std::pair<std::string, JsonValue>> members;
  const JsonValue* Get(const std::string& k) const {
    for (const auto& m : members)
      if (m.first == k) return &m.second;
    return nullptr;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& s) : s_(s) {}
  bool Parse(JsonValue* v, std::string* err) {
    if (!Value(v)) {
      *err = "invalid JSON at byte " + std::to_string(pos_);
      return false;
    }
    Ws();
    if (pos_ != s_.size()) {
      *err = "trailing data at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;
  int depth_ = 0;
  void Ws() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
      ++pos_;
  }
  bool Lit(const char* w) {
    const size_t n = std::char_traits<char>::length(w);
    if (s_.compare(pos_, n, w) != 0) return false;
    pos_ += n;
    return true;
  }
  static void PutUtf8(uint32_t cp, std::string* out) { *out += U32ToUtf8(std::u32string(1, cp)); }
  bool Hex4(uint32_t* v) {
    if (pos_ + 4 > s_.size()) return false;
    *v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      *v <<= 4;
      if (c >= '0' && c <= '9') *v |= c - '0';
      else if (c >= 'a' && c <= 'f') *v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') *v |= c - 'A' + 10;
      else return false;
    }
    return true;
  }
  bool String(std::string* out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    ++pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) return false;
      const char e = s_[pos_++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!Hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && s_.compare(pos_, 2, "\\u") == 0) {
            pos_ += 2;
            uint32_t lo = 0;
            if (!Hex4(&lo)) return false;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          PutUtf8(cp, out);
          break;
        }
        default: return false;
      }
    }
    return false;
  }
  bool Value(JsonValue* v) {
    if (++depth_ > 64) return false;
    Ws();
    bool ok = false;
    if (pos_ >= s_.size()) {
      ok = false;
    } else if (s_[pos_] == '"') {
      v->kind = JsonValue::kString;
      ok = String(&v->str);
    } else if (s_[pos_] == '[') {
      v->kind = JsonValue::kArray;
      ++pos_;
      Ws();
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        ok = true;
      } else {
        while (true) {
          v->items.emplace_back();
          if (!Value(&v->items.back())) break;
          Ws();
          if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
          if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; ok = true; }
          break;
        }
      }
    } else if (s_[pos_] == '{') {
      v->kind = JsonValue::kObject;
      ++pos_;
      Ws();
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        ok = true;
      } else {
        while (true) {
          Ws();
          std::string key;
          if (!String(&key)) break;
          Ws();
          if (pos_ >= s_.size() || s_[pos_] != ':') break;
          ++pos_;
          JsonValue val;
          if (!Value(&val)) break;
          v->members.emplace_back(std::move(key), std::move(val));
          Ws();
          if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
          if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; ok = true; }
          break;
        }
      }
    } else if (Lit("true") || Lit("false")) {
      v->kind = JsonValue::kBool;
      ok = true;
    } else if (Lit("null")) {
      v->kind = JsonValue::kNull;
      ok = true;
    } else {
      const size_t p0 = pos_;
      while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '-' ||
                                  s_[pos_] == '+' || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E'))
        ++pos_;
      v->kind = JsonValue::kNumber;
      ok = pos_ > p0;
    }
    --depth_;
    return ok;
  }
};

}  // namespace

int32_t EditDistance(const std::u32string& a, const std::u32string& b, int32_t limit) {
  const int32_t la = static_cast<int32_t>(a.size()), lb = static_cast<int32_t>(b.size());
  if (std::abs(la - lb) > limit) return limit + 1;
  std::vector<int32_t> prev(lb + 1), cur(lb + 1);
  for (int32_t j = 0; j <= lb; ++j) prev[j] = j;
  for (int32_t i = 1; i <= la; ++i) {
    cur[0] = i;
    int32_t best = i;
    for (int32_t j = 1; j <= lb; ++j) {
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1] ? 1 : 0)});
      best = std::min(best, cur[j]);
    }
    if (best > limit) return limit + 1;
    std::swap(prev, cur);
  }
  return prev[lb];
}

std::unordered_set<char32_t> LoadTokenChars(const std::string& tokens_path) {
  std::unordered_set<char32_t> out;
  std::ifstream in(tokens_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    const size_t sp = line.find_last_of(" \t");
    if (sp == std::string::npos || sp == 0) continue;
    size_t e = sp;
    while (e > 0 && (line[e - 1] == ' ' || line[e - 1] == '\t')) --e;
    const std::u32string sym = Utf8ToU32(line.substr(0, e));
    if (sym.size() == 1) out.insert(sym[0]);
  }
  return out;
}

bool TermDictionaryNative::Load(const std::string& json_path, std::string* error) {
  std::ifstream in(json_path, std::ios::binary);
  if (!in) {
    *error = json_path + ": cannot open";
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string body = ss.str();
  if (body.size() >= 3 && static_cast<unsigned char>(body[0]) == 0xEF) body = body.substr(3); /* BOM */
  if (!LoadFromString(body, error)) {
    *error = json_path + ": " + *error;
    return false;
  }
  return true;
}

bool TermDictionaryNative::LoadFromString(const std::string& json, std::string* error) {
  loaded_ = false;
  terms_.clear();
  aliases_.clear();
  fuzzy_.clear();
  targets_.clear();
  JsonValue root;
  if (!JsonReader(json).Parse(&root, error)) return false;
  if (root.kind != JsonValue::kArray) {
    *error = "top level must be a list";
    return false;
  }
  std::vector<std::pair<std::u32string, std::u32string>> mapping; /* insertion order, last wins */
  for (size_t i = 0; i < root.items.size(); ++i) {
    const JsonValue& e = root.items[i];
    const JsonValue* term_v = e.kind == JsonValue::kObject ? e.Get("term") : nullptr;
    if (!term_v || term_v->kind != JsonValue::kString) {
      *error = "[" + std::to_string(i) + "]: needs a string 'term'";
      return false;
    }
    const JsonValue* al = e.Get("aliases");
    if (al && al->kind != JsonValue::kArray) {
      *error = "[" + std::to_string(i) + "]: 'aliases' must be a list";
      return false;
    }
    const JsonValue* rd = e.Get("reading");
    if (rd && rd->kind != JsonValue::kString && rd->kind != JsonValue::kNull) {
      *error = "[" + std::to_string(i) + "]: 'reading' must be a string";
      return false;
    }
    const std::u32string term = Strip(Utf8ToU32(term_v->str));
    if (term.empty()) continue;
    if (std::find(terms_.begin(), terms_.end(), term) == terms_.end()) terms_.push_back(term);
    if (al) {
      for (const auto& a : al->items) {
        if (a.kind != JsonValue::kString || a.str.empty()) continue;
        const std::u32string alias = Utf8ToU32(a.str);
        if (alias == term) continue;
        auto it = std::find_if(mapping.begin(), mapping.end(),
                               [&](const auto& m) { return m.first == alias; });
        if (it == mapping.end()) mapping.emplace_back(alias, term);
        else it->second = term;
      }
    }
    const std::u32string reading =
        ToKatakana(rd && rd->kind == JsonValue::kString ? Utf8ToU32(rd->str) : std::u32string());
    for (const std::u32string* key : {&term, &reading}) {
      if (key->size() < kFuzzyMinLen || !AllOf(*key, IsKatakanaBlock)) continue;
      auto it = std::find_if(fuzzy_.begin(), fuzzy_.end(), [&](const auto& f) { return f.first == *key; });
      if (it == fuzzy_.end()) fuzzy_.emplace_back(*key, term);
    }
  }
  aliases_ = mapping;
  std::stable_sort(aliases_.begin(), aliases_.end(),
                   [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  targets_ = terms_;
  for (const auto& m : mapping) targets_.push_back(m.second);
  loaded_ = true;
  return true;
}

std::u32string TermDictionaryNative::FuzzyRun(const std::u32string& run) const {
  if (run.size() < kFuzzyMinLen || std::find(targets_.begin(), targets_.end(), run) != targets_.end())
    return run;
  const std::u32string* best = nullptr;
  int32_t best_d = 99;
  bool tie = false;
  for (const auto& f : fuzzy_) {
    const int32_t lim = FuzzyLimit(f.first.size());
    const int32_t d = EditDistance(run, f.first, lim);
    if (d > lim) continue;
    if (d < best_d) {
      best = &f.second;
      best_d = d;
      tie = false;
    } else if (d == best_d && f.second != *best) {
      tie = true;
    }
  }
  return (best == nullptr || tie) ? run : *best;
}

std::string TermDictionaryNative::Apply(const std::string& text) const {
  if (!loaded_ || text.empty()) return text;
  const std::u32string in = Utf8ToU32(text);
  std::u32string out;
  if (aliases_.empty()) {
    out = in;
  } else {
    for (size_t i = 0; i < in.size();) {
      bool hit = false;
      for (const auto& a : aliases_) {
        const std::u32string& al = a.first;
        if (in.compare(i, al.size(), al) != 0) continue;
        const char32_t prev = i > 0 ? in[i - 1] : 0;
        const char32_t next = i + al.size() < in.size() ? in[i + al.size()] : 0;
        if (AllOf(al, IsAsciiAlnum) && ((prev && IsAsciiAlnum(prev)) || (next && IsAsciiAlnum(next))))
          continue;
        if (AllOf(al, IsKatakanaBlock) && ((prev && IsKatakanaBlock(prev)) || (next && IsKatakanaBlock(next))))
          continue;
        out += a.second;
        i += al.size();
        hit = true;
        break;
      }
      if (!hit) out.push_back(in[i++]);
    }
  }
  if (!fuzzy_.empty()) {
    std::u32string res;
    for (size_t i = 0; i < out.size();) {
      if (!IsKatakanaRunChar(out[i])) {
        res.push_back(out[i++]);
        continue;
      }
      size_t j = i;
      while (j < out.size() && IsKatakanaRunChar(out[j])) ++j;
      res += FuzzyRun(out.substr(i, j - i));
      i = j;
    }
    out.swap(res);
  }
  return U32ToUtf8(out);
}

std::string TermDictionaryNative::Hotwords(const std::unordered_set<char32_t>& vocab) const {
  std::string out;
  if (vocab.empty()) return out;
  for (const auto& term : terms_) {
    std::u32string upper = term;
    for (char32_t& c : upper)
      if (c >= 'a' && c <= 'z') c -= 32;
    const std::u32string* cands[2] = {&term, &upper};
    for (const std::u32string* t : cands) {
      bool ok = true;
      for (char32_t c : *t)
        if (!IsSpace(c) && !vocab.count(c)) { ok = false; break; }
      if (ok) {
        if (!out.empty()) out += "\n";
        out += U32ToUtf8(*t);
        break;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Kanji numerals → digits (python textpost.convert_numerals; same tables,
// generated from the python lists — keep them in sync).
// ---------------------------------------------------------------------------
namespace {

const char32_t* const kNumCounters[] = {
    U"パーセント",
    U"メートル",
    U"リットル",
    U"センチ",
    U"グラム",
    U"ユーロ",
    U"週間",
    U"時間",
    U"か月",
    U"カ月",
    U"ヶ月",
    U"ケ月",
    U"か所",
    U"カ所",
    U"ヶ所",
    U"か国",
    U"カ国",
    U"ヶ国",
    U"キロ",
    U"ミリ",
    U"トン",
    U"ドル",
    U"種類",
    U"部屋",
    U"年",
    U"月",
    U"日",
    U"時",
    U"分",
    U"秒",
    U"歳",
    U"才",
    U"人",
    U"名",
    U"円",
    U"個",
    U"回",
    U"件",
    U"本",
    U"枚",
    U"台",
    U"匹",
    U"頭",
    U"羽",
    U"冊",
    U"杯",
    U"階",
    U"位",
    U"割",
    U"倍",
    U"点",
    U"週",
    U"%",
    U"％",
    U"歩",
    U"軒",
    U"社",
    U"校",
    U"号",
    U"巻",
    U"話",
    U"曲",
    U"票",
    U"席",
    U"つ",
    U"段",
};

const char32_t* const kNumIdioms[] = {
    U"九死に一生",
    U"一環として",
    U"一人一人",
    U"一つ一つ",
    U"一時停止",
    U"千差万別",
    U"一石二鳥",
    U"一朝一夕",
    U"一期一会",
    U"一長一短",
    U"一進一退",
    U"一喜一憂",
    U"一心同体",
    U"唯一無二",
    U"二人三脚",
    U"三寒四温",
    U"千載一遇",
    U"十人十色",
    U"七転八倒",
    U"八方美人",
    U"四六時中",
    U"三々五々",
    U"三日坊主",
    U"一段と",
    U"一時的",
    U"一時期",
    U"一時金",
    U"一休み",
    U"万が一",
    U"万年筆",
    U"万引き",
    U"三日月",
    U"四日市",
    U"二日市",
    U"五日市",
    U"八日市",
    U"十日町",
    U"八百屋",
    U"八百長",
    U"嘘八百",
    U"第三者",
    U"二の次",
    U"三つ巴",
    U"五月雨",
    U"十八番",
    U"十分",
    U"一方",
    U"一緒",
    U"一般",
    U"一体",
    U"一応",
    U"一生",
    U"一瞬",
    U"一切",
    U"一層",
    U"一同",
    U"一言",
    U"一部",
    U"一番",
    U"一度",
    U"一旦",
    U"一斉",
    U"一致",
    U"一定",
    U"一流",
    U"一面",
    U"一連",
    U"一環",
    U"一律",
    U"一括",
    U"一向",
    U"一気",
    U"一見",
    U"万一",
    U"万全",
    U"万能",
    U"万歳",
    U"一石",
    U"唯一",
    U"統一",
    U"同一",
    U"随一",
    U"画一",
    U"均一",
    U"単一",
    U"七夕",
};

int NumDigit(char32_t c) {
  switch (c) {
    case U'〇': case U'零': return 0;
    case U'一': return 1; case U'二': return 2; case U'三': return 3;
    case U'四': return 4; case U'五': return 5; case U'六': return 6;
    case U'七': return 7; case U'八': return 8; case U'九': return 9;
    default: return -1;
  }
}
int NumSmall(char32_t c) { return c == U'十' ? 10 : c == U'百' ? 100 : c == U'千' ? 1000 : 0; }
bool NumLarge(char32_t c) { return c == U'兆' || c == U'億' || c == U'万'; }
bool NumChar(char32_t c) { return NumDigit(c) >= 0 || NumSmall(c) > 0 || NumLarge(c); }

bool StartsWith(const std::u32string& s, size_t i, const char32_t* w) {
  for (size_t k = 0; w[k]; ++k)
    if (i + k >= s.size() || s[i + k] != w[k]) return false;
  return true;
}
size_t WLen(const char32_t* w) {
  size_t n = 0;
  while (w[n]) ++n;
  return n;
}

/* python _NUM_GROUP: digits only, or [d]千[d]百[d]十[d] (each optional) */
bool WellFormedGroup(const std::u32string& g) {
  bool digits_only = !g.empty();
  for (char32_t c : g) digits_only = digits_only && NumDigit(c) >= 0;
  if (digits_only) return true;
  size_t i = 0;
  const char32_t units[3] = {U'千', U'百', U'十'};
  for (char32_t u : units) {
    size_t j = i;
    if (j < g.size() && NumDigit(g[j]) >= 1) ++j;
    if (j < g.size() && g[j] == u) i = j + 1;
  }
  if (i < g.size() && NumDigit(g[i]) >= 1) ++i;
  return i == g.size();
}

/* python is_kanji_number */
bool WellFormedNumber(const std::u32string& run) {
  if (run.empty()) return false;
  std::u32string rest = run;
  const char32_t units[3] = {U'兆', U'億', U'万'};
  for (char32_t u : units) {
    const size_t p = rest.find(u);
    if (p == std::u32string::npos) continue;
    if (rest.find(u, p + 1) != std::u32string::npos) return false;
    if (p == 0 || !WellFormedGroup(rest.substr(0, p))) return false;
    rest = rest.substr(p + 1);
  }
  return rest.empty() || WellFormedGroup(rest);
}

long long SmallValue(const std::u32string& s) {
  long long total = 0, cur = 0;
  bool seen = false;
  for (char32_t c : s) {
    const int d = NumDigit(c);
    if (d >= 0) {
      cur = cur * 10 + d;
      seen = true;
    } else {
      total += (seen ? cur : 1) * NumSmall(c);
      cur = 0;
      seen = false;
    }
  }
  return total + cur;
}

std::string KanjiNumber(const std::u32string& run) {
  bool digits_only = true;
  for (char32_t c : run) digits_only = digits_only && NumDigit(c) >= 0;
  std::string out;
  if (digits_only) {
    for (char32_t c : run) out.push_back(static_cast<char>('0' + NumDigit(c)));
    return out;
  }
  std::u32string rest = run;
  const char32_t units[3] = {U'兆', U'億', U'万'};
  for (char32_t u : units) {
    const size_t p = rest.find(u);
    if (p == std::u32string::npos) continue;
    const std::u32string head = rest.substr(0, p);
    out += std::to_string(head.empty() ? 1 : SmallValue(head)) + U32ToUtf8(std::u32string(1, u));
    rest = rest.substr(p + 1);
  }
  if (!rest.empty()) out += std::to_string(SmallValue(rest));
  return out;
}

}  // namespace

std::string ConvertNumerals(const std::string& text) {
  const std::u32string s = Utf8ToU32(text);
  if (s.empty()) return text;
  std::vector<std::pair<size_t, size_t>> prot;
  for (size_t i = 0; i < s.size(); ++i) {
    for (const char32_t* w : kNumIdioms) {
      if (StartsWith(s, i, w)) {
        prot.emplace_back(i, i + WLen(w));
        i += WLen(w) - 1;
        break;
      }
    }
  }
  auto is_prot = [&](size_t a, size_t b) {
    for (const auto& p : prot)
      if (a < p.second && p.first < b) return true;
    return false;
  };
  auto counter_at = [&](size_t i) {
    for (const char32_t* w : kNumCounters)
      if (StartsWith(s, i, w)) return true;
    return false;
  };
  std::string out;
  size_t pos = 0, i = 0;
  while (i < s.size()) {
    if (!NumChar(s[i])) {
      ++i;
      continue;
    }
    /* run [a, b) plus an optional 点 + run (python _NUM_RUN) */
    const size_t a = i;
    size_t b = i;
    while (b < s.size() && NumChar(s[b])) ++b;
    size_t dot = std::u32string::npos;
    if (b + 1 < s.size() && s[b] == U'点' && NumChar(s[b + 1])) {
      dot = b;
      b += 1;
      while (b < s.size() && NumChar(s[b])) ++b;
    }
    i = b;
    const std::u32string run = s.substr(a, b - a);
    if (is_prot(a, b) || NumLarge(run[0])) continue;
    std::string value;
    if (dot != std::u32string::npos) {
      const std::u32string left = s.substr(a, dot - a), right = s.substr(dot + 1, b - dot - 1);
      bool ok = true;
      for (char32_t c : right) ok = ok && NumDigit(c) >= 0;
      if (!ok || !WellFormedNumber(left)) continue;
      value = KanjiNumber(left) + "." + KanjiNumber(right);
    } else {
      const bool single = run.size() == 1;
      const bool after_bun_no = a >= 2 && s[a - 2] == U'分' && s[a - 1] == U'の';
      if (single && !(counter_at(b) || (a > 0 && s[a - 1] == U'第') || after_bun_no)) continue;
      if (!WellFormedNumber(run)) continue;
      value = KanjiNumber(run);
    }
    out += U32ToUtf8(s.substr(pos, a - pos));
    out += value;
    pos = b;
  }
  out += U32ToUtf8(s.substr(pos));
  return out;
}

}  // namespace asr_sherpa_lfm
