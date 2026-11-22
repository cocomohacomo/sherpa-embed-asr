/**
 * @file textpost.cpp
 * @brief Term dictionary: alias pass, katakana fuzzy correction, hotwords.
 *
 * Mirrors python/sherpa_embed_asr/textpost.py exactly (tests compare them).
 */
#include "sherpa_embed_asr/textpost.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/json_lite.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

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

/* JSON reader: json_lite.hpp (shared with the config loader). */
using json::JsonReader;
using json::JsonValue;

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
  std::ifstream in(FsPath(tokens_path), std::ios::binary);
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

namespace {

constexpr size_t kReadingMinLen = 3; /* python READING_MIN_LEN */

bool IsHiraganaReadingChar(char32_t c) { return (c >= 0x3041 && c <= 0x3096) || c == 0x30FC; }
/* python READING_PARTICLES */
bool IsReadingParticle(char32_t c) { return std::u32string(U"はがをにのとでもへやかねよなば").find(c) != std::u32string::npos; }

std::vector<std::u32string> SplitAliases(const std::u32string& s) {
  std::vector<std::u32string> out;
  std::u32string cur;
  for (char32_t c : s) {
    if (c == U'|' || c == U'｜' || c == U';' || c == U'；') {
      out.push_back(Strip(cur));
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(Strip(cur));
  return out;
}

std::string LowerAscii(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

/* python _CSV_HEADER */
std::string HeaderName(const std::string& cell) {
  static const std::pair<const char*, const char*> kMap[] = {
      {"term", "term"},       {"用語", "term"},       {"語", "term"},          {"word", "term"},
      {"表記", "term"},       {"reading", "reading"}, {"読み", "reading"},     {"よみ", "reading"},
      {"yomi", "reading"},    {"aliases", "aliases"}, {"alias", "aliases"},    {"別名", "aliases"},
      {"誤記", "aliases"},    {"boost", "boost"},     {"weight", "boost"},     {"score", "boost"},
      {"重み", "boost"}};
  const std::string c = LowerAscii(cell);
  for (const auto& m : kMap)
    if (c == m.first) return m.second;
  return std::string();
}

/* RFC 4180-ish row split (python csv.reader defaults). */
std::vector<std::string> CsvRow(const std::string& line, char delim) {
  std::vector<std::string> out;
  std::string cur;
  bool quoted = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quoted) {
      if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
        cur.push_back('"');
        ++i;
      } else if (c == '"') {
        quoted = false;
      } else {
        cur.push_back(c);
      }
    } else if (c == '"' && cur.empty()) {
      quoted = true;
    } else if (c == delim) {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

std::string TrimAsciiStr(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

bool ParseDouble(const std::string& s, double* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  *out = std::strtod(s.c_str(), &end);
  return end && *end == '\0';
}

}  // namespace

double HotwordLengthFactor(size_t n) {
  static const double kFactors[3] = {0.3, 0.6, 1.0}; /* python HOTWORD_LENGTH_FACTORS */
  return kFactors[std::min<size_t>(std::max<size_t>(n, 1), 3) - 1];
}

bool TermDictionaryNative::Load(const std::string& path, std::string* error) {
  std::ifstream in(FsPath(path), std::ios::binary);
  if (!in) {
    *error = path + ": cannot open";
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string body = ss.str();
  std::string fmt = "auto";
  const size_t dot = path.find_last_of('.');
  if (dot != std::string::npos) {
    const std::string ext = LowerAscii(path.substr(dot + 1));
    if (ext == "json" || ext == "csv" || ext == "tsv") fmt = ext;
  }
  if (!LoadFromString(body, error, fmt)) {
    *error = path + ": " + *error;
    return false;
  }
  return true;
}

std::string TermDictionaryNative::ToJson() const {
  auto esc = [](const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
      if (c == '"' || c == '\\') {
        o.push_back('\\');
        o.push_back(static_cast<char>(c));
      } else if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        o += buf;
      } else {
        o.push_back(static_cast<char>(c));
      }
    }
    return o + "\"";
  };
  std::string o = "[";
  for (size_t i = 0; i < entries_.size(); ++i) {
    const Entry& e = entries_[i];
    if (i) o += ",";
    o += "{\"term\":" + esc(U32ToUtf8(e.term));
    o += ",\"reading\":" + (e.reading.empty() ? std::string("null") : esc(U32ToUtf8(e.reading)));
    o += ",\"aliases\":[";
    for (size_t a = 0; a < e.aliases.size(); ++a)
      o += (a ? "," : "") + esc(U32ToUtf8(e.aliases[a]));
    o += "],\"boost\":";
    if (e.has_boost) {
      char b[32];
      std::snprintf(b, sizeof(b), "%.6g", e.boost);
      o += b;
    } else {
      o += "null";
    }
    o += "}";
  }
  return o + "]";
}

bool TermDictionaryNative::LoadFromString(const std::string& text_in, std::string* error,
                                          const std::string& fmt_in) {
  loaded_ = false;
  std::string text = text_in;
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
      static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF)
    text = text.substr(3); /* BOM */
  std::string fmt = fmt_in.empty() ? "auto" : LowerAscii(fmt_in);
  if (fmt == "auto") {
    size_t k = 0;
    while (k < text.size() && (text[k] == ' ' || text[k] == '\t' || text[k] == '\r' || text[k] == '\n')) ++k;
    fmt = (k < text.size() && (text[k] == '[' || text[k] == '{')) ? "json" : "csv";
  }
  std::vector<Entry> entries;
  if (fmt == "json") {
    JsonValue root;
    if (!JsonReader(text).Parse(&root, error)) return false;
    const JsonValue* list = &root;
    if (root.kind == JsonValue::kObject) {
      const JsonValue* t = root.Get("terms");
      if (t && t->kind == JsonValue::kArray) list = t;
    }
    if (list->kind != JsonValue::kArray) {
      *error = "top level must be a list";
      return false;
    }
    for (size_t i = 0; i < list->items.size(); ++i) {
      const JsonValue& e = list->items[i];
      const std::string where = "[" + std::to_string(i) + "]";
      Entry en;
      if (e.kind == JsonValue::kString) {
        en.term = Strip(Utf8ToU32(e.str));
        if (!en.term.empty()) entries.push_back(en);
        continue;
      }
      const JsonValue* term_v = e.kind == JsonValue::kObject ? e.Get("term") : nullptr;
      if (!term_v || term_v->kind != JsonValue::kString) {
        *error = where + ": needs a string 'term'";
        return false;
      }
      const JsonValue* al = e.Get("aliases");
      if (al && al->kind != JsonValue::kArray && al->kind != JsonValue::kString) {
        *error = where + ": 'aliases' must be a list";
        return false;
      }
      const JsonValue* rd = e.Get("reading");
      if (rd && rd->kind != JsonValue::kString && rd->kind != JsonValue::kNull) {
        *error = where + ": 'reading' must be a string";
        return false;
      }
      const JsonValue* bo = e.Get("boost");
      if (!bo) bo = e.Get("weight");
      if (bo && bo->kind != JsonValue::kNull) {
        double v = 0.0;
        if (!((bo->kind == JsonValue::kNumber || bo->kind == JsonValue::kString) && ParseDouble(TrimAsciiStr(bo->str), &v))) {
          *error = where + ": 'boost' must be a number";
          return false;
        }
        en.has_boost = true;
        en.boost = v;
      }
      en.term = Strip(Utf8ToU32(term_v->str));
      if (rd && rd->kind == JsonValue::kString) en.reading = Strip(Utf8ToU32(rd->str));
      if (al && al->kind == JsonValue::kString) {
        for (const auto& a : SplitAliases(Utf8ToU32(al->str)))
          if (!a.empty()) en.aliases.push_back(a);
      } else if (al) {
        for (const auto& a : al->items)
          if (a.kind == JsonValue::kString && !Strip(Utf8ToU32(a.str)).empty())
            en.aliases.push_back(Strip(Utf8ToU32(a.str)));
      }
      if (!en.term.empty()) entries.push_back(en);
    }
  } else {
    /* python parse_dictionary CSV branch */
    std::vector<std::string> lines;
    std::stringstream ls(text);
    std::string line;
    while (std::getline(ls, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const std::string t = TrimAsciiStr(line);
      if (t.empty() || t[0] == '#') continue;
      lines.push_back(line);
    }
    if (!lines.empty()) {
      const char delim = (fmt == "tsv" || (lines[0].find('\t') != std::string::npos &&
                                           lines[0].find(',') == std::string::npos))
                             ? '\t'
                             : ',';
      std::vector<std::string> cols = {"term", "reading", "aliases", "boost"};
      size_t start = 0;
      const std::vector<std::string> first = CsvRow(lines[0], delim);
      bool header = !first.empty() && !HeaderName(TrimAsciiStr(first[0])).empty();
      for (const auto& c : first)
        if (!TrimAsciiStr(c).empty() && HeaderName(TrimAsciiStr(c)).empty()) header = false;
      if (header) {
        cols.clear();
        for (const auto& c : first) cols.push_back(HeaderName(TrimAsciiStr(c)));
        start = 1;
      }
      for (size_t n = start; n < lines.size(); ++n) {
        const std::vector<std::string> row = CsvRow(lines[n], delim);
        Entry en;
        bool has_term = false;
        for (size_t k = 0; k < row.size(); ++k) {
          const std::string name = k < cols.size() ? cols[k] : "aliases";
          const std::string cell = TrimAsciiStr(row[k]);
          if (cell.empty() || name.empty()) continue;
          if (name == "aliases") {
            for (const auto& a : SplitAliases(Utf8ToU32(cell)))
              if (!a.empty()) en.aliases.push_back(a);
          } else if (name == "boost") {
            double v = 0.0;
            if (!ParseDouble(cell, &v)) {
              *error = "line " + std::to_string(n - start + 1) + ": 'boost' must be a number";
              return false;
            }
            en.has_boost = true;
            en.boost = v;
          } else if (name == "reading") {
            en.reading = Strip(Utf8ToU32(cell));
          } else if (name == "term") {
            en.term = Strip(Utf8ToU32(cell));
            has_term = true;
          }
        }
        if (has_term && !en.term.empty()) entries.push_back(en);
      }
    }
  }
  return Build(entries);
}

bool TermDictionaryNative::Build(const std::vector<Entry>& entries) {
  entries_ = entries;
  terms_.clear();
  aliases_.clear();
  fuzzy_.clear();
  readings_.clear();
  boosts_.clear();
  targets_.clear();
  std::vector<std::pair<std::u32string, std::u32string>> mapping; /* insertion order, last wins */
  for (const Entry& e : entries) {
    const std::u32string& term = e.term;
    if (std::find(terms_.begin(), terms_.end(), term) == terms_.end()) terms_.push_back(term);
    if (e.has_boost) {
      auto it = std::find_if(boosts_.begin(), boosts_.end(), [&](const auto& b) { return b.first == term; });
      if (it == boosts_.end()) boosts_.emplace_back(term, e.boost);
      else it->second = e.boost;
    }
    for (const auto& alias : e.aliases) {
      if (alias == term) continue;
      auto it = std::find_if(mapping.begin(), mapping.end(), [&](const auto& m) { return m.first == alias; });
      if (it == mapping.end()) mapping.emplace_back(alias, term);
      else it->second = term;
    }
    const std::u32string kata = ToKatakana(e.reading);
    for (const std::u32string* key : {&term, &kata}) {
      if (key->size() < kFuzzyMinLen || !AllOf(*key, IsKatakanaBlock)) continue;
      auto it = std::find_if(fuzzy_.begin(), fuzzy_.end(), [&](const auto& f) { return f.first == *key; });
      if (it == fuzzy_.end()) fuzzy_.emplace_back(*key, term);
    }
    if (!e.reading.empty() && AllOf(e.reading, IsHiraganaReadingChar)) {
      for (const std::u32string& key : {e.reading, kata}) {
        if (key == term) continue;
        if (std::find_if(mapping.begin(), mapping.end(), [&](const auto& m) { return m.first == key; }) != mapping.end())
          continue;
        if (std::find_if(readings_.begin(), readings_.end(), [&](const auto& r) { return r.first == key; }) == readings_.end())
          readings_.emplace_back(key, term);
      }
    }
  }
  aliases_ = mapping;
  std::stable_sort(aliases_.begin(), aliases_.end(),
                   [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  std::stable_sort(readings_.begin(), readings_.end(),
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

std::string TermDictionaryNative::Apply(const std::string& text, std::vector<DictEdit>* edits) const {
  if (!loaded_ || text.empty()) return text;
  auto rec = [&](const char* kind, const std::u32string& from, const std::u32string& to) {
    if (edits && from != to) edits->push_back({U32ToUtf8(from), U32ToUtf8(to), kind});
  };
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
        rec("alias", al, a.second);
        i += al.size();
        hit = true;
        break;
      }
      if (!hit) out.push_back(in[i++]);
    }
  }
  if (!readings_.empty()) {
    /* python _reading_regex: longest first; katakana keys as whole runs,
     * hiragana keys (>= kReadingMinLen) not preceded by hiragana / ー. */
    std::u32string res;
    for (size_t i = 0; i < out.size();) {
      bool hit = false;
      const char32_t prev = i > 0 ? out[i - 1] : 0;
      for (const auto& r : readings_) {
        const std::u32string& key = r.first;
        const bool kata = AllOf(key, IsKatakanaBlock);
        if (kata ? key.size() < 2 : key.size() < kReadingMinLen) continue;
        if (out.compare(i, key.size(), key) != 0) continue;
        if (kata) {
          const char32_t next = i + key.size() < out.size() ? out[i + key.size()] : 0;
          if ((prev && IsKatakanaBlock(prev)) || (next && IsKatakanaBlock(next))) continue;
        } else if (prev && IsHiraganaReadingChar(prev) && !IsReadingParticle(prev)) {
          continue;
        }
        res += r.second;
        rec("reading", key, r.second);
        i += key.size();
        hit = true;
        break;
      }
      if (!hit) res.push_back(out[i++]);
    }
    out.swap(res);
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
      const std::u32string run = out.substr(i, j - i), fixed = FuzzyRun(run);
      res += fixed;
      rec("fuzzy", run, fixed);
      i = j;
    }
    out.swap(res);
  }
  return U32ToUtf8(out);
}

namespace {
// sherpa's cjkchar encoder keeps a run of Latin letters / digits as one word
// ("Kubernetes"), which is not a token of the JA model, and one unknown word
// made it skip the whole hotword list: spell such terms letter by letter
// (python pipeline.text.hotword_phrase).
std::u32string HotwordPhrase(const std::u32string& term) {
  bool ascii_alnum = false;
  for (char32_t c : term)
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) ascii_alnum = true;
  if (!ascii_alnum) return term;
  std::u32string out;
  for (char32_t c : term) {
    if (IsSpace(c)) continue;
    if (!out.empty()) out += U' ';
    out += c;
  }
  return out;
}
}  // namespace

std::string TermDictionaryNative::HotwordLine(const std::u32string& term, double score, double base_score,
                                              const std::unordered_set<char32_t>& vocab) {
  if (vocab.empty() || term.empty()) return {};
  std::u32string upper = term;
  for (char32_t& c : upper)
    if (c >= 'a' && c <= 'z') c -= 32;
  const std::u32string* cands[2] = {&term, &upper};
  for (const std::u32string* t : cands) {
    bool ok = true;
    for (char32_t c : *t)
      if (!IsSpace(c) && !vocab.count(c)) { ok = false; break; }
    if (!ok) continue;
    const double s = score > 0.0 ? score : base_score * HotwordLengthFactor(term.size());
    char buf[32];
    std::snprintf(buf, sizeof(buf), " :%.3g", s);
    return U32ToUtf8(HotwordPhrase(*t)) + buf;
  }
  return {};
}

std::string TermDictionaryNative::Hotwords(const std::unordered_set<char32_t>& vocab,
                                           double base_score) const {
  std::string out;
  if (vocab.empty()) return out;
  for (const auto& term : terms_) {
    double score = 0.0;
    for (const auto& b : boosts_)
      if (b.first == term) score = b.second;
    const std::string line = HotwordLine(term, score, base_score, vocab);
    if (line.empty()) continue;
    if (!out.empty()) out += "\n";
    out += line;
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
    U"二日酔い",
    U"四半期",
    U"四半世紀",
    U"一点張り",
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
    /* 三十分: a number, not the idiom 十分 (an idiom that starts with a place value) */
    const bool in_number = i > 0 && NumChar(s[i - 1]) && NumSmall(s[i]) > 0;
    for (const char32_t* w : kNumIdioms) {
      if (!in_number && StartsWith(s, i, w)) {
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
    if (b + 1 < s.size() && (s[b] == U'点' || s[b] == U'．' || s[b] == U'.') && NumChar(s[b + 1])) {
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


// ---------------------------------------------------------------------------
// Terms from a user's edit (docs/REALTIME_FEEDBACK.md).
// ---------------------------------------------------------------------------
namespace {
bool IsTermChar(char32_t c) {
  return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || c == 0x3005 /* 々 */ ||
         (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC /* ー */ || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A) ||
         (c >= 0xFF10 && c <= 0xFF19);
}
}  // namespace

std::vector<std::string> TermsFromEdit(const std::string& before, const std::string& after) {
  const std::u32string a = Utf8ToU32(before), b = Utf8ToU32(after);
  std::vector<std::string> out;
  if (b.empty() || a.size() > 2000 || b.size() > 2000) return out;
  /* LCS alignment: which characters of the edited text are new */
  const size_t n = a.size(), m = b.size();
  std::vector<std::vector<uint16_t>> L(n + 1, std::vector<uint16_t>(m + 1, 0));
  for (size_t i = n; i-- > 0;)
    for (size_t j = m; j-- > 0;)
      L[i][j] = a[i] == b[j] ? static_cast<uint16_t>(L[i + 1][j + 1] + 1) : std::max(L[i + 1][j], L[i][j + 1]);
  std::vector<bool> fresh(m, true);
  for (size_t i = 0, j = 0; i < n && j < m;) {
    if (a[i] == b[j]) {
      fresh[j] = false;
      ++i;
      ++j;
    } else if (L[i + 1][j] >= L[i][j + 1]) {
      ++i;
    } else {
      ++j;
    }
  }
  for (size_t j = 0; j < m;) {
    if (!fresh[j] || !IsTermChar(b[j])) {
      ++j;
      continue;
    }
    /* the run of term characters around a new one */
    size_t s = j, e = j + 1;
    while (s > 0 && IsTermChar(b[s - 1])) --s;
    while (e < m && IsTermChar(b[e])) ++e;
    const std::u32string term = b.substr(s, e - s);
    if (term.size() >= 2 && term.size() <= 16) {
      const std::string t8 = U32ToUtf8(term);
      if (std::find(out.begin(), out.end(), t8) == out.end()) out.push_back(t8);
    }
    j = e;
  }
  return out;
}

}  // namespace sherpa_embed_asr
