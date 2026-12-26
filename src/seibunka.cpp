/**
 * @file seibunka.cpp
 * @brief 正文化 stage: fillers rule, same-reading spellings scored by the character n-gram
 *        with a sliding window (python/sherpa_embed_asr/seibunka.py is the
 *        prototype it ports).
 */
#include "sherpa_embed_asr/seibunka.hpp"
#include "file_io.hpp"

#include <sstream>
#include "text_format.hpp"
#include "path_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unordered_set>

#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "sherpa_embed_asr/text_scorer.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {

bool IsHira(char32_t c) { return c >= 0x3041 && c <= 0x3093; }
bool IsKanji(char32_t c) { return (c >= 0x4e00 && c <= 0x9fef) || c == U'々' || c == U'〆' || c == U'ヶ'; }
bool IsMark(char32_t c) { return c == U'。' || c == U'？' || c == U'！'; }

const std::vector<std::u32string>& Fillers() {
  static const std::vector<std::u32string> f = [] {
    std::vector<std::u32string> v;
    /* non-lexical fillers / exclamations only. Words that answer or call
     * (うん / ええ / はい = yes, さあ = "I don't know", ねえ / ほら / おい)
     * carry meaning and stay. */
    for (const char* w : {u8"えー", u8"えーと", u8"えっと", u8"えっ", u8"え", u8"あのー", u8"あの", u8"あー",
                          u8"ああ", u8"あっ", u8"あ", u8"うーん", u8"うわっ", u8"うわ", u8"うお", u8"おお", u8"おっ",
                          u8"まあ", u8"まぁ", u8"そのー", u8"わあ", u8"わぁ", u8"ワオ", u8"ほう", u8"ほぉ", u8"ふふ",
                          u8"フフ", u8"ウフフ", u8"ハハッ", u8"フッ", u8"チッ", u8"げっ", u8"お", u8"おっと", u8"おや",
                          u8"あら"})
      v.push_back(Utf8ToU32(w));
    std::sort(v.begin(), v.end(), [](const std::u32string& a, const std::u32string& b) { return a.size() > b.size(); });
    return v;
  }();
  return f;
}

/* fillers removed even without a following comma (never words) */
bool LongFiller(const std::u32string& w) {
  static const std::unordered_set<std::u32string> s = [] {
    std::unordered_set<std::u32string> v;
    for (const char* x : {u8"えーと", u8"えっと", u8"あのー", u8"そのー", u8"うーん", u8"えー", u8"あー"})
      v.insert(Utf8ToU32(x));
    return v;
  }();
  return s.count(w) > 0;
}

}  // namespace

bool KeepKana(const std::u32string& s) {
  static const std::unordered_set<std::u32string> keep = [] {
    std::unordered_set<std::u32string> v;
    const char* words =
        u8"する して した します しない いる いた います ある あった あります ない なかった なく こと もの とき "
        u8"ため ところ です でした ます ました よう そう これ それ あれ どれ ここ そこ どこ なに なん だれ いつ くる きた "
        u8"いう いって いった なる なった なって できる できた みる みた みて いく いき おく くれ くれる もらう あげる "
        u8"ほう ほど など まで から ので のに けど けれど けれども でも だけ しか ばかり くらい ぐらい ずつ さん くん "
        u8"ちゃん たち ども かた ごと ちょっと すごく とても もう まだ また よく いい よい ちゃんと やっぱり やはり "
        u8"たぶん きっと "
        /* greetings: 今日は / 有難う are other words or old-fashioned */
        u8"こんにちは こんばんは おはよう ありがとう よろしく すみません ごめんなさい いただきます "
        /* interjections (うん -> 運, おのれ -> 己) */
        u8"うん おのれ";
    std::u32string all = Utf8ToU32(words), cur;
    for (char32_t c : all) {
      if (c == U' ') {
        if (!cur.empty()) v.insert(cur);
        cur.clear();
      } else {
        cur += c;
      }
    }
    if (!cur.empty()) v.insert(cur);
    return v;
  }();
  return keep.count(s) > 0;
}

std::vector<KanaKanjiDict::Entry> KanaKanjiDict::ParseLine(const std::u32string& reading, const std::string& rest) {
  std::vector<Entry> out;
  size_t p = 0;
  int32_t best = -1;
  while (p < rest.size()) {
    size_t e = rest.find(',', p);
    if (e == std::string::npos) e = rest.size();
    const std::string item = rest.substr(p, e - p);
    p = e + 1;
    const size_t colon = item.rfind(':');
    if (colon == std::string::npos) continue;
    const std::u32string surf = Utf8ToU32(item.substr(0, colon));
    const int32_t cost = std::atoi(item.c_str() + colon + 1);
    if (best < 0) best = cost;
    /* kanji then okurigana that ends the reading; not far rarer than the best */
    size_t k = 0;
    while (k < surf.size() && IsKanji(surf[k])) ++k;
    if (k == 0 || cost > best + 2500) continue;
    bool ok = true;
    for (size_t j = k; j < surf.size(); ++j) ok = ok && IsHira(surf[j]);
    const std::u32string tail = surf.substr(k);
    if (!ok || tail.size() >= reading.size() ||
        reading.compare(reading.size() - tail.size(), tail.size(), tail) != 0)
      continue;
    out.push_back(Entry{surf, cost});
  }
  return out;
}

bool KanaKanjiDict::Load(const std::string& path) {
  std::string data, err;
  if (!ReadModelFile(path, &data, &err)) return false;
  std::istringstream in(std::move(data), std::ios::binary);
  blob_.clear();
  readings_.clear();
  entries_.clear();
  surfaces_.clear();
  live_ = 0;
  auto put = [this](const std::string& s) {
    const Str r{static_cast<uint32_t>(blob_.size()), static_cast<uint32_t>(s.size())};
    blob_ += s;
    return r;
  };
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::string key = line.substr(0, tab);
    const std::u32string reading = Utf8ToU32(key);
    if (reading.size() < 2 || KeepKana(reading)) continue;
    const std::string rest = line.substr(tab + 1);
    Reading r;
    {
      /* the commonest spelling's cost (the line is sorted): word boundaries */
      const size_t colon = rest.find(':'), comma = rest.find(',');
      r.word = reading.size() >= 3 && colon != std::string::npos && (comma == std::string::npos || colon < comma) &&
               std::atoi(rest.c_str() + colon + 1) <= 6000;
    }
    const std::vector<Entry> e = ParseLine(reading, rest);
    if (e.empty() && !r.word) continue;
    r.key = put(key);
    r.first = static_cast<uint32_t>(entries_.size());
    r.count = static_cast<uint32_t>(e.size());
    for (const Entry& x : e) {
      const Str t = put(U32ToUtf8(x.surface));
      entries_.push_back(Spelling{t, x.cost, false});
      surfaces_.push_back(Surface{t, static_cast<uint32_t>(readings_.size())});
    }
    readings_.push_back(r);
  }
  auto less = [this](const Str& a, const Str& b) { return blob_.compare(a.off, a.len, blob_, b.off, b.len) < 0; };
  auto same = [this](const Str& a, const Str& b) { return blob_.compare(a.off, a.len, blob_, b.off, b.len) == 0; };
  /* sort the readings; a repeated reading keeps the spellings of its first line */
  std::vector<uint32_t> order(readings_.size());
  for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return less(readings_[a].key, readings_[b].key); });
  std::vector<uint32_t> new_index(readings_.size());
  std::vector<Reading> sorted;
  sorted.reserve(readings_.size());
  for (const uint32_t i : order) {
    const Reading& r = readings_[i];
    if (!sorted.empty() && same(sorted.back().key, r.key)) {
      Reading& kept = sorted.back();
      kept.word = kept.word || r.word;
      if (kept.count == 0) {
        kept.first = r.first;
        kept.count = r.count;
      }
      new_index[i] = static_cast<uint32_t>(sorted.size() - 1);
      continue;
    }
    new_index[i] = static_cast<uint32_t>(sorted.size());
    sorted.push_back(r);
  }
  readings_.swap(sorted);
  for (Surface& s : surfaces_) s.reading = new_index[s.reading];
  /* a spelling under several readings: the first line wins */
  std::stable_sort(surfaces_.begin(), surfaces_.end(), [&](const Surface& a, const Surface& b) { return less(a.text, b.text); });
  surfaces_.erase(std::unique(surfaces_.begin(), surfaces_.end(),
                              [&](const Surface& a, const Surface& b) { return same(a.text, b.text); }),
                  surfaces_.end());
  for (const Reading& r : readings_) live_ += r.count > 0 ? 1 : 0;
  readings_.shrink_to_fit();
  entries_.shrink_to_fit();
  surfaces_.shrink_to_fit();
  blob_.shrink_to_fit();
  return live_ > 0;
}

const KanaKanjiDict::Reading* KanaKanjiDict::FindReading(const std::string& utf8) const {
  const auto it = std::lower_bound(readings_.begin(), readings_.end(), utf8, [this](const Reading& r, const std::string& k) {
    return blob_.compare(r.key.off, r.key.len, k) < 0;
  });
  if (it == readings_.end() || blob_.compare(it->key.off, it->key.len, utf8) != 0) return nullptr;
  return &*it;
}

size_t KanaKanjiDict::LoadKeep(const std::string& path) {
  std::string data, err;
  if (!ReadModelFile(path, &data, &err)) return 0;
  std::istringstream in(std::move(data), std::ios::binary);
  size_t dropped = 0;
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    std::string spelling = line.substr(tab + 1);
    if (!spelling.empty() && spelling.back() == '\r') spelling.pop_back();
    const Reading* r = FindReading(line.substr(0, tab));
    if (!r || r->count == 0) continue;
    bool left = false;
    for (uint32_t i = r->first; i < r->first + r->count; ++i) {
      Spelling& e = entries_[i];
      if (!e.dropped && blob_.compare(e.text.off, e.text.len, spelling) == 0) {
        e.dropped = true;
        ++dropped;
      }
      left = left || !e.dropped;
    }
    if (!left) {
      /* no spelling left: the reading is not converted (it stays a word) */
      const_cast<Reading*>(r)->count = 0;
      --live_;
    }
  }
  return dropped;
}

std::vector<KanaKanjiDict::Entry> KanaKanjiDict::Find(const std::u32string& reading) const {
  std::vector<Entry> out;
  const Reading* r = FindReading(U32ToUtf8(reading));
  if (!r) return out;
  for (uint32_t i = r->first; i < r->first + r->count; ++i) {
    const Spelling& e = entries_[i];
    if (!e.dropped) out.push_back(Entry{Utf8ToU32(blob_.substr(e.text.off, e.text.len)), e.cost});
  }
  return out;
}

std::vector<KanaKanjiDict::Entry> KanaKanjiDict::FindAll(const std::u32string& reading) const {
  std::vector<Entry> out;
  const Reading* r = FindReading(U32ToUtf8(reading));
  if (!r) return out;
  for (uint32_t i = r->first; i < r->first + r->count; ++i) {
    const Spelling& e = entries_[i];
    out.push_back(Entry{Utf8ToU32(blob_.substr(e.text.off, e.text.len)), e.cost});
  }
  return out;
}

bool KanaKanjiDict::IsWord(const std::u32string& reading) const {
  const Reading* r = FindReading(U32ToUtf8(reading));
  return r && r->word;
}

bool KanaKanjiDict::ReadingOf(const std::u32string& surface, std::u32string* reading) const {
  const std::string s = U32ToUtf8(surface);
  const auto it = std::lower_bound(surfaces_.begin(), surfaces_.end(), s, [this](const Surface& a, const std::string& k) {
    return blob_.compare(a.text.off, a.text.len, k) < 0;
  });
  if (it == surfaces_.end() || blob_.compare(it->text.off, it->text.len, s) != 0) return false;
  if (reading) {
    const Str& k = readings_[it->reading].key;
    *reading = Utf8ToU32(blob_.substr(k.off, k.len));
  }
  return true;
}

namespace {
/* a clause of these alone is dropped (fillers, exclamations, laughter); the
 * sentence-initial list above plus what the meeting sets showed the captions
 * leave out (docs/COVERAGE.md §12). Answers (うん / ええ / はい / さあ) and
 * calls (おい / いや / 何) carry meaning and stay. */
const std::vector<std::u32string>& ClauseFillers() {
  static const std::vector<std::u32string> f = [] {
    std::vector<std::u32string> v = Fillers();
    for (const char* w : {u8"フフフ", u8"フフッ", u8"ハハ", u8"ハハハ", u8"アハハ", u8"アハッ", u8"エヘヘ", u8"えへへ",
                          u8"ヘヘ", u8"へへへ", u8"ちぇっ", u8"チェッ", u8"ぎえ", u8"げえ", u8"うえっ", u8"よっしゃ",
                          u8"やった", u8"ヤッホー", u8"ヤッホ", u8"イエイ", u8"ひゃー", u8"きゃー", u8"ぎゃー", u8"えぇ",
                          u8"うー", u8"ああっ", u8"はあ", u8"へえ", u8"へー", u8"おー", u8"わっ", u8"よっ", u8"ふん",
                          u8"フン"})
      v.push_back(Utf8ToU32(w));
    std::sort(v.begin(), v.end(), [](const std::u32string& a, const std::u32string& b) { return a.size() > b.size(); });
    return v;
  }();
  return f;
}

/* laughter: removed wherever it is */
const std::vector<std::u32string>& Laughter() {
  static const std::vector<std::u32string> f = [] {
    std::vector<std::u32string> v;
    for (const char* w : {u8"ウフフ", u8"フフフ", u8"フフッ", u8"ハハハ", u8"ハハッ", u8"アハハ", u8"アハッ", u8"エヘヘ",
                          u8"えへへ", u8"へへへ", u8"フフ", u8"ハハ", u8"ヘヘ"})
      v.push_back(Utf8ToU32(w));
    return v;
  }();
  return f;
}

bool ClauseMark(char32_t c) { return c == U'、' || IsMark(c); }

/* the clause is nothing but fillers / exclamations (ー っ allowed between) */
bool OnlyFillers(const std::u32string& body) {
  size_t k = 0;
  bool any = false;
  while (k < body.size()) {
    const char32_t c = body[k];
    if (c == U'ー' || c == U'っ' || c == U'ッ' || c == U'〜' || c == U' ') {
      ++k;
      continue;
    }
    const std::u32string* hit = nullptr;
    for (const std::u32string& f : ClauseFillers())
      if (body.compare(k, f.size(), f) == 0) {
        hit = &f;
        break;
      }
    if (!hit) return false;
    k += hit->size();
    any = true;
  }
  return any;
}
}  // namespace

std::string RemoveFillers(const std::string& text) {
  std::u32string t = Utf8ToU32(text);
  /* laughter anywhere, then the commas it leaves */
  for (const std::u32string& w : Laughter())
    for (size_t p = t.find(w); p != std::u32string::npos; p = t.find(w, p)) t.erase(p, w.size());
  std::u32string out;
  size_t i = 0;
  while (i < t.size()) {
    size_t j = i;
    while (j < t.size() && !ClauseMark(t[j])) ++j;
    size_t k = j;
    while (k < t.size() && ClauseMark(t[k])) ++k;
    std::u32string body = t.substr(i, j - i);
    std::u32string mark = t.substr(j, k - j);
    i = k;
    size_t s = 0;
    while (s < body.size() && body[s] == U' ') ++s;
    body = body.substr(s);
    if (body.empty() || OnlyFillers(body)) {
      /* the clause goes; a sentence end it carried stays on what came before */
      size_t e = 0;
      while (e < mark.size() && mark[e] == U'、') ++e;
      if (e < mark.size()) {
        while (!out.empty() && out.back() == U'、') out.pop_back();
        /* 。まあ。 -> 。 : what came before may have ended its own sentence */
        if (!out.empty() && !ClauseMark(out.back())) out += mark.substr(e);
      }
      continue;
    }
    /* a long filler at the start of a clause (えーと会議は): never a word */
    for (const std::u32string& f : Fillers())
      if (LongFiller(f) && body.size() > f.size() && body.compare(0, f.size(), f) == 0) {
        body = body.substr(f.size());
        break;
      }
    out += body + mark;
  }
  return U32ToUtf8(out);
}

std::string SeibunkaEditsJson(const SeibunkaOutput& o) {
  auto list = [&](const std::vector<SeibunkaEdit>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i)
      s += std::string(i ? "," : "") + "{\"from\":" + JsonQuote(v[i].from) + ",\"to\":" + JsonQuote(v[i].to) +
           ",\"gain\":" + FormatFixed(v[i].gain, 3) + "}";
    return s + "]";
  };
  return "{\"applied\":" + list(o.applied) + ",\"suggestions\":" + list(o.suggestions) + "}";
}

SeibunkaOutput Seibunka::Normalize(const std::string& input, TextScorer* lm, bool remember) {
  SeibunkaOutput out;
  std::string text8 = p_.fillers ? RemoveFillers(input) : input;
  if (dict_ && dict_->Loaded() && lm && lm->Loaded() && !text8.empty()) {
    std::string ctx;
    for (const std::string& w : window_) ctx += w;
    const std::u32string ctx32 = Utf8ToU32(ctx);
    /* spellings the window already uses, by reading */
    std::unordered_map<std::u32string, std::unordered_set<std::u32string>> seen;
    for (size_t i = 0; i < ctx32.size();) {
      if (!IsKanji(ctx32[i])) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j < ctx32.size() && IsKanji(ctx32[j]) && j - i < 3) ++j;
      size_t k = j;
      while (k < ctx32.size() && IsHira(ctx32[k]) && k - j < 2) ++k;
      for (size_t e = k; e >= i + 2; --e) {
        const std::u32string w = ctx32.substr(i, e - i);
        std::u32string r;
        if (dict_->ReadingOf(w, &r)) {
          seen[r].insert(w);
          break;
        }
      }
      i = k;
    }
    std::u32string text = Utf8ToU32(text8);
    int32_t tried = 0;
    /* Local scoring: the state after the context and the text before a safe
     * boundary (punctuation / non-kana) is decoded once and kept, then each
     * variant decodes only [boundary, span + 8 chars] — a variant's gain is
     * local, and this is ~4x cheaper than scoring whole sentences. */
    auto score = [&](size_t b, const std::u32string& mid) {
      return lm->LogLikAfter(ctx + U32ToUtf8(text.substr(0, b)), U32ToUtf8(mid));
    };
    /* word boundaries: a common word of 3+ kana that crosses the span's start
     * (やり|がい, しゃ|しん) or its end makes the span a piece of that word */
    auto crosses = [&](size_t i0, size_t L0) {
      size_t j = i0;
      while (j > 0 && IsHira(text[j - 1])) --j;
      size_t e = i0;
      while (e < text.size() && IsHira(text[e])) ++e;
      for (size_t a = j; a < i0; ++a)
        for (size_t b = i0 + 1; b <= std::min(e, a + 10); ++b)
          if (b - a >= 3 && dict_->IsWord(text.substr(a, b - a))) return true;
      for (size_t a = i0 + 1; a < i0 + L0; ++a)
        for (size_t b = i0 + L0 + 1; b <= std::min(e, a + 10); ++b)
          if (b - a >= 3 && dict_->IsWord(text.substr(a, b - a))) return true;
      return false;
    };
    std::vector<std::pair<SeibunkaChoice, std::u32string>> choices32;
    size_t i = 0;
    while (i < text.size() && tried < p_.max_spans) {
      struct Best {
        double gain = 0.0;
        std::u32string src, dst;
        bool compound = false; /* the rest of a compound with the kanji before it */
        std::vector<std::u32string> cands;
      };
      /* a span whose winner was not clear (ambiguity): the user may choose */
      std::u32string amb_src;
      std::vector<std::u32string> amb_cands;
      bool found = false;
      bool known_longer = false; /* a longer word starts here: not a prefix of it (つき|あう) */
      Best best;
      for (size_t L = std::min<size_t>(10, text.size() - i); L >= 2; --L) {
        const std::u32string src = text.substr(i, L);
        bool hira = true;
        for (char32_t c : src) hira = hira && IsHira(c);
        if (!hira) continue;
        if (p_.word_bounds && known_longer) break;
        if (p_.word_bounds && dict_->IsWord(src)) known_longer = true;
        if (KeepKana(src) || (p_.word_bounds && crosses(i, L))) continue;
        std::vector<std::u32string> cands;
        /* morphology: kana right after kanji is often the rest of a compound
         * (夫婦げんか: げんか is 喧嘩 only inside 夫婦喧嘩, alone it is 原価).
         * The kanji's reading + the span looked up as one word gives the
         * compound's own spelling; when one exists, only it is a candidate. */
        std::vector<std::u32string> compound;
        if (i > 0 && IsKanji(text[i - 1])) {
          size_t k0 = i;
          while (k0 > 0 && IsKanji(text[k0 - 1]) && i - k0 < 4) --k0;
          for (size_t k = k0; k < i && compound.empty(); ++k) { /* longest kanji run first */
            const std::u32string head = text.substr(k, i - k);
            std::u32string head_reading;
            if (!dict_->ReadingOf(head, &head_reading)) continue;
            for (const auto& en : dict_->Find(head_reading + src))
              if (en.surface.size() > head.size() && en.surface.compare(0, head.size(), head) == 0)
                compound.push_back(en.surface.substr(head.size()));
          }
        }
        if (!compound.empty()) {
          cands = compound;
        } else {
          /* common words only: a rare reading match is usually a piece of
           * another word or a grammatical sequence (cost: Mozc, lower = commoner) */
          const std::vector<KanaKanjiDict::Entry> e = dict_->Find(src);
          if (!e.empty() && e.front().cost <= p_.max_cost)
            for (size_t c = 0; c < e.size() && c < 3; ++c) cands.push_back(e[c].surface);
        }
        const auto sit = seen.find(src);
        if (sit != seen.end())
          for (const auto& w : sit->second)
            if (std::find(cands.begin(), cands.end(), w) == cands.end()) cands.push_back(w);
        if (cands.empty()) continue;
        ++tried;
        size_t b = i;  /* safe boundary: after the last non-hiragana before the span */
        while (b > 0 && IsHira(text[b - 1])) --b;
        const std::u32string left = text.substr(b, i - b);
        const std::u32string right = text.substr(i + L, std::min<size_t>(8, text.size() - i - L));
        const double base = score(b, left + src + right);
        if (std::isnan(base)) break;
        /* the BiGRU ranker (docs/SEIBUNKA_RANKER.md): log-softmax over {kana, cands}
         * in a 16-char context; mixed with the LM gain */
        std::vector<double> rank;
        if (ranker_) {
          std::vector<std::u32string> all{src};
          all.insert(all.end(), cands.begin(), cands.end());
          rank = ranker_->Score(ctx32 + text.substr(0, i), all, text.substr(i + L));
        }
        std::vector<double> gains;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
          const std::u32string& dst = cands[ci];
          double g = score(b, left + dst + right) - base;
          if (rank.size() == cands.size() + 1)
            g = ranker_weight_ * (rank[ci + 1] - rank[0]) + (1.0 - ranker_weight_) * g;
          if (std::isnan(g)) continue;
          gains.push_back(g);
          const bool in_window = sit != seen.end() && sit->second.count(dst);
          size_t kanji = 0;
          for (char32_t c : dst) kanji += IsKanji(c) ? 1 : 0;
          const bool single = kanji == 1 && dst.size() <= 2 && p_.single_margin >= 0.0;
          const double need = in_window ? 0.0 : single ? p_.single_margin : p_.margin;
          if (g >= need && (!found || g > best.gain)) {
            best = Best{g, src, dst, !compound.empty(), cands};
            found = true;
          }
        }
        if (found && gains.size() > 1 && !(sit != seen.end() && sit->second.count(best.dst))) {
          std::sort(gains.begin(), gains.end());
          if (best.gain - gains[gains.size() - 2] < p_.ambiguity) {
            found = false; /* no clear winner */
            if (amb_src.empty()) {
              amb_src = src;
              amb_cands = cands;
            }
          }
        }
        if (found) break;
      }
      auto choice = [&](size_t at, const std::u32string& reading, const std::u32string& current,
                        const std::vector<std::u32string>& cands) {
        SeibunkaChoice c;
        c.at = at;
        c.len = current.size();
        c.reading = U32ToUtf8(reading);
        c.current = U32ToUtf8(current);
        for (const auto& w : cands) c.options.push_back(U32ToUtf8(w));
        /* every spelling of the reading, also the ones the stage does not
         * convert to (kept in kana by convention): the user may mean them */
        for (const auto& en : dict_->FindAll(reading)) {
          const std::string w = U32ToUtf8(en.surface);
          if (std::find(c.options.begin(), c.options.end(), w) == c.options.end()) c.options.push_back(w);
        }
        choices32.push_back({std::move(c), current});
      };
      if (!found) {
        if (!amb_src.empty()) choice(i, amb_src, amb_src, amb_cands);
        ++i;
        continue;
      }
      const std::vector<KanaKanjiDict::Entry> e = dict_->Find(best.src);
      const bool dominant = best.compound || (!e.empty() && e.front().surface == best.dst);
      const auto sit = seen.find(best.src);
      const bool in_window = sit != seen.end() && sit->second.count(best.dst);
      if (!dominant && !in_window) {
        /* the n-gram prefers a rarer spelling (ひきょう -> 秘境): the user decides */
        out.suggestions.push_back({U32ToUtf8(best.src), U32ToUtf8(best.dst), best.gain});
        choice(i, best.src, best.src, best.cands);
        i += best.src.size();
        continue;
      }
      out.applied.push_back({U32ToUtf8(best.src), U32ToUtf8(best.dst), best.gain});
      text = text.substr(0, i) + best.dst + text.substr(i + best.src.size());
      choice(i, best.src, best.dst, best.cands);
      i += best.dst.size();
    }
    /* a later conversion may have overlapped a span left in kana: keep the valid ones */
    size_t last_end = 0;
    for (auto& c : choices32) {
      if (c.first.at < last_end || text.compare(c.first.at, c.second.size(), c.second) != 0) continue;
      last_end = c.first.at + c.second.size();
      out.choices.push_back(std::move(c.first));
    }
    text8 = U32ToUtf8(text);
  }
  out.text = text8;
  if (remember && p_.window > 0) {
    window_.push_back(text8);
    while (window_.size() > static_cast<size_t>(p_.window)) window_.pop_front();
  }
  return out;
}

}  // namespace sherpa_embed_asr
