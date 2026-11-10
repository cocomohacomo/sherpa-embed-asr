/**
 * @file seibunka.cpp
 * @brief 正文化 stage: fillers rule, same-reading spellings scored by LFM2.5
 *        with a sliding window (python/sherpa_embed_asr/seibunka.py is the
 *        prototype it ports).
 */
#include "sherpa_embed_asr/seibunka.hpp"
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
  std::ifstream in(FsPath(path), std::ios::binary);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::u32string reading = Utf8ToU32(line.substr(0, tab));
    if (reading.size() < 2 || KeepKana(reading)) continue;
    {
      /* the commonest spelling's cost (the line is sorted): word boundaries */
      const std::string rest = line.substr(tab + 1);
      const size_t colon = rest.find(':'), comma = rest.find(',');
      if (reading.size() >= 3 && colon != std::string::npos && (comma == std::string::npos || colon < comma) &&
          std::atoi(rest.c_str() + colon + 1) <= 6000)
        words_.insert(reading);
    }
    std::vector<Entry> e = ParseLine(reading, line.substr(tab + 1));
    if (e.empty()) continue;
    for (const Entry& x : e) reading_of_.emplace(x.surface, reading);
    map_.emplace(reading, std::move(e));
  }
  return !map_.empty();
}

size_t KanaKanjiDict::LoadKeep(const std::string& path) {
  std::ifstream in(FsPath(path), std::ios::binary);
  if (!in) return 0;
  size_t dropped = 0;
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    std::string spelling = line.substr(tab + 1);
    if (!spelling.empty() && spelling.back() == '\r') spelling.pop_back();
    const auto it = map_.find(Utf8ToU32(line.substr(0, tab)));
    if (it == map_.end()) continue;
    const std::u32string s = Utf8ToU32(spelling);
    auto& v = it->second;
    const size_t before = v.size();
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) { return e.surface == s; }), v.end());
    dropped += before - v.size();
    if (v.empty()) map_.erase(it);
  }
  return dropped;
}

const std::vector<KanaKanjiDict::Entry>* KanaKanjiDict::Find(const std::u32string& reading) const {
  const auto it = map_.find(reading);
  return it == map_.end() ? nullptr : &it->second;
}

const std::u32string* KanaKanjiDict::ReadingOf(const std::u32string& surface) const {
  const auto it = reading_of_.find(surface);
  return it == reading_of_.end() ? nullptr : &it->second;
}

std::string RemoveFillers(const std::string& text) {
  const std::u32string t = Utf8ToU32(text);
  std::u32string out;
  size_t i = 0;
  while (i < t.size()) {
    size_t j = i;
    while (j < t.size() && !IsMark(t[j])) ++j;
    size_t k = j;
    while (k < t.size() && IsMark(t[k])) ++k;
    std::u32string body = t.substr(i, j - i);
    const std::u32string tail = t.substr(j, k - j);
    i = k;
    size_t s = 0;
    while (s < body.size() && (body[s] == U'、' || body[s] == U' ')) ++s;
    std::u32string plain = body.substr(s);
    const std::u32string* head = nullptr;
    for (const std::u32string& f : Fillers())
      if (plain.compare(0, f.size(), f) == 0) {
        head = &f;
        break;
      }
    if (head) {
      std::u32string rest = plain.substr(head->size());
      size_t r = 0;
      while (r < rest.size() && (rest[r] == U'、' || rest[r] == U' ')) ++r;
      if (r == rest.size()) continue; /* only an interjection */
      if (rest[0] == U'、' || LongFiller(*head)) plain = rest.substr(r);
    }
    out += plain + tail;
  }
  return U32ToUtf8(out);
}

std::string SeibunkaEditsJson(const SeibunkaOutput& o) {
  auto esc = [](const std::string& s) {
    std::string r;
    for (char c : s) {
      if (c == '"' || c == '\\') r += '\\';
      if (static_cast<unsigned char>(c) >= 0x20) r += c;
    }
    return r;
  };
  auto list = [&](const std::vector<SeibunkaEdit>& v) {
    std::string s = "[";
    char g[32];
    for (size_t i = 0; i < v.size(); ++i) {
      std::snprintf(g, sizeof(g), "%.3f", v[i].gain);
      s += std::string(i ? "," : "") + "{\"from\":\"" + esc(v[i].from) + "\",\"to\":\"" + esc(v[i].to) +
           "\",\"gain\":" + g + "}";
    }
    return s + "]";
  };
  return "{\"applied\":" + list(o.applied) + ",\"suggestions\":" + list(o.suggestions) + "}";
}

SeibunkaOutput Seibunka::Normalize(const std::string& input, TextScorer* lm) {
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
        if (const std::u32string* r = dict_->ReadingOf(w)) {
          seen[*r].insert(w);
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
    size_t i = 0;
    while (i < text.size() && tried < p_.max_spans) {
      struct Best {
        double gain;
        std::u32string src, dst;
      };
      bool found = false;
      bool known_longer = false; /* a longer word starts here: not a prefix of it (つき|あう) */
      Best best{0.0, {}, {}};
      for (size_t L = std::min<size_t>(10, text.size() - i); L >= 2; --L) {
        const std::u32string src = text.substr(i, L);
        bool hira = true;
        for (char32_t c : src) hira = hira && IsHira(c);
        if (!hira) continue;
        if (p_.word_bounds && known_longer) break;
        if (p_.word_bounds && dict_->IsWord(src)) known_longer = true;
        if (KeepKana(src) || (p_.word_bounds && crosses(i, L))) continue;
        std::vector<std::u32string> cands;
        if (const auto* e = dict_->Find(src)) {
          /* common words only: a rare reading match is usually a piece of
           * another word or a grammatical sequence (cost: Mozc, lower = commoner) */
          if (!e->empty() && e->front().cost <= p_.max_cost)
            for (size_t c = 0; c < e->size() && c < 3; ++c) cands.push_back((*e)[c].surface);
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
            best = Best{g, src, dst};
            found = true;
          }
        }
        if (found && gains.size() > 1 && !(sit != seen.end() && sit->second.count(best.dst))) {
          std::sort(gains.begin(), gains.end());
          if (best.gain - gains[gains.size() - 2] < p_.ambiguity) found = false; /* no clear winner */
        }
        if (found) break;
      }
      if (!found) {
        ++i;
        continue;
      }
      const auto* e = dict_->Find(best.src);
      const bool dominant = e && !e->empty() && e->front().surface == best.dst;
      const auto sit = seen.find(best.src);
      const bool in_window = sit != seen.end() && sit->second.count(best.dst);
      if (!dominant && !in_window) {
        /* LFM prefers a rarer spelling (ひきょう -> 秘境): the user decides */
        out.suggestions.push_back({U32ToUtf8(best.src), U32ToUtf8(best.dst), best.gain});
        i += best.src.size();
        continue;
      }
      out.applied.push_back({U32ToUtf8(best.src), U32ToUtf8(best.dst), best.gain});
      text = text.substr(0, i) + best.dst + text.substr(i + best.src.size());
      i += best.dst.size();
    }
    text8 = U32ToUtf8(text);
  }
  out.text = text8;
  if (p_.window > 0) {
    window_.push_back(text8);
    while (window_.size() > static_cast<size_t>(p_.window)) window_.pop_front();
  }
  return out;
}

}  // namespace sherpa_embed_asr
