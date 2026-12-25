/**
 * @file homophone.cpp
 * @brief Dynamic masked estimation for same-reading spellings (docs/HOMOPHONE.md).
 */
#include "sherpa_embed_asr/homophone.hpp"
#include "text_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {
constexpr char32_t kNgramBos = 0x02; /* NgramScorer's sentence start */

}  // namespace

void HomophoneSession::Clear() {
  texts_.clear();
  items_.clear();
  bonus_.clear();
}

std::string HomophoneSession::Evidence() const {
  std::string out;
  for (const auto& r : bonus_)
    for (const auto& s : r.second) out += U32ToUtf8(r.first) + "\t" + U32ToUtf8(s.first) + "\t" + FormatFixed(s.second, 3) + "\n";
  return out;
}

int32_t HomophoneSession::AddEvidence(const std::string& lines) {
  int32_t n = 0;
  size_t p = 0;
  while (p < lines.size()) {
    size_t e = lines.find('\n', p);
    if (e == std::string::npos) e = lines.size();
    const std::string line = lines.substr(p, e - p);
    p = e + 1;
    const size_t a = line.find('\t'), b = a == std::string::npos ? a : line.find('\t', a + 1);
    if (b == std::string::npos) continue;
    const double v = ParseLeadingDouble(std::string_view(line).substr(b + 1));
    if (!(v > 0.0)) continue;
    double& x = bonus_[Utf8ToU32(line.substr(0, a))][Utf8ToU32(line.substr(a + 1, b - a - 1))];
    x = std::min(p_.max_bonus, std::max(x, v));
    ++n;
  }
  if (n > 0)
    for (Item& it : items_) it.stale = true;
  return n;
}

std::vector<double> HomophoneSession::MaskProbs(const std::u32string& left, const std::vector<std::u32string>& options,
                                                const std::u32string& right, const std::string& reading) const {
  std::vector<double> ll(options.size(), 0.0);
  const auto bit = reading.empty() ? bonus_.end() : bonus_.find(Utf8ToU32(reading));
  for (size_t i = 0; i < options.size(); ++i) {
    if (lm_ && lm_->Loaded()) {
      std::u32string u;
      u.push_back(kNgramBos);
      u += left + options[i] + right;
      ll[i] = lm_->LogLikU32(u, 1);
    }
    if (bit != bonus_.end()) {
      const auto it = bit->second.find(options[i]);
      if (it != bit->second.end()) ll[i] += it->second;
    }
  }
  const double top = options.empty() ? 0.0 : *std::max_element(ll.begin(), ll.end());
  double z = 0.0;
  for (double x : ll) z += std::exp(x - top);
  for (double& x : ll) x = std::exp(x - top) / z;
  return ll;
}

std::vector<double> HomophoneSession::Probs(const Item& it) const {
  const std::u32string& t = texts_.at(it.final_id);
  const size_t c = static_cast<size_t>(std::max(0, p_.context));
  const size_t a = it.at > c ? it.at - c : 0;
  const size_t e = std::min(t.size(), it.at + it.len + c);
  return MaskProbs(t.substr(a, it.at - a), it.options, t.substr(it.at + it.len, e - it.at - it.len),
                   U32ToUtf8(it.reading));
}

void HomophoneSession::Apply(Item* it, const std::u32string& text) {
  std::u32string& t = texts_[it->final_id];
  t = t.substr(0, it->at) + text + t.substr(it->at + it->len);
  const int64_t delta = static_cast<int64_t>(text.size()) - static_cast<int64_t>(it->len);
  for (Item& o : items_) {
    if (o.final_id != it->final_id) continue;
    o.stale = true;
    if (o.at > it->at) o.at = static_cast<size_t>(static_cast<int64_t>(o.at) + delta);
  }
  it->len = text.size();
  it->current = text;
  if (std::find(it->options.begin(), it->options.end(), text) == it->options.end()) it->options.push_back(text);
}

HomophoneChoice HomophoneSession::View(const Item& it) const {
  HomophoneChoice c;
  c.id = it.id;
  c.final_id = it.final_id;
  c.at = it.at;
  c.len = it.len;
  c.reading = U32ToUtf8(it.reading);
  c.current = U32ToUtf8(it.current);
  const std::vector<double> p = Probs(it);
  for (size_t i = 0; i < it.options.size(); ++i) c.options.push_back({U32ToUtf8(it.options[i]), p[i]});
  std::stable_sort(c.options.begin(), c.options.end(),
                   [](const HomophoneOption& a, const HomophoneOption& b) { return a.prob > b.prob; });
  return c;
}

void HomophoneSession::Settle(std::map<int64_t, HomophoneUpdate>* updates) {
  /* a decision changes the context of its neighbours: repeat until stable.
   * Only points whose text or evidence changed are estimated again: a long
   * meeting's waiting points would otherwise all be scored for every final */
  for (int round = 0; round < 8; ++round) {
    bool changed = false;
    for (Item& it : items_) {
      if (!it.pending || !it.stale) continue;
      it.stale = false;
      const std::vector<double> p = Probs(it);
      const size_t top = static_cast<size_t>(std::max_element(p.begin(), p.end()) - p.begin());
      /* the user's picks for this reading back the top spelling? */
      const auto b = bonus_.find(it.reading);
      const bool backed = b != bonus_.end() && b->second.find(it.options[top]) != b->second.end();
      if (p[top] < (backed ? p_.auto_prob : p_.confirm_prob)) continue;
      if (it.options[top] != it.current) {
        if (!backed) continue; /* a change needs the user's evidence */
        HomophoneUpdate& u = (*updates)[it.final_id];
        if (u.before.empty()) {
          u.final_id = it.final_id;
          u.before = U32ToUtf8(texts_[it.final_id]);
        }
        Apply(&it, it.options[top]);
        u.choices.push_back(it.id);
        changed = true;
      }
      it.pending = false;
    }
    if (!changed) break;
  }
  for (auto& kv : *updates) kv.second.text = U32ToUtf8(texts_[kv.first]);
}

std::string HomophoneSession::AddFinal(int64_t final_id, const SeibunkaOutput& normalized) {
  texts_[final_id] = Utf8ToU32(normalized.text);
  for (const SeibunkaChoice& c : normalized.choices) {
    Item it;
    it.id = ++next_id_;
    it.final_id = final_id;
    it.at = c.at;
    it.len = c.len;
    it.reading = Utf8ToU32(c.reading);
    it.current = Utf8ToU32(c.current);
    it.options.push_back(it.reading);
    for (const std::string& o : c.options) {
      const std::u32string w = Utf8ToU32(o);
      if (std::find(it.options.begin(), it.options.end(), w) == it.options.end()) it.options.push_back(w);
    }
    if (std::find(it.options.begin(), it.options.end(), it.current) == it.options.end()) it.options.push_back(it.current);
    /* a homophone: two or more spellings besides the kana. One spelling
     * against its kana is a matter of style, not asked */
    size_t spellings = 0;
    for (const auto& o : it.options) spellings += o != it.reading ? 1 : 0;
    if (spellings < 2) continue;
    items_.push_back(std::move(it));
  }
  std::map<int64_t, HomophoneUpdate> updates;
  Settle(&updates); /* earlier picks decide what they can; the rest stays pending */
  /* bounded memory: the oldest final with nothing pending goes (one that waits for a pick stays: it
   * must not keep all the others) */
  if (texts_.size() > 4096) {
    std::unordered_set<int64_t> waiting;
    for (const Item& i : items_)
      if (i.pending) waiting.insert(i.final_id);
    for (auto old = texts_.begin(); old != texts_.end() && old->first != final_id; ++old)
      if (!waiting.count(old->first)) {
        Forget(old->first);
        break;
      }
  }
  return U32ToUtf8(texts_[final_id]);
}

void HomophoneSession::Forget(int64_t final_id) {
  items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Item& i) { return i.final_id == final_id; }),
               items_.end());
  texts_.erase(final_id);
}

std::vector<HomophoneUpdate> HomophoneSession::Choose(int64_t choice_id, const std::string& text, std::string* err) {
  std::vector<HomophoneUpdate> out;
  const auto pos = std::find_if(items_.begin(), items_.end(), [&](const Item& i) { return i.id == choice_id; });
  const std::u32string pick = Utf8ToU32(text);
  if (pos == items_.end() || !pos->pending || pick.empty()) {
    if (err) *err = pick.empty() ? "empty text" : "no pending choice with that id";
    return out;
  }
  HomophoneUpdate first;
  first.final_id = pos->final_id;
  first.before = U32ToUtf8(texts_[pos->final_id]);
  first.by_user = true;
  first.choices.push_back(pos->id);
  if (pick != pos->current) Apply(&*pos, pick);
  pos->pending = false;
  double& b = bonus_[pos->reading][pick];
  b = std::min(p_.max_bonus, b + p_.user_bonus);
  for (Item& it : items_)
    if (it.reading == pos->reading) it.stale = true;
  const int64_t first_final = first.final_id;
  std::map<int64_t, HomophoneUpdate> updates;
  Settle(&updates);
  /* the picked final: one update with everything settled in it */
  const auto same = updates.find(first_final);
  if (same != updates.end()) {
    first.choices.insert(first.choices.end(), same->second.choices.begin(), same->second.choices.end());
    updates.erase(same);
  }
  first.text = U32ToUtf8(texts_[first_final]);
  out.push_back(std::move(first));
  for (auto& kv : updates) out.push_back(std::move(kv.second));
  return out;
}

std::vector<HomophoneChoice> HomophoneSession::Pending() const {
  std::vector<HomophoneChoice> out;
  for (const Item& it : items_)
    if (it.pending) out.push_back(View(it));
  return out;
}

std::vector<HomophoneChoice> HomophoneSession::PendingOf(int64_t final_id) const {
  std::vector<HomophoneChoice> out;
  for (const Item& it : items_)
    if (it.pending && it.final_id == final_id) out.push_back(View(it));
  return out;
}

std::string HomophoneSession::Text(int64_t final_id) const {
  const auto it = texts_.find(final_id);
  return it == texts_.end() ? std::string() : U32ToUtf8(it->second);
}

std::string HomophoneSession::Json(const std::vector<HomophoneChoice>& choices) {
  std::string js = "[";
  char buf[96];
  for (size_t i = 0; i < choices.size(); ++i) {
    const HomophoneChoice& c = choices[i];
    std::snprintf(buf, sizeof(buf), "{\"id\":%lld,\"final\":%lld,\"at\":%zu,\"len\":%zu", static_cast<long long>(c.id),
                  static_cast<long long>(c.final_id), c.at, c.len);
    js += (i ? "," : "") + std::string(buf) + ",\"reading\":" + JsonQuote(c.reading) + ",\"current\":" +
          JsonQuote(c.current) + ",\"options\":[";
    for (size_t k = 0; k < c.options.size(); ++k)
      js += (k ? "," : "") + std::string("{\"text\":") + JsonQuote(c.options[k].text) +
            ",\"p\":" + FormatFixed(c.options[k].prob, 4) + "}";
    js += "]}";
  }
  return js + "]";
}

std::string HomophoneSession::Marked(int64_t final_id) const {
  const auto t = texts_.find(final_id);
  if (t == texts_.end()) return {};
  std::vector<const Item*> its;
  for (const Item& it : items_)
    if (it.pending && it.final_id == final_id) its.push_back(&it);
  std::sort(its.begin(), its.end(), [](const Item* a, const Item* b) { return a->at < b->at; });
  std::u32string out;
  size_t pos = 0;
  for (const Item* it : its) {
    out += t->second.substr(pos, it->at - pos);
    const HomophoneChoice v = View(*it);
    out += U'[';
    for (const auto& o : v.options) out += Utf8ToU32(o.text) + U'/';
    out += U"other]";
    pos = it->at + it->len;
  }
  out += t->second.substr(pos);
  return U32ToUtf8(out);
}

}  // namespace sherpa_embed_asr
