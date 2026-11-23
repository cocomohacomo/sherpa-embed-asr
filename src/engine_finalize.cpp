/**
 * @file engine_finalize.cpp
 * @brief Engine: utterance decode, speaker labeling and split, final / speaker / turn / relabel events, the finalization queue hooks.
 */
#include <optional>
#include "engine_impl.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"

namespace sherpa_embed_asr {

namespace {
/* RMS of the loudest 20 ms frame (is there sound at all) */
thread_local bool tl_speaker_piece = false;
struct FinalContext {
  const float* audio = nullptr;
  int32_t n = 0;
  const std::vector<float>* before = nullptr;
};
thread_local FinalContext tl_job; /* the final being finalized on this thread */
thread_local bool tl_partial_decode = false; /* audit_log: partial decodes are not logged */
double LoudestFrameRms(const float* audio, int32_t n) {
  const int32_t fr = static_cast<int32_t>(0.02 * kSampleRate);
  double best = 0.0;
  for (int32_t i = 0; i + fr <= n; i += fr) {
    double e = 0.0;
    for (int32_t k = 0; k < fr; ++k) e += static_cast<double>(audio[i + k]) * audio[i + k];
    best = std::max(best, e / fr);
  }
  return std::sqrt(best);
}
/* longest common subsequence of two short strings */
size_t LcsLength(const std::u32string& a, const std::u32string& b) {
  std::vector<size_t> row(b.size() + 1, 0);
  for (char32_t ca : a) {
    size_t diag = 0;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t up = row[j];
      row[j] = ca == b[j - 1] ? diag + 1 : std::max(row[j], row[j - 1]);
      diag = up;
    }
  }
  return row[b.size()];
}
}  // namespace

thread_local const std::string* tl_partial_hot = nullptr;
thread_local const std::string* tl_extra_hot = nullptr;

std::string PartialHotwords(const std::deque<StreamStatePartialHyp>& hist, int64_t from, int64_t to, double score,
                            const std::unordered_set<char32_t>& vocab) {
  (void)vocab;
  if (score <= 0.0 || hist.empty()) return {};
  std::vector<std::u32string> runs;
  auto add = [&](const std::u32string& r) {
    if (r.size() < 2 || runs.size() >= 16) return;
    for (const std::u32string& o : runs)
      if (o.find(r) != std::u32string::npos) return; /* inside a run already kept */
    runs.push_back(r);
  };
  const double sr = kSampleRate;
  /* the newest partials first: they saw the most of the utterance */
  for (auto h = hist.rbegin(); h != hist.rend(); ++h) {
    if (h->chars.size() != h->times.size()) continue;
    std::u32string run;
    for (size_t i = 0; i < h->chars.size(); ++i) {
      const int64_t at = h->origin + static_cast<int64_t>(h->times[i] * sr);
      const char32_t c = h->chars[i];
      const bool mark = c == U'、' || c == U'。' || c == U'？' || c == U'！' || c == U' ' || c == U'　';
      if (at < from || at >= to || mark) {
        add(run);
        run.clear();
        continue;
      }
      run += c;
    }
    add(run);
  }
  std::string out;
  for (const std::u32string& r : runs) out += (out.empty() ? "" : "\n") + U32ToUtf8(r);
  return out;
}

namespace {
/* LCS alignment of a and b: in_a[i] / in_b[j] true when matched */
size_t LcsMatch(const std::u32string& a, const std::u32string& b, std::vector<bool>* in_a, std::vector<bool>* in_b) {
  const size_t n = a.size(), m = b.size();
  std::vector<std::vector<uint16_t>> L(n + 1, std::vector<uint16_t>(m + 1, 0));
  for (size_t i = n; i-- > 0;)
    for (size_t j = m; j-- > 0;)
      L[i][j] = a[i] == b[j] ? static_cast<uint16_t>(L[i + 1][j + 1] + 1) : std::max(L[i + 1][j], L[i][j + 1]);
  if (in_a) in_a->assign(n, false);
  if (in_b) in_b->assign(m, false);
  size_t i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] == b[j]) {
      if (in_a) (*in_a)[i] = true;
      if (in_b) (*in_b)[j] = true;
      ++i;
      ++j;
    } else if (L[i + 1][j] >= L[i][j + 1]) {
      ++i;
    } else {
      ++j;
    }
  }
  return L[0][0];
}
}  // namespace

void Engine::RestoreFromPartials(const float* audio, int32_t n, double lead, double tail, std::string* text,
                                 std::vector<float>* char_times, std::vector<AsrToken>* tokens, double* wall_sec) {
  const double score = impl_->opt.asr_partial_hotword_score;
  if (score <= 0.0 || !tl_partial_hot || tl_partial_hot->empty()) return;
  const std::u32string fin = Utf8ToU32(*text);
  if (fin.size() > 400) return; /* the alignment is quadratic */
  std::vector<std::u32string> runs;
  {
    size_t pos = 0;
    while (pos <= tl_partial_hot->size()) {
      size_t end = tl_partial_hot->find('\n', pos);
      if (end == std::string::npos) end = tl_partial_hot->size();
      std::u32string r = Utf8ToU32(tl_partial_hot->substr(pos, end - pos));
      if (r.size() >= 3 && r.size() <= 400) runs.push_back(std::move(r));
      pos = end + 1;
    }
  }
  /* the parts of each partial the final has not got (3+ chars), with 2
   * characters of context each side to anchor them */
  std::vector<std::u32string> lost;
  size_t lost_chars = 0;
  for (const std::u32string& r : runs) {
    std::vector<bool> in_r;
    LcsMatch(r, fin, &in_r, nullptr);
    for (size_t i = 0; i < r.size();) {
      if (in_r[i]) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j < r.size() && !in_r[j]) ++j;
      if (j - i >= 3) {
        const size_t a = i >= 2 ? i - 2 : 0, b = std::min(r.size(), j + 2);
        const std::u32string p = r.substr(a, b - a);
        if (std::find(lost.begin(), lost.end(), p) == lost.end() && lost.size() < 8) {
          lost.push_back(p);
          lost_chars += j - i;
        }
      }
      i = j;
    }
  }
  if (lost.empty()) return;
  std::string hot;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    if (!impl_->asr_beam) return; /* greedy search: no hotwords */
    for (const std::u32string& p : lost) {
      const std::string line = TermDictionaryNative::HotwordLine(p, score, 0.0, impl_->token_chars);
      if (!line.empty()) hot += (hot.empty() ? "" : "\n") + line;
    }
  }
  if (hot.empty()) return;
  double wall2 = 0.0;
  std::vector<float> times2;
  std::vector<AsrToken> tokens2;
  std::string text2;
  {
    struct ExtraGuard {
      explicit ExtraGuard(const std::string* h) : prev(tl_extra_hot) { tl_extra_hot = h; }
      ~ExtraGuard() { tl_extra_hot = prev; }
      const std::string* prev;
    } guard(&hot);
    text2 = RunAsrOnce(audio, n, lead, tail, &wall2, char_times ? &times2 : nullptr, tokens ? &tokens2 : nullptr,
                       nullptr);
  }
  *wall_sec += wall2;
  /* taken only when it keeps the final (at most 1 character lost) and what it
   * adds is partial text, no more than was lost (+2): a boost that made the
   * decoder repeat or invent is refused */
  const std::u32string next = Utf8ToU32(text2);
  if (next.size() > 400) return;
  std::vector<bool> in_next;
  const size_t common = LcsMatch(fin, next, nullptr, &in_next);
  const size_t dropped = fin.size() - common, added = next.size() - common;
  bool ok = dropped <= 1 && added >= 2 && added <= lost_chars + 2;
  for (size_t i = 0; ok && i < next.size();) {
    if (in_next[i]) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < next.size() && !in_next[j]) ++j;
    const std::u32string span = next.substr(i, j - i);
    bool seen = false;
    for (const std::u32string& r : runs) seen = seen || r.find(span) != std::u32string::npos;
    ok = seen;
    i = j;
  }
  if (Auditing()) {
    std::string b = "\"ok\":" + std::string(ok ? "1" : "0") + ",\"lost\":" + std::to_string(lost_chars) +
                    ",\"added\":" + std::to_string(added) + ",\"dropped\":" + std::to_string(dropped) + ",\"text\":\"";
    Audit("partial_restore", b + text2 + "\"");
  }
  if (!ok) return;
  ++stats_partial_restores_;
  text->swap(text2);
  if (char_times) char_times->swap(times2);
  if (tokens) tokens->swap(tokens2);
}


std::string Engine::RunAsr(const float* audio, int32_t n, double* wall_sec,
                           std::vector<float>* char_times, std::vector<AsrToken>* tokens, bool partial,
                           std::string* lang, bool cut_start, const std::vector<float>* before) {
  if (lang) lang->clear();
  tl_partial_decode = partial;
  if (!before && audio == tl_job.audio && n == tl_job.n) before = tl_job.before;
  /* a final that starts at a commit cut, in speech: more silence in front
   * (the decoder drops a first phrase that starts at once; docs/CER_TARGET.md) */
  const double lead = std::max(std::max(0.0, impl_->opt.asr_lead_pad_sec),
                               cut_start && !partial ? impl_->opt.asr_cut_lead_sec : 0.0);
  const double tail = std::max(0.0, impl_->opt.asr_tail_pad_sec);
  double gap = 0.0, first = 0.0, mean_lp = 0.0;
  /* partials follow the language of the last final: an English speaker's
   * partials are not shown as garbled Japanese while they talk */
  const int sticky = partial ? last_lang_idx_.load() : -1;
  if (sticky >= 0 && sticky < static_cast<int>(impl_->langs.size()) && impl_->langs[static_cast<size_t>(sticky)].rec) {
    const auto& L = impl_->langs[static_cast<size_t>(sticky)];
    if (lang) *lang = L.lang;
    return RunAsrOnce(audio, n, lead, 0.0, wall_sec, char_times, tokens, &gap, &first, &mean_lp, L.rec.get());
  }
  /* two speakers in one final: the decoder follows one voice and drops the
   * other's phrase; each speaker's piece is decoded on its own (COVERAGE.md) */
  const double split_sec = impl_->opt.asr_speaker_split_sec;
  if (!partial && !tl_speaker_piece && split_sec > 0.0 && diarizer_ && diarizer_->SegmentationLoaded() &&
      n >= static_cast<int32_t>(2 * split_sec * kSampleRate)) {
    /* heard with the voice before the final as context: a final's own few
     * seconds rarely show the change (the segmentation model needs context) */
    std::vector<int32_t> cuts;
    const int32_t min_piece = static_cast<int32_t>(split_sec * kSampleRate);
    if (before && !before->empty()) {
      std::vector<float> ctx(*before);
      const int32_t off = static_cast<int32_t>(ctx.size());
      ctx.insert(ctx.end(), audio, audio + n);
      for (int32_t c : diarizer_->SpeakerChanges(ctx.data(), static_cast<int32_t>(ctx.size()), 1))
        if (c - off >= min_piece && n - (c - off) >= min_piece && (cuts.empty() || c - off - cuts.back() >= min_piece))
          cuts.push_back(c - off);
    } else {
      cuts = diarizer_->SpeakerChanges(audio, n, min_piece);
    }
    if (!cuts.empty()) {
      ++stats_speaker_splits_;
      std::string all;
      std::vector<int32_t> bounds{0};
      bounds.insert(bounds.end(), cuts.begin(), cuts.end());
      bounds.push_back(n);
      tl_speaker_piece = true;
      for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const int32_t a = bounds[i], b = bounds[i + 1];
        std::vector<float> t;
        std::vector<AsrToken> k;
        std::string l;
        std::string piece = RunAsr(audio + a, b - a, wall_sec, char_times ? &t : nullptr, tokens ? &k : nullptr,
                                   false, i == 0 ? lang : &l, i == 0 ? cut_start : true);
        const float off = static_cast<float>(a) / static_cast<float>(kSampleRate);
        if (char_times) for (float x : t) char_times->push_back(x + off);
        if (tokens) for (AsrToken& x : k) { x.t += off; tokens->push_back(std::move(x)); }
        all += piece;
      }
      tl_speaker_piece = false;
      if (Auditing()) Audit("speaker_split", "\"pieces\":" + std::to_string(bounds.size() - 1));
      return all;
    }
  }
  std::string text = RunAsrOnce(audio, n, lead, tail, wall_sec, char_times, tokens, &gap, &first, &mean_lp);
  if (!partial && !impl_->langs.empty()) {
    std::string chosen;
    RouteLanguage(audio, n, mean_lp, &text, char_times, tokens, wall_sec, &chosen);
    last_lang_idx_ = -1;
    for (size_t i = 0; i < impl_->langs.size(); ++i)
      if (impl_->langs[i].lang == chosen) last_lang_idx_ = static_cast<int>(i);
    if (lang) *lang = chosen;
    if (!chosen.empty()) return text; /* another language: its own text, no Japanese guards */
  }
  if (!partial) RestoreDroppedHead(audio, n, first, 0, &text, char_times, tokens, wall_sec);
  /* Deletion guard (docs/CER_TARGET.md): the decoder can drop a whole
   * phrase of a final — at its start when the cut lands in speech (no token
   * for seconds) or all of it when the cut ends right after speech (far
   * too few characters). Such a final is decoded again with more silence
   * around it; the longer text wins. */
  const double sec = static_cast<double>(n) / kSampleRate;
  const double min_cps = impl_->opt.asr_redecode_min_cps;
  const double max_gap = impl_->opt.asr_redecode_gap_sec;
  const bool sparse = min_cps > 0.0 && sec >= 1.5 && ShortTextLength(text) < min_cps * sec;
  const bool hole = max_gap > 0.0 && gap >= max_gap;
  /* nothing decoded from audio with speech in it (a piece cut right after a
   * phrase, with no trailing silence, decodes to nothing): the gap rule
   * cannot see it (no tokens) */
  const bool empty = impl_->opt.asr_redecode_empty && ShortTextLength(text) == 0 && sec >= 0.3 &&
                     LoudestFrameRms(audio, n) >= 0.006;
  if (!partial && (sparse || hole || empty)) {
    double wall2 = 0.0, gap2 = 0.0;
    std::vector<float> times2;
    std::vector<AsrToken> tokens2;
    std::string text2 = RunAsrOnce(audio, n, std::max(lead, 1.0), tail + 0.3, &wall2, char_times ? &times2 : nullptr,
                                   tokens ? &tokens2 : nullptr, &gap2);
    *wall_sec += wall2;
    ++stats_redecodes_;
    if (ShortTextLength(text2) > ShortTextLength(text)) {
      text.swap(text2);
      if (char_times) char_times->swap(times2);
      if (tokens) tokens->swap(tokens2);
    }
  }
  if (!partial) RestoreFromPartials(audio, n, lead, tail, &text, char_times, tokens, wall_sec);
  if (!partial) RestoreHoles(audio, n, &text, char_times, tokens, wall_sec);
  return text;
}

void Engine::RestoreHoles(const float* audio, int32_t n, std::string* text, std::vector<float>* char_times,
                          std::vector<AsrToken>* tokens, double* wall_sec) {
  const double min_sec = impl_->opt.asr_hole_sec;
  if (min_sec <= 0.0 || !char_times || n <= 0) return;
  std::u32string chars = Utf8ToU32(*text);
  if (chars.size() != char_times->size()) return; /* not plain text: no positions */
  const double sr = kSampleRate;
  const int32_t fr = static_cast<int32_t>(0.02 * sr);
  const int32_t nf = n / fr;
  if (nf < 10) return;
  std::vector<double> rms(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double e = 0.0;
    for (int32_t k = 0; k < fr; ++k) e += static_cast<double>(audio[f * fr + k]) * audio[f * fr + k];
    rms[static_cast<size_t>(f)] = std::sqrt(e / fr);
  }
  std::vector<double> sorted = rms;
  std::sort(sorted.begin(), sorted.end());
  const double floor = sorted[sorted.size() / 10], peak = sorted.back();
  /* sound: 10 dB over the final's own floor, at most 40 dB under its peak,
   * and not near digital silence */
  const double thr = std::max({floor * 3.16, peak * 0.01, 0.0018});
  /* frames a character accounts for: from a little before its start to
   * where the next one usually begins (a long vowel stays covered) */
  std::vector<char> covered(static_cast<size_t>(nf), 0);
  for (float t : *char_times) {
    const int32_t f0 = std::max(0, static_cast<int32_t>((t - 0.15) / 0.02));
    const int32_t f1 = std::min(nf, static_cast<int32_t>((t + 0.45) / 0.02) + 1);
    for (int32_t f = f0; f < f1; ++f) covered[static_cast<size_t>(f)] = 1;
  }
  struct Run { int32_t a, b; };
  std::vector<Run> runs; /* sound no character accounts for */
  const int32_t bridge = 6; /* 0.12 s */
  auto open = [&](int32_t f) { return rms[static_cast<size_t>(f)] >= thr && !covered[static_cast<size_t>(f)]; };
  for (int32_t f = 0; f < nf;) {
    if (!open(f)) { ++f; continue; }
    int32_t a = f, b = f + 1, quiet = 0;
    for (int32_t g = f + 1; g < nf; ++g) {
      if (covered[static_cast<size_t>(g)]) break;
      if (rms[static_cast<size_t>(g)] >= thr) { b = g + 1; quiet = 0; }
      else if (++quiet > bridge) break;
    }
    runs.push_back({a, b});
    f = b + 1;
  }
  int restored = 0;
  for (const Run& r : runs) {
    if (restored >= 4) break;
    const double s = r.a * 0.02, e = r.b * 0.02;
    if (e - s < min_sec) continue;
    const double w0 = std::max(0.0, s - 0.25), w1 = std::min(n / sr, e + 0.25);
    const int32_t i0 = static_cast<int32_t>(w0 * sr), i1 = static_cast<int32_t>(w1 * sr);
    double w = 0.0, gap = 0.0;
    std::vector<float> times;
    std::vector<AsrToken> toks;
    std::string piece = RunAsrOnce(audio + i0, i1 - i0, std::max(0.5, impl_->opt.asr_lead_pad_sec), 0.3, &w, &times,
                                   tokens ? &toks : nullptr, &gap);
    *wall_sec += w;
    std::u32string p = Utf8ToU32(piece);
    if (ShortTextLength(piece) < 2 || p.size() != times.size()) continue;
    /* where it goes, by time; the window's edges can repeat a neighbour's chars */
    size_t at = 0;
    while (at < char_times->size() && (*char_times)[at] < s) ++at;
    {
      /* one or two stray chars left alone before the hole are the start of
       * what follows it (そ…[hole]…れ以外 is それ以外): go in front of them */
      size_t k = 0;
      while (k < 2 && at > k && (*char_times)[at - k - 1] >= (*char_times)[at - 1] - 0.3f) ++k;
      const bool alone = k > 0 && (at == k || (*char_times)[at - k] - (*char_times)[at - k - 1] >= 0.5f);
      const bool more = alone && at < char_times->size() && (*char_times)[at] - (*char_times)[at - 1] >= 0.8f;
      if (more) at -= k;
    }
    size_t cut_l = 0, cut_r = 0;
    for (size_t k = std::min<size_t>({3, p.size(), at}); k >= 1 && !cut_l; --k)
      if (chars.compare(at - k, k, p, 0, k) == 0) cut_l = k;
    for (size_t k = std::min<size_t>({3, p.size() - cut_l, chars.size() - at}); k >= 1 && !cut_r; --k)
      if (chars.compare(at, k, p, p.size() - k, k) == 0) cut_r = k;
    if (cut_l + cut_r >= p.size()) continue;
    const std::u32string ins = p.substr(cut_l, p.size() - cut_l - cut_r);
    {
      /* already there next to the place (a long vowel heard twice) */
      const size_t lo = at > 8 ? at - 8 : 0;
      const std::u32string near = chars.substr(lo, std::min<size_t>(chars.size() - lo, at - lo + 8));
      if (ins.size() <= 3 && near.find(ins) != std::u32string::npos) continue;
      /* the same words read again (the char times missed them: こじゃんと
       * heard as おじゃんと next to it): most of it is already beside it */
      const size_t wlo = at > ins.size() + 4 ? at - ins.size() - 4 : 0;
      const size_t whi = std::min(chars.size(), at + ins.size() + 4);
      if (LcsLength(ins, chars.substr(wlo, whi - wlo)) * 10 >= ins.size() * 6) continue;
    }
    std::vector<float> ins_t(times.begin() + static_cast<std::ptrdiff_t>(cut_l),
                             times.begin() + static_cast<std::ptrdiff_t>(p.size() - cut_r));
    for (float& t : ins_t) t += static_cast<float>(w0);
    chars.insert(at, ins);
    char_times->insert(char_times->begin() + static_cast<std::ptrdiff_t>(at), ins_t.begin(), ins_t.end());
    if (tokens) {
      size_t ta = 0;
      while (ta < tokens->size() && (*tokens)[ta].t < s) ++ta;
      for (AsrToken& t : toks) t.t += w0;
      tokens->insert(tokens->begin() + static_cast<std::ptrdiff_t>(ta), toks.begin(), toks.end());
    }
    ++restored;
    ++stats_hole_restores_;
    if (Auditing()) {
      char b[96];
      std::snprintf(b, sizeof b, "\"t0\":%.3f,\"t1\":%.3f,\"text\":\"", s, e);
      Audit("hole", b + U32ToUtf8(ins) + "\"");
    }
  }
  if (restored) *text = U32ToUtf8(chars);
}

void Engine::RouteLanguage(const float* audio, int32_t n, double main_lp, std::string* text,
                           std::vector<float>* char_times, std::vector<AsrToken>* tokens, double* wall_sec,
                           std::string* lang) {
  /* the main model sure of itself (mean token log-prob): no other decode */
  /* short finals are mostly interjections the main model doubts (うわ -> WELL) */
  if (main_lp >= impl_->opt.language_route_logprob ||
      n < static_cast<int32_t>(impl_->opt.language_route_min_sec * kSampleRate))
    return;
  const double lead = std::max(0.0, impl_->opt.asr_lead_pad_sec);
  double best = main_lp + impl_->opt.language_route_margin;
  for (const auto& L : impl_->langs) {
    if (!L.rec) continue;
    double w = 0.0, gap = 0.0, first = 0.0, lp = 0.0;
    std::vector<float> times;
    std::vector<AsrToken> toks;
    std::string t = RunAsrOnce(audio, n, lead, 0.0, &w, char_times ? &times : nullptr, tokens ? &toks : nullptr, &gap,
                               &first, &lp, L.rec.get());
    *wall_sec += w;
    ++stats_language_decodes_;
    if (lp > best && lp >= impl_->opt.language_route_min_logprob && !TrimAscii(t).empty()) {
      best = lp;
      *text = std::move(t);
      if (char_times) char_times->swap(times);
      if (tokens) tokens->swap(toks);
      if (lang) *lang = L.lang;
    }
  }
}

std::string Engine::PostprocessLang(const std::string& raw, const std::string& lang) const {
  /* the post-processing set of a language without the Japanese stages:
   * spaces tidied, sentence case and a closing period for scripts with case
   * (the Zipformer English models write upper case without punctuation) */
  std::string t;
  bool space = false;
  for (char c : TrimAscii(raw)) {
    if (c == ' ') {
      space = !t.empty();
      continue;
    }
    if (space) t += ' ';
    space = false;
    t += c;
  }
  if (t.empty()) return t;
  const auto& L = impl_->LangOf(lang);
  if (L.sentence_case) {
    bool start = true;
    for (char& c : t) {
      const unsigned char u = static_cast<unsigned char>(c);
      if (u >= 'A' && u <= 'Z') c = static_cast<char>(start ? u : u + 32);
      if (u != ' ' && u != '\'') start = false;
    }
    /* I and I'm stay upper case */
    for (size_t i = 0; i < t.size(); ++i)
      if (t[i] == 'i' && (i == 0 || t[i - 1] == ' ') && (i + 1 == t.size() || t[i + 1] == ' ' || t[i + 1] == '\''))
        t[i] = 'I';
  }
  if (L.period && t.back() != '.' && t.back() != '?' && t.back() != '!') t += '.';
  return t;
}

void Engine::RestoreDroppedHead(const float* audio, int32_t n, double first_token, int depth, std::string* text,
                                std::vector<float>* char_times, std::vector<AsrToken>* tokens, double* wall_sec) {
  /* The decoder drops the first phrase of a long segment (no token for
   * seconds, then the text starts mid-segment). A segment begins at speech
   * (VAD onset + pad), so a late first token with sound before it is a hole,
   * not silence: the head is decoded alone, where it is short and reliable. */
  const double max_head = impl_->opt.asr_head_gap_sec;
  if (max_head <= 0.0 || depth >= 3 || text->empty() || first_token < max_head) return;
  const double sr = kSampleRate;
  const int32_t cut = std::min<int32_t>(n, static_cast<int32_t>((first_token - 0.05) * sr));
  if (cut < static_cast<int32_t>(0.4 * sr)) return;
  /* sound in the head? loudest 20 ms frame there against the segment's */
  const int32_t fr = static_cast<int32_t>(0.02 * sr);
  auto peak = [&](int32_t a, int32_t b) {
    double best = 0.0;
    for (int32_t i = a; i + fr <= b; i += fr) {
      double e = 0.0;
      for (int32_t k = 0; k < fr; ++k) e += static_cast<double>(audio[i + k]) * audio[i + k];
      best = std::max(best, std::sqrt(e / fr));
    }
    return best;
  };
  const double head_peak = peak(0, cut), all_peak = peak(0, n);
  if (head_peak < 0.004 || head_peak < 0.1 * all_peak) return;
  double w = 0.0, gap = 0.0, first = 0.0;
  std::vector<float> times;
  std::vector<AsrToken> toks;
  std::string head = RunAsrOnce(audio, cut, std::max(0.0, impl_->opt.asr_lead_pad_sec), 0.3, &w, char_times ? &times : nullptr,
                                tokens ? &toks : nullptr, &gap, &first);
  *wall_sec += w;
  RestoreDroppedHead(audio, cut, first, depth + 1, &head, char_times ? &times : nullptr, tokens ? &toks : nullptr, wall_sec);
  if (ShortTextLength(head) < 2) return;
  ++stats_head_restores_;
  /* the cut can land inside the next word: drop what both ends repeat */
  const std::u32string h = Utf8ToU32(head), m = Utf8ToU32(*text);
  size_t ov = 0;
  for (size_t k = std::min<size_t>({3, h.size(), m.size()}); k >= 1 && !ov; --k)
    if (h.compare(h.size() - k, k, m, 0, k) == 0) ov = k;
  if (ov) head = U32ToUtf8(h.substr(0, h.size() - ov));
  *text = head + *text;
  if (char_times) char_times->insert(char_times->begin(), times.begin(), times.end());
  if (tokens) tokens->insert(tokens->begin(), toks.begin(), toks.end());
}

std::string Engine::RunAsrOnce(const float* audio, int32_t n, double lead_sec_opt, double tail_sec,
                               double* wall_sec, std::vector<float>* char_times, std::vector<AsrToken>* tokens,
                               double* max_gap, double* first_token, double* mean_logprob, const void* recognizer) {
  if (mean_logprob) *mean_logprob = 0.0;
  if (tokens) tokens->clear();
  if (max_gap) *max_gap = 0.0;
  if (first_token) *first_token = 0.0;
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)audio;
  (void)n;
  (void)char_times;
  *wall_sec = 0.0;
  return {};
#else
  /* Zipformer front-end rejects < ~7 fbank frames: pad with silence. */
  const int32_t min_len = static_cast<int32_t>(0.3 * kSampleRate);
  std::vector<float> padded;
  if (n < min_len) {
    padded.assign(audio, audio + n);
    padded.resize(static_cast<size_t>(min_len), 0.f);
    audio = padded.data();
    n = min_len;
  }
  const int32_t lead_n = static_cast<int32_t>(lead_sec_opt * kSampleRate + 0.5);
  const float lead_sec = static_cast<float>(lead_n) / static_cast<float>(kSampleRate);
  const int32_t tail_n = static_cast<int32_t>(tail_sec * kSampleRate + 0.5);
  std::vector<float> lead_padded;
  if (lead_n > 0 || tail_n > 0) {
    lead_padded.assign(static_cast<size_t>(lead_n), 0.f);
    lead_padded.insert(lead_padded.end(), audio, audio + n);
    lead_padded.resize(lead_padded.size() + static_cast<size_t>(tail_n), 0.f);
    audio = lead_padded.data();
    n += lead_n + tail_n;
  }
  const auto w0 = std::chrono::steady_clock::now();
  std::string hot;
  std::shared_ptr<const SherpaOnnxOfflineRecognizer> main_rec;
  const SherpaOnnxOfflineRecognizer* rec = static_cast<const SherpaOnnxOfflineRecognizer*>(recognizer);
  if (!rec) {
    bool beam = false;
    main_rec = impl_->Asr(&hot, &beam); /* held for the decode: a swap cannot free it */
    rec = main_rec.get();
    /* the phrases a final lost that its partials heard (RestoreFromPartials) */
    if (beam && !tl_partial_decode && tl_extra_hot && !tl_extra_hot->empty())
      hot += (hot.empty() ? "" : "\n") + *tl_extra_hot;
  }
  if (!rec) throw std::runtime_error("sherpa-onnx: no recognizer");
  const SherpaOnnxOfflineStream* stream = hot.empty() ? SherpaOnnxCreateOfflineStream(rec)
                                                      : SherpaOnnxCreateOfflineStreamWithHotwords(rec, hot.c_str());
  if (!stream) throw std::runtime_error("sherpa-onnx: cannot create an offline stream");
  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, audio, n);
  SherpaOnnxDecodeOfflineStream(rec, stream);
  const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(stream);
  std::string text = (r && r->text) ? r->text : "";
  if (max_gap && r && r->timestamps && r->count > 0) {
    /* stretches without a token: between tokens and after the last one
     * (the start is not counted: speech may begin late in the segment) */
    const double audio_end = static_cast<double>(n - tail_n) / kSampleRate;
    double prev = std::max(0.0, static_cast<double>(r->timestamps[0]));
    for (int32_t i = 1; i < r->count; ++i) {
      const double t = static_cast<double>(r->timestamps[i]);
      *max_gap = std::max(*max_gap, t - prev);
      prev = t;
    }
    *max_gap = std::max(*max_gap, audio_end - prev - 0.5); /* the last token's own length */
  }
  if (first_token && r && r->timestamps && r->count > 0) {
    /* the first token is often stamped 0 whatever it is: when the second one
     * comes far later, the speech starts there */
    const double t0 = static_cast<double>(r->timestamps[0]);
    const double t1 = r->count > 1 ? static_cast<double>(r->timestamps[1]) : t0;
    *first_token = std::max(0.0, (t1 - t0 >= 1.0 ? t1 : t0) - lead_sec);
  }
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
  if (mean_logprob && r && r->ys_log_probs && r->count > 0) {
    double sum = 0.0;
    for (int32_t i = 0; i < r->count; ++i) sum += r->ys_log_probs[i];
    *mean_logprob = sum / r->count;
  } else if (mean_logprob) {
    *mean_logprob = -99.0; /* nothing heard */
  }
#endif
  bool dropped = false;
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
  if (r && r->ys_log_probs && r->count > 0 && impl_->opt.short_text_min_logprob < 0.0 &&
      ShortTextLength(text) <= impl_->opt.short_text_max_chars && ShortTextLength(text) > 0) {
    double sum = 0.0;
    for (int32_t i = 0; i < r->count; ++i) sum += r->ys_log_probs[i];
    if (sum / r->count < impl_->opt.short_text_min_logprob) {
      if (Auditing() && !tl_partial_decode) {
        char b[96];
        std::snprintf(b, sizeof b, "\"why\":\"short_text\",\"logprob\":%.3f,\"text\":\"", sum / r->count);
        Audit("drop", b + text + "\"");
      }
      text.clear(); /* noise heard as a short word */
      dropped = true;
    }
  }
#endif
  if (char_times && !dropped && r && r->timestamps && r->tokens_arr) {
    std::vector<std::string> toks;
    std::vector<float> ts;
    for (int32_t i = 0; i < r->count; ++i) {
      toks.emplace_back(r->tokens_arr[i] ? r->tokens_arr[i] : "");
      ts.push_back(std::max(0.f, r->timestamps[i] - lead_sec));
    }
    *char_times = CharStartTimes(toks, ts);
  }
  /* python _run_asr_detail tokens: (token, start - lead, logprob) */
  if (tokens && !dropped && r && r->timestamps && r->tokens_arr) {
    const double lead = static_cast<double>(lead_n) / kSampleRate;
    for (int32_t i = 0; i < r->count; ++i) {
      AsrToken t;
      t.text = r->tokens_arr[i] ? r->tokens_arr[i] : "";
      t.t = std::max(0.0, static_cast<double>(r->timestamps[i]) - lead);
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
      if (r->ys_log_probs) {
        t.has_logprob = true;
        t.logprob = r->ys_log_probs[i];
      }
#endif
      tokens->push_back(std::move(t));
    }
  }
  if (r) SherpaOnnxDestroyOfflineRecognizerResult(r);
  SherpaOnnxDestroyOfflineStream(stream);
  *wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  return text;
#endif
}

void Engine::EmitTurns(const std::vector<TurnEventNative>& evs) {
  for (const auto& t : evs) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_TURN;
    ev.text = t.kind.c_str();
    ev.raw_text = t.turn.text.c_str();
    ev.spk_id = t.turn.speaker.c_str();
    ev.t0_sec = ev.speech_t0_sec = t.turn.start;
    ev.t1_sec = ev.speech_t1_sec = t.turn.end;
    ev.turn_index = t.index;
    ev.overlapped = t.turn.overlapped ? 1 : 0;
    ev.backchannel = t.turn.backchannel ? 1 : 0;
    ev.speaker_count = impl_->separate && !SpeakersByVoice() ? static_cast<int32_t>(impl_->gated.size()) : DiarizationSpeakerCount();
    StampUnix(&ev, job_.offset);
    Emit(ev);
  }
}

std::string Engine::PostprocessText(const std::string& raw, const std::vector<float>& times, bool cut_end,
                                    std::vector<DictEdit>* ed) const {
  /* Same order as python _postprocess_text. A snapshot under asr_mu: a
   * settings import swaps the dictionary on the host thread. */
  std::shared_ptr<const TermDictionaryNative> dict_ref;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    dict_ref = impl_->dictionary;
  }
  const TermDictionaryNative& dict = *dict_ref;
  std::string text;
  if (impl_->opt.punctuation == 2 && impl_->punct.Loaded() && !impl_->opt.punct_tidy) {
    text = dict.Apply(impl_->punct.Punctuate(raw, times, cut_end), ed);
  } else if (impl_->opt.punctuation == 2 && impl_->punct.Loaded()) {
    /* symbols kept around the model, wrong commas out (docs/POSTPROCESS.md) */
    const PunctInput in = PreparePunctInput(raw, times);
    std::string p = RestoreKeptMarks(impl_->punct.Punctuate(in.text, in.times, cut_end), in.kept);
    p = TidyMarks(p, correction_ ? correction_->Ngram() : nullptr, impl_->opt.punct_tidy_threshold);
    text = dict.Apply(p, ed);
  }
  else if (impl_->opt.punctuation >= 1 && !cut_end) text = PunctuateRule(dict.Apply(raw, ed));
  else text = dict.Apply(TrimAscii(raw), ed);
  if (impl_->opt.numerals_digits) text = ConvertNumerals(text);
  return text;
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
const SherpaOnnxOfflineRecognizer* Engine::Impl::CreateAsr(const std::string& provider_name, bool beam) const {
  SherpaOnnxOfflineRecognizerConfig c;
  memset(&c, 0, sizeof(c));
  const std::string enc = NativeModelPath(encoder), dec = NativeModelPath(decoder),
                    joi = NativeModelPath(joiner), tok = NativeModelPath(tokens);
  c.model_config.transducer.encoder = enc.c_str();
  c.model_config.transducer.decoder = dec.c_str();
  c.model_config.transducer.joiner = joi.c_str();
  c.model_config.tokens = tok.c_str();
  /* Given, sherpa-onnx does not open the 155 MB encoder an extra time to read
   * the model type from its metadata: recognizer creation 2.3-3.0 s -> 1.1 s. */
  c.model_config.model_type = "transducer";
  c.model_config.num_threads = asr_threads;
  c.model_config.debug = asr_debug ? 1 : 0;
  c.model_config.provider = provider_name.c_str();
  /* sherpa-onnx cannot switch the decoder of a made recognizer (SetConfig
   * keeps greedy search; checked), so beam search needs a new one */
  c.decoding_method = beam ? "modified_beam_search" : "greedy_search";
  c.max_active_paths = std::max<int32_t>(1, opt.max_active_paths);
  c.hotwords_score = opt.hotwords_score;
  c.feat_config.sample_rate = kSampleRate;
  c.feat_config.feature_dim = 80;
  return SherpaOnnxCreateOfflineRecognizer(&c);
}

const SherpaOnnxOfflineRecognizer* Engine::Impl::VerifyRecognizer() {
  if (!verify_wanted) return nullptr;
  std::call_once(verify_once, [this] {
    /* the re-decode recognizer: same model, beam search for hotwords, 1 thread
     * (~246 MB). Only when the finals' recognizer cannot be shared: greedy
     * search (asr_beam_search=0) or correction_share_asr=0. Created here, on
     * the first re-decode (the text worker's lowest-priority thread), so the
     * engine is ready without waiting for it. */
    SherpaOnnxOfflineRecognizerConfig c;
    memset(&c, 0, sizeof(c));
    const std::string enc = NativeModelPath(encoder), dec = NativeModelPath(decoder),
                      joi = NativeModelPath(joiner), tok = NativeModelPath(tokens);
    c.model_config.transducer.encoder = enc.c_str();
    c.model_config.transducer.decoder = dec.c_str();
    c.model_config.transducer.joiner = joi.c_str();
    c.model_config.tokens = tok.c_str();
    c.model_config.model_type = "transducer"; /* no extra encoder load to detect the type */
    c.model_config.num_threads = 1;
    c.model_config.provider = "cpu";
    c.decoding_method = "modified_beam_search";
    c.max_active_paths = 4;
    c.hotwords_score = opt.correction_hotword_score;
    c.feat_config.sample_rate = kSampleRate;
    c.feat_config.feature_dim = 80;
    verify_recognizer = SherpaOnnxCreateOfflineRecognizer(&c);
    std::lock_guard<std::mutex> lock(asr_mu);
    verify_made = verify_recognizer != nullptr;
  });
  return verify_recognizer;
}

#endif
std::vector<AsrToken> Engine::Redecode(const std::vector<float>& audio, const std::string& hotwords) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)audio;
  (void)hotwords;
  return {};
#else
  if (audio.empty()) return {};
  /* the engine's recognizer is already beam search (a dictionary or live
   * hotwords): hear the final again on it instead of making a second one
   * (correction_share_asr). The hotwords are per stream with their own score,
   * so the recognizers' hotwords_score does not matter here. */
  std::shared_ptr<const SherpaOnnxOfflineRecognizer> shared;
  if (impl_->opt.correction_share_asr) {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    if (impl_->asr_beam && !impl_->verify_made) shared = impl_->asr;
  }
  const SherpaOnnxOfflineRecognizer* rec = shared ? shared.get() : impl_->VerifyRecognizer();
  if (!rec) return {};
  /* same padding as RunAsr: lead pad, minimum length */
  const int32_t lead_n = static_cast<int32_t>(impl_->opt.asr_lead_pad_sec * kSampleRate + 0.5);
  std::vector<float> x(static_cast<size_t>(lead_n), 0.f);
  x.insert(x.end(), audio.begin(), audio.end());
  const size_t min_len = static_cast<size_t>(lead_n) + static_cast<size_t>(0.3 * kSampleRate);
  if (x.size() < min_len) x.resize(min_len, 0.f);
  x.resize(x.size() + static_cast<size_t>(std::max(0.0, impl_->opt.asr_tail_pad_sec) * kSampleRate + 0.5), 0.f);
  /* sherpa drops the whole list on one phrase it cannot encode: keep the
   * lines whose characters are all ASR tokens */
  std::string hot;
  size_t pos = 0;
  while (pos <= hotwords.size()) {
    size_t end = hotwords.find('\n', pos);
    if (end == std::string::npos) end = hotwords.size();
    const std::string line = hotwords.substr(pos, end - pos);
    const std::string phrase = line.substr(0, line.rfind(" :"));
    bool ok = !phrase.empty();
    for (char32_t c : Utf8ToU32(phrase))
      if (c != U' ' && !impl_->token_chars.count(c)) ok = false;
    if (ok) hot += (hot.empty() ? "" : "\n") + line;
    pos = end + 1;
  }
  /* no hotwords: a plain beam search (the light correction hears the
   * flagged final again without candidates: docs/LIGHT_CORRECTION.md) */
  const SherpaOnnxOfflineStream* stream =
      hot.empty() ? SherpaOnnxCreateOfflineStream(rec) : SherpaOnnxCreateOfflineStreamWithHotwords(rec, hot.c_str());
  if (!stream) return {};
  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, x.data(), static_cast<int32_t>(x.size()));
  SherpaOnnxDecodeOfflineStream(rec, stream);
  const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(stream);
  std::vector<AsrToken> out;
  if (r && r->tokens_arr) {
    for (int32_t i = 0; i < r->count; ++i) {
      AsrToken t;
      t.text = r->tokens_arr[i] ? r->tokens_arr[i] : "";
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
      if (r->ys_log_probs) {
        t.has_logprob = true;
        t.logprob = r->ys_log_probs[i];
      }
#endif
      out.push_back(std::move(t));
    }
  }
  if (r) SherpaOnnxDestroyOfflineRecognizerResult(r);
  SherpaOnnxDestroyOfflineStream(stream);
  return out;
#endif
}

void Engine::EmitFinal(const float* audio, int32_t n, double t0, double t1, double speech_t0,
                       double speech_t1, const std::string& spk,
                       const std::vector<OverlapRange>& overlaps, double base_t0,
                       int32_t speaker_count, const Decoded* pre, bool cut_end, bool cut_start) {
  double wall = 0.0;
  std::vector<float> times;
  std::string raw;
  const bool llm = impl_->opt.llm_context;
  std::vector<AsrToken> own_tokens;
  const std::vector<AsrToken>* tokens = &own_tokens;
  std::string lang;
  if (pre) {
    raw = pre->text;
    times = pre->times;
    wall = pre->wall;
    tokens = &pre->tokens;
    lang = pre->lang;
  } else {
    raw = RunAsr(audio, n, &wall, &times, WantTokens() ? &own_tokens : nullptr, false, &lang, cut_start);
  }
  /* another language's final: its own post-processing set, none of the
   * Japanese text stages (docs/MULTILINGUAL.md) */
  const std::string eff_lang = lang.empty() ? impl_->opt.language : lang;
  const bool other_lang = eff_lang != "ja"; /* the text stages below are Japanese */
  std::vector<DictEdit> edits;
  std::vector<DictEdit>* ed = llm && !other_lang ? &edits : nullptr;
  /* final_postprocess=false: the ASR's text at once, the text pipeline on the
   * text worker (its NORMALIZED event brings the result) */
  const bool async_post = !impl_->opt.final_postprocess && !other_lang && correction_ &&
                          (correction_->SeibunkaOn() || correction_->CorrectionOn());
  const auto punct_t0 = std::chrono::steady_clock::now();
  const std::string text = other_lang   ? PostprocessLang(raw, eff_lang)
                           : async_post ? TrimAscii(raw)
                                        : PostprocessText(raw, times, cut_end, ed);
  if (impl_->opt.punctuation >= 1 && !async_post)
    stats_.punctuation_wall_sec +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - punct_t0).count();
  const double audio_sec = static_cast<double>(n) / kSampleRate;
  stats_.audio_sec_total += audio_sec;
  stats_.wall_sec_total += wall;
  stats_.last_rtf = audio_sec > 0 ? wall / audio_sec : 0.0;
  if (Auditing()) {
    std::string f = "\"t0\":" + std::to_string(t0) + ",\"t1\":" + std::to_string(t1) +
                    ",\"sp0\":" + std::to_string(speech_t0) + ",\"sp1\":" + std::to_string(speech_t1) +
                    ",\"cut_start\":" + (cut_start ? "1" : "0") + ",\"raw\":\"";
    for (char c : raw) {
      if (c == '"' || c == '\\') f += '\\';
      if (static_cast<unsigned char>(c) >= 0x20) f += c;
    }
    f += "\"";
    if (TrimAscii(raw).empty()) {
      char b[96];
      std::snprintf(b, sizeof b, ",\"why\":\"empty_decode\",\"peak_db\":%.1f",
                    20.0 * std::log10(LoudestFrameRms(audio, n) + 1e-9));
      Audit("drop", f + b);
    } else {
      Audit("final", f);
    }
  }
  /* python _emit_final: nothing heard (or noise dropped) → no empty final */
  if (TrimAscii(raw).empty()) return;
  ++stats_.segment_count;

  /* overlap ranges in absolute seconds, clipped to the speech span */
  std::vector<std::pair<double, double>> ov_t;
  std::vector<const OverlapRange*> ov_p;
  for (const auto& o : overlaps) {
    const double a = std::max(base_t0 + static_cast<double>(o.start) / kSampleRate, speech_t0);
    const double b = std::min(base_t0 + static_cast<double>(o.end) / kSampleRate, speech_t1);
    if (b > a) {
      ov_t.emplace_back(a, b);
      ov_p.push_back(&o);
    }
  }
  const double bc_sec = impl_->opt.turns.backchannel_seconds;
  const double sp = speech_t1 - speech_t0;
  const std::string stripped = TrimAscii(text);
  const bool bc = diarizer_ && sp <= 2.0 * bc_sec &&
                  ((!stripped.empty() && IsPureBackchannelText(stripped)) ||
                   (sp <= bc_sec && Utf8Length(stripped) <= 4));

  /* a speaker: diarization, or the channel (input_mode=separate) */
  const bool spk_on = diarizer_ || ChannelSpeakerJob();
  AsrEvent ev{};
  ev.type = ASR_EVENT_FINAL;
  ev.text = text.c_str();
  ev.raw_text = raw.c_str();
  ev.spk_id = spk_on ? spk.c_str() : nullptr;
  ev.channel = job_.channel < 0 ? 0 : job_.channel;
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.speech_t0_sec = speech_t0;
  ev.speech_t1_sec = speech_t1;
  ev.rtf = stats_.last_rtf;
  ev.audio_sec = audio_sec;
  ev.language = eff_lang.c_str();
  ev.wall_sec = wall;
  ev.provider_used = impl_->provider_used.c_str();
  ev.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ev.turn_index = -1;
  ev.speaker_count = speaker_count;
  ev.overlapped = ov_t.empty() ? 0 : 1;
  ev.backchannel = bc ? 1 : 0;
  /* Phase 19: absolute char times (python _char_stamps) */
  std::vector<double> abs_times;
  TranscriptSegmentNative tseg;
  {
    const std::u32string plain = PlainChars(raw);
    if (!times.empty() && plain.size() == times.size()) {
      abs_times.reserve(times.size());
      for (size_t i = 0; i < times.size(); ++i) {
        abs_times.push_back(t0 + static_cast<double>(times[i]));
        tseg.chars.emplace_back(U32ToUtf8(plain.substr(i, 1)), job_.offset + abs_times.back());
      }
    }
  }
  ev.char_times = abs_times.empty() ? nullptr : abs_times.data();
  ev.char_count = static_cast<int32_t>(abs_times.size());
  FillIdentity(&ev, job_.offset + speech_t0, job_.offset + speech_t1, spk);
  StampUnix(&ev, job_.offset);
  /* host axis (continuous_time, B13): the char times too, and below the
   * llm_context times and the polish request */
  const double hs = HostShift(job_.offset);
  std::vector<double> host_times;
  if (hs != 0.0 && !abs_times.empty()) {
    host_times = abs_times;
    for (double& x : host_times) x += hs;
    ev.char_times = host_times.data();
  }
  tseg.start = job_.offset + speech_t0; /* session time: no overlap after a reset */
  tseg.end = job_.offset + speech_t1;
  tseg.text = text;
  tseg.speaker_live = spk_on ? spk : std::string();
  tseg.overlapped = !ov_t.empty();
  tseg.backchannel = bc;
  transcript_.AddFinal(std::move(tseg));
  if (ChannelSpeakerJob() && !spk.empty())
    impl_->channel_speakers.AddFinal(spk, job_.offset + speech_t0, job_.offset + speech_t1);
  Emit(ev);
  /* queued after the final's llm_context record (below): the worker's
   * llm_update finds the final's id even when it finishes at once */
  std::optional<CorrectionJob> correction_job;
  if (correction_ && !other_lang && (async_post || correction_->SeibunkaOn() || !tokens->empty())) {
    /* off the ASR path: LFM and the re-decode run on the correction worker */
    CorrectionJob job;
    job.id = ++correction_id_;
    job.text = text;
    if (correction_->CorrectionOn()) { /* 正文化 alone needs neither */
      job.tokens = *tokens;
      if (audio && n > 0) job.audio.assign(audio, audio + n);
    }
    job.times = times;
    job.cut_end = cut_end;
    job.postprocess = async_post;
    job.overlapped = !ov_t.empty();
    job.t0_unix = ev.t0_unix;
    job.t1_unix = ev.t1_unix;
    job.session_t0 = job_.offset + speech_t0;
    job.session_t1 = job_.offset + speech_t1;
    correction_job = std::move(job);
  }
  if (llm) {
    /* python _emit_llm_context: right after its final (same id) */
    LlmFinal f;
    f.id = ++llm_final_id_;
    f.t0 = t0 + hs;
    f.t1 = t1 + hs;
    f.speech_t0 = speech_t0 + hs;
    f.speech_t1 = speech_t1 + hs;
    f.speaker = spk_on ? &spk : nullptr;
    f.overlapped = !ov_t.empty();
    f.backchannel = bc;
    f.cut_end = cut_end;
    f.text = text;
    f.raw_text = raw;
    f.tokens = tokens;
    f.token_t0 = t0 + hs;
    f.low_logprob = impl_->opt.llm_low_logprob;
    f.edits = std::move(edits);
    f.punctuation = impl_->opt.punctuation == 2 ? "model" : (impl_->opt.punctuation == 1 ? "rule" : "off");
    f.numerals = impl_->opt.numerals_digits ? "digits" : "kanji";
    /* schema /2 runtime fields: what the host knows of this final, short of
     * speaker features (embeddings stay inside) */
    f.runtime = true;
    f.t0_unix = ev.t0_unix;
    f.t1_unix = ev.t1_unix;
    f.channel = ev.channel;
    if (ev.speaker_name) f.speaker_name = ev.speaker_name;
    if (ev.speaker_status) {
      f.speaker_status = ev.speaker_status;
      if (ev.speaker_assignment) f.speaker_assignment = ev.speaker_assignment;
      if (ev.speaker_candidates) f.speaker_candidates_json = ev.speaker_candidates;
      f.speaker_confidence = ev.speaker_confidence;
    }
    for (size_t i = 0; i < ov_t.size(); ++i) f.overlaps.push_back({ov_p[i]->speaker, ov_t[i].first + hs, ov_t[i].second + hs});
    f.char_times = host_times.empty() ? &abs_times : &host_times;
    if (audio && n > 0) {
      /* the final's own audio: speech level (RMS of 20 ms frames within
       * 40 dB of the loudest), peak, clipped samples — how reliable the
       * input was, for the LLM's judgement */
      constexpr int32_t F = 320;
      std::vector<double> fe;
      double peak = 0.0;
      int32_t clipped = 0;
      for (int32_t i = 0; i < n; ++i) {
        const double a = std::fabs(audio[i]);
        peak = std::max(peak, a);
        clipped += a >= 0.999;
      }
      for (int32_t i = 0; i + F <= n; i += F) {
        double e = 0.0;
        for (int32_t k = 0; k < F; ++k) e += static_cast<double>(audio[i + k]) * audio[i + k];
        fe.push_back(e / F);
      }
      const double top = fe.empty() ? 0.0 : *std::max_element(fe.begin(), fe.end());
      double se = 0.0;
      int32_t sn = 0;
      for (double e : fe)
        if (e >= top * 1e-4) {
          se += e;
          ++sn;
        }
      f.has_audio = true;
      f.audio_speech_dbfs = 10.0 * std::log10((sn ? se / sn : 0.0) + 1e-12);
      f.audio_peak_dbfs = 20.0 * std::log10(peak + 1e-9);
      f.audio_clipped = clipped;
    }
    {
      std::lock_guard<std::mutex> lk(llm_mu_);
      llm_refs_.push_back({f.id, job_.offset + speech_t0, job_.offset + speech_t1, ev.t0_unix, spk_on ? spk : std::string()});
      if (llm_refs_.size() > 4096) llm_refs_.pop_front();
    }
    const std::string json = LlmContextJson(f);
    AsrEvent le{};
    le.type = ASR_EVENT_LLM_CONTEXT;
    le.text = json.c_str();
    le.t0_sec = t0;
    le.t1_sec = t1;
    le.speech_t0_sec = speech_t0;
    le.speech_t1_sec = speech_t1;
    le.spk_id = ev.spk_id;
    le.turn_index = -1;
    le.speaker_count = speaker_count;
    StampUnix(&le, job_.offset);
    Emit(le);
  }
  if (correction_job) correction_->Enqueue(std::move(*correction_job));

  if (spk_on) {
    AsrEvent se = ev;
    se.type = ASR_EVENT_SPEAKER;
    se.t0_sec = se.speech_t0_sec = speech_t0; /* stream times: StampUnix moves them */
    se.t1_sec = se.speech_t1_sec = speech_t1;
    se.raw_text = nullptr;
    StampUnix(&se, job_.offset);
    Emit(se);
    for (size_t i = 0; i < ov_t.size(); ++i) {
      AsrEvent oe{};
      oe.type = ASR_EVENT_OVERLAP;
      oe.spk_id = ov_p[i]->speaker.c_str();
      oe.other_spk_id = spk.c_str();
      oe.t0_sec = oe.speech_t0_sec = ov_t[i].first;
      oe.t1_sec = oe.speech_t1_sec = ov_t[i].second;
      oe.backchannel = (ov_t[i].second - ov_t[i].first) <= bc_sec ? 1 : 0;
      oe.turn_index = -1;
      oe.speaker_count = speaker_count;
      StampUnix(&oe, job_.offset);
      Emit(oe);
    }
    SegmentNative seg{speech_t0, speech_t1, text, spk, !ov_t.empty(), bc};
    EmitTurns(impl_->merger.Add(seg)); /* channel speakers: turns across the channels, in finalize order */
  }
  /* polish_level is ignored: in-process polish is retired (LLM-Context only). */

  AsrEvent m{};
  m.type = ASR_EVENT_METRICS;
  m.rtf = Rtf();
  m.audio_sec = stats_.audio_sec_total;
  m.wall_sec = stats_.wall_sec_total;
  m.provider_used = impl_->provider_used.c_str();
  m.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  m.text = Rtf() > impl_->rtf_warn ? "rtf_warn" : "rtf_ok";
  m.turn_index = -1;
  m.speaker_count = DiarizationSpeakerCount();
  Emit(m);
}

void Engine::FinalizeAudio(const std::vector<float>& audio, double audio_t0, double speech_t0,
                           double speech_t1, bool cut_end, PreDecode* pre, bool cut_start,
                           const std::vector<float>* before) {
  if (audio.empty()) return;
  /* a decode of this whole job further down (EmitFinal) finds its context */
  struct JobGuard {
    explicit JobGuard(FinalContext c) { tl_job = c; }
    ~JobGuard() { tl_job = {}; }
  } job_guard({audio.data(), static_cast<int32_t>(audio.size()), before});
  const double sr = kSampleRate;
  /* input_mode=separate: the speaker is the channel, no diarization */
  OnlineSpeakerClusterer* dia = ChannelSpeakerJob() ? nullptr : diarizer_.get();
  const std::string channel_spk = ChannelSpeakerJob() && job_.channel < static_cast<int32_t>(impl_->channels.size())
                                      ? impl_->Ch(static_cast<size_t>(job_.channel)).speaker
                                      : std::string();
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t c0 = std::min(n, std::max(0, static_cast<int32_t>(std::lround((speech_t0 - audio_t0) * sr))));
  int32_t c1 = std::min(n, std::max(c0, static_cast<int32_t>(std::lround((speech_t1 - audio_t0) * sr))));
  if (c1 <= c0) {
    c0 = 0;
    c1 = n;
  }
  struct P {
    int32_t lo, hi, s_lo, s_hi;
    std::string spk;
    std::vector<OverlapRange> ovs;
  };
  std::vector<P> pieces;
  int32_t count = 0;
  std::vector<std::pair<std::string, int32_t>> created;
  /* Phase 21 P3: overlap whole-utterance ASR with LabelSegment when
   * asr_unit=segment (python jobs._ParallelFinalizer.segment_future). */
  Decoded whole;
  std::exception_ptr asr_err;
  std::thread asr_thread;
  /* With the ASR pool the decode is already running (pre). */
  const bool want_parallel =
      !pre && dia && impl_->opt.segment_decode && impl_->opt.diar_asr_parallel;
  if (want_parallel) {
    asr_thread = std::thread([this, &audio, n, &whole, &asr_err, cut_start, before] {
      try {
        whole.text = RunAsr(audio.data(), n, &whole.wall, &whole.times,
                            WantTokens() ? &whole.tokens : nullptr, false, &whole.lang, cut_start, before);
      } catch (...) {
        asr_err = std::current_exception();
      }
    });
  }
  if (dia) {
    const double t_core = job_.offset + audio_t0 + c0 / sr; /* session time (A3) */
    const auto dia_t0 = std::chrono::steady_clock::now();
    try {
      const auto labeled = dia->LabelSegment(audio.data() + c0, c1 - c0, t_core);
      stats_.diarization_wall_sec +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - dia_t0).count();
      count = dia->SpeakerCount();
      created = dia->CreatedSpeakers();
      for (size_t k = 0; k < labeled.size(); ++k) {
        const auto& p = labeled[k];
        int32_t sa = p.speech_start, sb = p.speech_end;
        if (sa < 0 || sb <= sa) {
          sa = p.start;
          sb = p.end;
        }
        P q;
        q.lo = k == 0 ? 0 : c0 + p.start;
        q.hi = k + 1 == labeled.size() ? n : c0 + p.end;
        q.s_lo = c0 + sa;
        q.s_hi = c0 + sb;
        q.spk = p.speaker;
        for (const auto& o : p.overlaps) q.ovs.push_back({c0 + o.start, c0 + o.end, o.speaker});
        pieces.push_back(std::move(q));
      }
    } catch (...) {
      if (asr_thread.joinable()) asr_thread.join();
      throw;
    }
  }
  if (asr_thread.joinable()) {
    asr_thread.join();
    if (asr_err) std::rethrow_exception(asr_err);
  }
  if (pre) { /* after the labeling: both ran at once */
    const auto w0 = std::chrono::steady_clock::now();
    whole = pre->Wait();
    stats_.pool_wait_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  }
  const bool have_whole = pre || want_parallel;
  if (pieces.empty()) pieces.push_back({0, n, c0, c1, channel_spk, {}});
  /* Phase 17 (python _split_segment): decode the utterance once and give
   * each piece the characters whose start time falls inside it. One piece
   * spans the job, so a decode of the whole job is its decode in either
   * asr_unit. */
  std::vector<Decoded> split;
  const bool use_whole = (impl_->opt.segment_decode || pieces.size() == 1) &&
                         (pieces.size() > 1 || have_whole);
  if (use_whole) {
    if (!have_whole) {
      whole.text = RunAsr(audio.data(), n, &whole.wall, &whole.times,
                          WantTokens() ? &whole.tokens : nullptr, false, &whole.lang, cut_start, before);
    }
    if (pieces.size() == 1) {
      /* python: segment_future covers the one piece that spans the job. */
      split.push_back(whole);
    } else if (whole.text.empty() || !whole.times.empty()) {
      std::vector<std::pair<int32_t, int32_t>> bounds;
      for (const auto& p : pieces) bounds.emplace_back(p.lo, p.hi);
      split = SplitByPieces(whole, bounds, sr, impl_->opt.asr_split_shift_sec);
      for (auto& d : split) d.lang = whole.lang;
    }
  }
  /* python _retract_textless_speakers: a speaker this job created whose
   * pieces all decode to nothing is undone before any event (decode the
   * pieces first; text-less pieces emit nothing anyway). */
  if (!created.empty()) {
    if (split.empty()) {
      split.resize(pieces.size());
      for (size_t i = 0; i < pieces.size(); ++i)
        split[i].text = RunAsr(audio.data() + pieces[i].lo, pieces[i].hi - pieces[i].lo, &split[i].wall,
                               &split[i].times, WantTokens() ? &split[i].tokens : nullptr, false, &split[i].lang,
                               cut_start && pieces[i].lo == 0);
    }
    int32_t retracted = 0;
    std::vector<std::pair<std::string, int32_t>> movable = created;
    for (size_t c = created.size(); c-- > 0;) {
      const std::string spk = created[c].first;
      bool voiced = false, partner = false;
      for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].spk == spk && !TrimAscii(split[i].text).empty()) voiced = true;
        for (const auto& o : pieces[i].ovs)
          if (o.speaker == spk) partner = true;
      }
      if (voiced || partner) continue;
      std::vector<std::pair<std::string, int32_t>> others;
      for (const auto& m : movable)
        if (m.first != spk) others.push_back(m);
      std::vector<std::pair<std::string, std::string>> renames;
      if (!dia->Retract(spk, created[c].second, others, &renames)) continue;
      ++retracted;
      auto renamed = [&](const std::string& id) {
        for (const auto& r : renames)
          if (r.first == id) return r.second;
        return id;
      };
      movable.clear();
      for (const auto& m : others) movable.emplace_back(renamed(m.first), m.second);
      for (auto& q : pieces) {
        q.spk = renamed(q.spk);
        for (auto& o : q.ovs) o.speaker = renamed(o.speaker);
      }
    }
    count -= retracted;
  }
  if (dia) {
    /* deferred soft-cap merge; counts were taken at labeling */
    dia->EnforceSoftCapNow();
    count = std::max(0, std::min(count, dia->SpeakerCount()));
  }
  /* Phase 19 (python _live_relabel): periodic re-clustering → live
   * prototypes, after the retraction (a rebuild makes them non-retractable) */
  std::vector<RelabelSegment> live;
  const bool relabeled = dia && dia->MaybeLiveRelabel(job_.offset + audio_t0 + c1 / sr, &live);
  for (size_t i = 0; i < pieces.size(); ++i) {
    const auto& p = pieces[i];
    EmitFinal(audio.data() + p.lo, p.hi - p.lo, audio_t0 + p.lo / sr, audio_t0 + p.hi / sr,
              audio_t0 + p.s_lo / sr, audio_t0 + p.s_hi / sr, p.spk, p.ovs, audio_t0, count,
              split.empty() ? nullptr : &split[i], cut_end || i + 1 < pieces.size(), cut_start && p.lo == 0);
  }
  if (relabeled) EmitRelabel(live, false);
  PublishStats();
}

bool Engine::WorkerFailed() {
  std::string err;
  if (!queue_.Failed(&err)) return false;
  SetLastError(err);
  return true;
}

bool Engine::Drain() {
  if (!async_) return true;
  queue_.WaitIdle();
  return !WorkerFailed();
}

double Engine::PendingSeconds() { return static_cast<double>(queue_.PendingSamples()) / kSampleRate; }

void Engine::FillIdentity(AsrEvent* ev, double t0, double t1,
                          const std::string& spk) {
  ev->speaker_status = nullptr;
  ev->speaker_assignment = nullptr;
  ev->speaker_name = nullptr;
  ev->speaker_confidence = 0.0;
  ev->speaker_candidates = nullptr;
  if (ChannelSpeakerJob()) {
    ev_spk_name_ = impl_->channel_speakers.Name(spk);
    if (!ev_spk_name_.empty()) ev->speaker_name = ev_spk_name_.c_str();
    return;
  }
  if (!diarizer_) return;
  if (!diarizer_->VoiceprintEnabled()) {
    ev_spk_name_ = diarizer_->DisplayName(spk); /* a name the user gave (rename) */
    if (!ev_spk_name_.empty()) ev->speaker_name = ev_spk_name_.c_str();
    return;
  }
  const SpeakerIdentity id = diarizer_->SpeakerInfo(t0, t1, spk);
  ev_spk_status_ = id.status;
  ev_spk_assign_ = id.assignment;
  ev_spk_name_ = id.name.empty() ? diarizer_->DisplayName(spk) : id.name;
  ev_spk_cands_ = id.candidates_json;
  if (!ev_spk_status_.empty()) ev->speaker_status = ev_spk_status_.c_str();
  if (!ev_spk_assign_.empty()) ev->speaker_assignment = ev_spk_assign_.c_str();
  if (!ev_spk_name_.empty()) ev->speaker_name = ev_spk_name_.c_str();
  ev->speaker_confidence = id.confidence;
  if (!ev_spk_cands_.empty()) ev->speaker_candidates = ev_spk_cands_.c_str();
}

std::string Engine::SpeakerDisplayName(const std::string& id) const {
  if (impl_->channel_speakers.Has(id)) return impl_->channel_speakers.Name(id);
  return diarizer_ ? diarizer_->DisplayName(id) : std::string();
}

bool Engine::SpeakersByVoice() const {
  return (impl_->opt.channel_diarization || impl_->by_voice) && diarizer_;
}

bool Engine::ChannelSpeakerJob() const { return job_.channel >= 0 && !SpeakersByVoice(); }

void Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch) {
  EmitRelabel(segs, final_batch ? "final" : "live");
}

void Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, const char* kind) {
  if (segs.empty()) return;
  EmitLlmSpeakerUpdates(segs, kind);
  transcript_.SetRelabel(segs);
  std::vector<std::string> names(segs.size());
  for (size_t i = 0; i < segs.size(); ++i) names[i] = SpeakerDisplayName(segs[i].to);
  for (size_t i = 0; i < segs.size(); ++i) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_RELABEL;
    /* pieces are in session time: StampUnix puts them back on the session
     * axis (continuous_time), else on the current stream's clock like every
     * other event (pieces of earlier streams negative); t0_unix is absolute */
    const double off = time_offset_;
    ev.t0_sec = ev.speech_t0_sec = segs[i].t0 - off;
    ev.t1_sec = ev.speech_t1_sec = segs[i].t1 - off;
    ev.spk_id = segs[i].to.c_str();
    ev.other_spk_id = segs[i].from.c_str();
    ev.turn_index = static_cast<int32_t>(i);
    ev.speaker_count = static_cast<int32_t>(segs.size());
    ev.provider_used = impl_->provider_used.c_str();
    ev.text = kind;
    if (!names[i].empty()) ev.speaker_name = names[i].c_str(); /* user-given display name */
    StampUnix(&ev, off);
    Emit(ev);
  }
}

}  // namespace sherpa_embed_asr

namespace sherpa_embed_asr {

/* llm_context schema /2: a final's speaker changed (relabel live / final /
 * the user's correction) -> llm_update kind=speaker for its id */
void Engine::EmitLlmSpeakerUpdates(const std::vector<RelabelSegment>& segs, const char* kind) {
  if (!impl_->opt.llm_context) return;
  std::vector<std::string> out;
  {
    std::lock_guard<std::mutex> lk(llm_mu_);
    for (auto& r : llm_refs_) {
      const double len = std::max(1e-6, r.s1 - r.s0);
      for (const auto& g : segs) {
        if (std::min(r.s1, g.t1) - std::max(r.s0, g.t0) < 0.5 * len) continue;
        const bool renamed = std::string(kind) == "user" && g.to == r.speaker;
        if (g.to == r.speaker && !renamed) break;
        r.speaker = g.to;
        const std::string name = SpeakerDisplayName(g.to);
        out.push_back(LlmUpdateJson(r.id, "speaker", ",\"speaker\":" + LlmJsonStr(g.to) + ",\"speaker_name\":" +
                                                        (name.empty() ? std::string("null") : LlmJsonStr(name)) +
                                                        ",\"by\":" + LlmJsonStr(kind)));
        break;
      }
    }
  }
  for (const auto& j : out) EmitLlmUpdate(j);
}

void Engine::EmitLlmUpdate(const std::string& json) {
  AsrEvent le{};
  le.type = ASR_EVENT_LLM_CONTEXT;
  le.text = json.c_str();
  le.turn_index = -1;
  Emit(le);
}

int64_t Engine::LlmIdAt(double t0_unix) {
  std::lock_guard<std::mutex> lk(llm_mu_);
  for (auto it = llm_refs_.rbegin(); it != llm_refs_.rend(); ++it)
    if (std::fabs(it->unix0 - t0_unix) < 1e-3) return it->id;
  return 0;
}

std::vector<int64_t> Engine::LlmIdsIn(double s0, double s1) {
  std::vector<int64_t> ids;
  std::lock_guard<std::mutex> lk(llm_mu_);
  for (const auto& r : llm_refs_)
    if (std::min(r.s1, s1) - std::max(r.s0, s0) > 0.5 * std::max(1e-6, std::min(r.s1 - r.s0, s1 - s0))) ids.push_back(r.id);
  return ids;
}

}  // namespace sherpa_embed_asr
