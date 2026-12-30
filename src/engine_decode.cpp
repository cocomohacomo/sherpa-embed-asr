/**
 * @file engine_decode.cpp
 * @brief Engine: decoding an utterance — padding, dropped heads and holes decoded again,
 *        language routing, the correction worker's re-decode with hotwords.
 */
#include <algorithm>
#include <optional>
#include "engine_impl.hpp"
#include "finalize_split.hpp"
#include "text_format.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"

namespace sherpa_embed_asr {

namespace {
thread_local bool tl_speaker_piece = false;
/* set for the pieces' own RunAsr, cleared however it ends (a decode can throw) */
struct SpeakerPieceScope {
  SpeakerPieceScope() { tl_speaker_piece = true; }
  ~SpeakerPieceScope() { tl_speaker_piece = false; }
  SpeakerPieceScope(const SpeakerPieceScope&) = delete;
  SpeakerPieceScope& operator=(const SpeakerPieceScope&) = delete;
};
thread_local bool tl_partial_decode = false; /* audit_log: partial decodes are not logged */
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

/* RMS of the loudest 20 ms frame (is there sound at all) */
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
FinalContext& CurrentFinal() {
  thread_local FinalContext job;
  return job;
}

std::string Engine::RunAsr(const float* audio, int32_t n, double* wall_sec,
                           std::vector<float>* char_times, std::vector<AsrToken>* tokens, bool partial,
                           std::string* lang, bool cut_start, const std::vector<float>* before,
                           bool faint) {
  if (lang) lang->clear();
  tl_partial_decode = partial;
  if (!before && audio == CurrentFinal().audio && n == CurrentFinal().n) before = CurrentFinal().before;
  /* a final that starts at a commit cut, in speech: more silence in front
   * (the decoder drops a first phrase that starts at once; docs/CER_TARGET.md) */
  const double lead = std::max(std::max(0.0, impl_->opt.asr_lead_pad_sec),
                               cut_start && !partial ? impl_->opt.asr_cut_lead_sec : 0.0);
  const double tail = std::max(0.0, impl_->opt.asr_tail_pad_sec);
  double gap = 0.0, first = 0.0, mean_lp = 0.0;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  /* partials follow the language of the last final: an English speaker's
   * partials are not shown as garbled Japanese while they talk */
  const int sticky = partial ? last_lang_idx_.load() : -1;
  if (sticky >= 0 && sticky < static_cast<int>(impl_->langs.size()) && impl_->langs[static_cast<size_t>(sticky)].rec) {
    const auto& L = impl_->langs[static_cast<size_t>(sticky)];
    if (lang) *lang = L.lang;
    return RunAsrOnce(audio, n, lead, 0.0, wall_sec, char_times, tokens, &gap, &first, &mean_lp, L.rec.get());
  }
#endif
  /* two speakers in one final: the decoder follows one voice and drops the
   * other's phrase; each speaker's piece is decoded on its own (COVERAGE.md) */
  const double split_sec = impl_->opt.asr_speaker_split_sec;
  if (!partial && !faint && !tl_speaker_piece && split_sec > 0.0 && diarizer_ && diarizer_->SegmentationLoaded() &&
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
      const SpeakerPieceScope scope;
      double wall_sum = 0.0;
      for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const int32_t a = bounds[i], b = bounds[i + 1];
        std::vector<float> t;
        std::vector<AsrToken> k;
        std::string l;
        double wall = 0.0; /* a decode sets it: added up here, not overwritten by the last piece */
        std::string piece = RunAsr(audio + a, b - a, &wall, char_times ? &t : nullptr, tokens ? &k : nullptr,
                                   false, i == 0 ? lang : &l, i == 0 ? cut_start : true);
        const float off = static_cast<float>(a) / static_cast<float>(kSampleRate);
        if (char_times) for (float x : t) char_times->push_back(x + off);
        if (tokens) for (AsrToken& x : k) { x.t += off; tokens->push_back(std::move(x)); }
        all += piece;
        wall_sum += wall;
      }
      *wall_sec = wall_sum;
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
  if (faint && (static_cast<size_t>(ShortTextLength(text)) < kFaintMinChars || mean_lp < kFaintMinLogprob)) {
    if (Auditing())
      Audit("drop", "\"why\":\"faint\",\"logprob\":" + FormatFixed(mean_lp, 3) + ",\"text\":" + JsonQuote(text));
    if (char_times) char_times->clear();
    if (tokens) tokens->clear();
    return {};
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
    TrimDecoded(cut_l, cut_r, &times, &toks);
    for (float& t : times) t += static_cast<float>(w0);
    chars.insert(at, ins);
    char_times->insert(char_times->begin() + static_cast<std::ptrdiff_t>(at), times.begin(), times.end());
    if (tokens) {
      size_t ta = 0;
      while (ta < tokens->size() && (*tokens)[ta].t < s) ++ta;
      for (AsrToken& t : toks) t.t += w0;
      tokens->insert(tokens->begin() + static_cast<std::ptrdiff_t>(ta), toks.begin(), toks.end());
    }
    ++restored;
    ++stats_hole_restores_;
    if (Auditing()) {
      Audit("hole", "\"t0\":" + FormatFixed(s, 3) + ",\"t1\":" + FormatFixed(e, 3) + ",\"text\":" + JsonQuote(U32ToUtf8(ins)));
    }
  }
  if (restored) *text = U32ToUtf8(chars);
}

void Engine::RouteLanguage([[maybe_unused]] const float* audio, int32_t n, double main_lp,
                           [[maybe_unused]] std::string* text, [[maybe_unused]] std::vector<float>* char_times,
                           [[maybe_unused]] std::vector<AsrToken>* tokens, [[maybe_unused]] double* wall_sec,
                           [[maybe_unused]] std::string* lang) {
  /* the main model sure of itself (mean token log-prob): no other decode */
  /* short finals are mostly interjections the main model doubts (うわ -> WELL) */
  if (main_lp >= impl_->opt.language_route_logprob ||
      n < static_cast<int32_t>(impl_->opt.language_route_min_sec * kSampleRate))
    return;
#if SHERPA_EMBED_ASR_HAS_SHERPA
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
#endif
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
  if (ov) {
    TrimDecoded(0, PlainChars(U32ToUtf8(h.substr(h.size() - ov))).size(), &times, &toks);
    head = U32ToUtf8(h.substr(0, h.size() - ov));
  }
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
  (void)lead_sec_opt;
  (void)tail_sec;
  (void)recognizer;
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
  std::string hot;
  std::shared_ptr<const AsrRecognizer> main_rec;
  const AsrRecognizer* rec = static_cast<const AsrRecognizer*>(recognizer);
  if (!rec) {
    main_rec = impl_->Asr(&hot); /* held for the decode: a swap cannot free it */
    rec = main_rec.get();
  }
  if (!rec) throw std::runtime_error("no speech recognizer");
  RawDecode d;
  const bool again = impl_->verify_wanted && !tl_partial_decode; /* Redecode may ask for it */
  if (!rec->Decode(audio, n, hot, &d, again ? Encoding::kKeep : Encoding::kOnce)) throw std::runtime_error("the speech recognizer could not decode this audio");
  *wall_sec = d.wall;
  std::string text = d.text;
  const size_t count = d.times.size();
  if (max_gap && count > 0) {
    /* stretches without a token: between tokens and after the last one
     * (the start is not counted: speech may begin late in the segment) */
    const double audio_end = static_cast<double>(n - tail_n) / kSampleRate;
    double prev = std::max(0.0, static_cast<double>(d.times[0]));
    for (size_t i = 1; i < count; ++i) {
      const double t = static_cast<double>(d.times[i]);
      *max_gap = std::max(*max_gap, t - prev);
      prev = t;
    }
    *max_gap = std::max(*max_gap, audio_end - prev - 0.5); /* the last token's own length */
  }
  if (first_token && count > 0) {
    /* the first token is often stamped 0 whatever it is: when the second one
     * comes far later, the speech starts there */
    const double t0 = static_cast<double>(d.times[0]);
    const double t1 = count > 1 ? static_cast<double>(d.times[1]) : t0;
    *first_token = std::max(0.0, (t1 - t0 >= 1.0 ? t1 : t0) - lead_sec);
  }
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
  if (mean_logprob) *mean_logprob = MeanLogprob(d, -99.0); /* -99: nothing heard */
#endif
  bool dropped = false;
  if (!d.logprobs.empty() && impl_->opt.short_text_min_logprob < 0.0 &&
      ShortTextLength(text) <= impl_->opt.short_text_max_chars && ShortTextLength(text) > 0) {
    const double mean = MeanLogprob(d, 0.0);
    if (mean < impl_->opt.short_text_min_logprob) {
      if (Auditing() && !tl_partial_decode) {
        Audit("drop", "\"why\":\"short_text\",\"logprob\":" + FormatFixed(mean, 3) + ",\"text\":" + JsonQuote(text));
      }
      text.clear(); /* noise heard as a short word */
      dropped = true;
    }
  }
  const bool timed = d.tokens.size() == count; /* token texts with their times */
  if (char_times && !dropped && timed) {
    std::vector<float> ts(count);
    for (size_t i = 0; i < count; ++i) ts[i] = std::max(0.f, d.times[i] - lead_sec);
    *char_times = CharStartTimes(d.tokens, ts);
  }
  /* python _run_asr_detail tokens: (token, start - lead, logprob) */
  if (tokens && !dropped && timed) {
    const double lead = static_cast<double>(lead_n) / kSampleRate;
    for (size_t i = 0; i < count; ++i) {
      AsrToken t;
      t.text = d.tokens[i];
      t.t = std::max(0.0, static_cast<double>(d.times[i]) - lead);
      if (i < d.logprobs.size()) {
        t.has_logprob = true;
        t.logprob = d.logprobs[i];
      }
      tokens->push_back(std::move(t));
    }
  }
  return text;
#endif
}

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
  std::shared_ptr<const AsrRecognizer> shared;
  if (impl_->opt.correction_share_asr) {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    if (impl_->asr_beam && !impl_->verify_made) shared = impl_->asr;
  }
  const std::shared_ptr<const AsrRecognizer> rec = shared ? shared : impl_->VerifyRecognizer();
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
  RawDecode d;
  if (!rec->Decode(x.data(), static_cast<int32_t>(x.size()), hot, &d, Encoding::kReuse)) return {};
  std::vector<AsrToken> out;
  for (size_t i = 0; i < d.tokens.size(); ++i) {
    AsrToken t;
    t.text = d.tokens[i];
    if (i < d.logprobs.size()) {
      t.has_logprob = true;
      t.logprob = d.logprobs[i];
    }
    out.push_back(std::move(t));
  }
  return out;
#endif
}

}  // namespace sherpa_embed_asr
