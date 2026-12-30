/**
 * @file engine_finalize.cpp
 * @brief Engine: making a final — speaker labeling and split, the text pipeline, the
 *        finalization queue hooks (one final's events: engine_final.cpp; decoding: engine_decode.cpp).
 */
#include <algorithm>
#include <optional>
#include "engine_impl.hpp"
#include "text_format.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"

namespace sherpa_embed_asr {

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
std::shared_ptr<const AsrRecognizer> Engine::Impl::CreateAsr(const std::string& provider_name, bool beam) const {
  DecodeSpec spec;
  spec.threads = asr_threads;
  spec.debug = asr_debug;
  spec.provider = provider_name;
  spec.beam = beam;
  spec.max_active_paths = opt.max_active_paths;
  spec.hotwords_score = opt.hotwords_score;
  spec.blank_penalty = static_cast<float>(opt.asr_blank_penalty); /* greedy only (docs/COVERAGE.md §12) */
  spec.native = opt.asr_native_decode;
  spec.length_norm = opt.asr_length_norm;
  return AsrRecognizer::Create(asr_files, spec);
}

std::shared_ptr<const AsrRecognizer> Engine::Impl::VerifyRecognizer() {
  if (!verify_wanted) return nullptr;
  std::call_once(verify_once, [this] {
    /* the re-decode recognizer: same model, beam search for hotwords, 1 thread
     * (the native one shares the loaded model; sherpa-onnx loads it again,
     * ~246 MB). Only when the finals' recognizer cannot be shared: greedy
     * search (asr_beam_search=0) or correction_share_asr=0. Created here, on
     * the first re-decode (the text worker's lowest-priority thread), so the
     * engine is ready without waiting for it. */
    DecodeSpec spec;
    spec.beam = true;
    spec.max_active_paths = 4;
    spec.hotwords_score = opt.correction_hotword_score;
    spec.native = opt.asr_native_decode;
    spec.length_norm = opt.asr_length_norm;
    if (const auto main = Asr(nullptr)) verify_recognizer = main->With(spec); /* the loaded model, another search */
    if (!verify_recognizer) verify_recognizer = AsrRecognizer::Create(asr_files, spec);
    std::lock_guard<std::mutex> lock(asr_mu);
    verify_made = verify_recognizer != nullptr;
  });
  return verify_recognizer;
}

#endif

void Engine::FinalizeAudio(const std::vector<float>& audio, double audio_t0, double speech_t0,
                           double speech_t1, bool cut_end, PreDecode* pre, bool cut_start,
                           const std::vector<float>* before) {
  if (audio.empty()) return;
  /* a decode of this whole job further down (EmitFinal) finds its context */
  struct JobGuard {
    explicit JobGuard(FinalContext c) { CurrentFinal() = c; }
    ~JobGuard() { CurrentFinal() = {}; }
  } job_guard({audio.data(), static_cast<int32_t>(audio.size()), before});
  const double sr = kSampleRate;
  /* input_mode=separate: the speaker is the channel, no diarization */
  OnlineSpeakerClusterer* dia = ChannelSpeakerJob() ? nullptr : diarizer_.get();
  const std::string channel_spk = ChannelSpeakerJob() && job_.channel < static_cast<int32_t>(impl_->channels.size())
                                      ? impl_->Ch(static_cast<size_t>(job_.channel)).speaker
                                      : std::string();
  const int32_t n = static_cast<int32_t>(audio.size());
  PreDecode heard;
  if (job_.faint) { /* text first: music must not reach the speakers */
    if (!pre) {
      Decoded& w = heard.whole;
      w.text = RunAsr(audio.data(), n, &w.wall, &w.times, WantTokens() ? &w.tokens : nullptr, false, &w.lang,
                      cut_start, before, true);
      heard.done = true;
      pre = &heard;
    }
    const Decoded& w = pre->Wait();
    if (TrimAscii(w.text).empty()) {
      stats_.audio_sec_total += static_cast<double>(n) / sr;
      stats_.wall_sec_total += w.wall;
      return;
    }
  }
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
#if defined(__EMSCRIPTEN__)
  /* No pthreads in this browser build; keep segment ASR on the calling thread. */
  const bool want_parallel = false;
#else
  const bool want_parallel =
      !pre && dia && impl_->opt.segment_decode && impl_->opt.diar_asr_parallel;
#endif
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
      /* the turn-cut search embedded windows of this channel at these positions */
      const int64_t at = static_cast<int64_t>(std::llround(audio_t0 * sr)) + c0;
      const auto labeled =
          dia->LabelSegment(audio.data() + c0, c1 - c0, t_core, EmbedCache::At(job_.channel, at));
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
    FinalPiece f{p.spk, p.ovs};
    f.audio = audio.data() + p.lo;
    f.n = p.hi - p.lo;
    f.t0 = audio_t0 + p.lo / sr;
    f.t1 = audio_t0 + p.hi / sr;
    f.speech_t0 = audio_t0 + p.s_lo / sr;
    f.speech_t1 = audio_t0 + p.s_hi / sr;
    f.base_t0 = audio_t0;
    f.speaker_count = count;
    f.decoded = split.empty() ? nullptr : &split[i];
    f.cut_end = cut_end || i + 1 < pieces.size();
    f.cut_start = cut_start && p.lo == 0;
    EmitFinal(f);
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

}  // namespace sherpa_embed_asr
