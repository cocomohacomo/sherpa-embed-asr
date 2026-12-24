/**
 * @file engine_finalize.cpp
 * @brief Engine: making a final — speaker labeling and split, the text pipeline, final / speaker
 *        events, the finalization queue hooks (decoding: engine_decode.cpp; events: engine_events.cpp).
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
    const std::string f = "\"t0\":" + FormatFixed(t0, 6) + ",\"t1\":" + FormatFixed(t1, 6) +
                          ",\"sp0\":" + FormatFixed(speech_t0, 6) + ",\"sp1\":" + FormatFixed(speech_t1, 6) +
                          ",\"cut_start\":" + (cut_start ? "1" : "0") + ",\"raw\":" + JsonQuote(raw);
    if (TrimAscii(raw).empty()) {
      Audit("drop", f + ",\"why\":\"empty_decode\",\"peak_db\":" +
                        FormatFixed(20.0 * std::log10(LoudestFrameRms(audio, n) + 1e-9), 1));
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
  const double lost_head = job_.lost_head_sec;
  ev.lost_head_sec = lost_head;
  job_.lost_head_sec = 0.0; /* only the job's first final misses the head */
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
        tseg.chars.push_back({plain[i], job_.offset + abs_times.back()});
      }
    }
  }
  ev.char_times = abs_times.empty() ? nullptr : abs_times.data();
  ev.char_count = static_cast<int32_t>(abs_times.size());
  FillIdentity(&ev, job_.offset + speech_t0, job_.offset + speech_t1, spk);
  StampUnix(&ev, job_.offset);
  /* host axis (continuous_time, B13): the char times too, and below the
   * llm_context times */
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
  tseg.lost_head_sec = lost_head;
  tseg.channel = ev.channel;
  transcript_.AddFinal(std::move(tseg));
  if (ChannelSpeakerJob() && !spk.empty())
    impl_->channel_speakers.AddFinal(spk, job_.offset + speech_t0, job_.offset + speech_t1);
  /* The final and what belongs to it (llm_context record, speaker, overlaps)
   * go out in one batch: the text worker's events of an earlier final must
   * not come between them (docs/LLM_INTERFACE.md: the record right after its
   * final; the python binding regroups the overlaps the same way). */
  std::vector<AsrEvent> group{ev};
  std::string llm_json; /* le.text, until the delivery */
  /* queued after the delivery (below): the worker's
   * llm_update finds the final's id even when it finishes at once */
  const int64_t llm_id = llm ? ++llm_final_id_ : 0;
  std::optional<CorrectionJob> correction_job;
  if (correction_ && !other_lang && (async_post || correction_->SeibunkaOn() || !tokens->empty())) {
    /* off the ASR path: 正文化, the n-gram and the re-decode run on the text worker */
    CorrectionJob job;
    job.id = ++correction_id_;
    job.llm_id = llm_id;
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
    job.channel = ev.channel;
    correction_job = std::move(job);
  }
  if (llm) {
    /* python _emit_llm_context: right after its final (same id) */
    LlmFinal f;
    f.id = llm_id;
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
    llm_json = LlmContextJson(f);
    AsrEvent le{};
    le.type = ASR_EVENT_LLM_CONTEXT;
    le.text = llm_json.c_str();
    le.t0_sec = t0;
    le.t1_sec = t1;
    le.speech_t0_sec = speech_t0;
    le.speech_t1_sec = speech_t1;
    le.spk_id = ev.spk_id;
    le.turn_index = -1;
    le.speaker_count = speaker_count;
    StampUnix(&le, job_.offset);
    group.push_back(le);
  }
  if (spk_on) {
    AsrEvent se = ev;
    se.type = ASR_EVENT_SPEAKER;
    se.t0_sec = se.speech_t0_sec = speech_t0; /* stream times: StampUnix moves them */
    se.t1_sec = se.speech_t1_sec = speech_t1;
    se.raw_text = nullptr;
    StampUnix(&se, job_.offset);
    group.push_back(se);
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
      group.push_back(oe);
    }
  }
  sink_.Batch([&](const EventSink::Deliver& deliver) {
    for (const AsrEvent& e : group) deliver(e);
  });
  if (correction_job) correction_->Enqueue(std::move(*correction_job));

  if (spk_on) {
    SegmentNative seg{speech_t0, speech_t1, text, spk, !ov_t.empty(), bc};
    EmitTurns(impl_->merger.Add(seg)); /* channel speakers: turns across the channels, in finalize order */
  }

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

}  // namespace sherpa_embed_asr
