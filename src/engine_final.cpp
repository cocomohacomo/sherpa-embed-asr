/**
 * @file engine_final.cpp
 * @brief Engine: one final's way out — text, transcript entry, the llm_context record, the
 *        correction job and the events (the labels and pieces before it: engine_finalize.cpp).
 */
#include <algorithm>
#include <optional>

#include "engine_impl.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {

/* a final and what its steps found out; lives until its events are delivered (they point into it) */
struct Engine::FinalDraft {
  FinalDraft(const FinalPiece& piece, const Decoded& decoded) : in(piece), said(decoded) {}
  const FinalPiece& in;
  const Decoded& said;
  std::string language;
  bool japanese = true;    /* the text stages are Japanese: none of them for another language (docs/MULTILINGUAL.md) */
  bool text_later = false; /* final_postprocess=false: the ASR's text at once, the text pipeline on the
                            * text worker (its NORMALIZED event brings the result) */
  std::string text;
  std::vector<DictEdit> edits;
  double audio_sec = 0.0;
  struct Overlap {
    double t0, t1;
    const std::string& speaker;
  };
  std::vector<Overlap> overlaps; /* in absolute seconds, clipped to the speech span */
  bool backchannel = false;
  bool has_speaker = false; /* diarization, or the channel (input_mode=separate) */
  double host_shift = 0.0;
  std::vector<double> char_times, host_char_times; /* absolute; on the host's axis (continuous_time, B13) when that differs */
  std::string llm_json;
};

void Engine::EmitFinal(const FinalPiece& in) {
  Decoded own;
  if (!in.decoded)
    own.text = RunAsr(in.audio, in.n, &own.wall, &own.times, WantTokens() ? &own.tokens : nullptr, false, &own.lang, in.cut_start);
  FinalDraft f(in, in.decoded ? *in.decoded : own);
  FinalText(&f);
  AccountFinal(f);
  /* python _emit_final: nothing heard (or noise dropped) → no empty final */
  if (TrimAscii(f.said.text).empty()) return;
  ++stats_.segment_count;
  FinalSpeech(&f);
  const AsrEvent ev = FinalEvent(&f);
  job_.lost_head_sec = 0.0; /* only the job's first final misses the head */
  KeepFinal(f, ev);

  /* The final and what belongs to it (llm_context record, speaker, overlaps)
   * go out in one batch: the text worker's events of an earlier final must
   * not come between them (docs/LLM_INTERFACE.md: the record right after its
   * final; the python binding regroups the overlaps the same way). */
  std::vector<AsrEvent> group{ev};
  const int64_t llm_id = impl_->opt.llm_context ? ++llm_final_id_ : 0;
  std::optional<CorrectionJob> correction = FinalCorrection(f, ev, llm_id);
  if (llm_id > 0) group.push_back(LlmEvent(&f, ev, llm_id));
  if (f.has_speaker) AddSpeakerEvents(f, ev, &group);
  sink_.Batch([&](const EventSink::Deliver& deliver) {
    for (const AsrEvent& e : group) deliver(e);
  });
  /* after the delivery: the worker's llm_update finds the final's id even when it finishes at once */
  if (correction) correction_->Enqueue(std::move(*correction));

  if (f.has_speaker) {
    SegmentNative seg{in.speech_t0, in.speech_t1, f.text, in.speaker, !f.overlaps.empty(), f.backchannel};
    EmitTurns(impl_->merger.Add(seg)); /* channel speakers: turns across the channels, in finalize order */
  }
  EmitMetrics();
}

void Engine::FinalText(FinalDraft* f) {
  const auto& opt = impl_->opt;
  const std::string& raw = f->said.text;
  f->language = f->said.lang.empty() ? opt.language : f->said.lang;
  f->japanese = f->language == "ja";
  f->text_later = !opt.final_postprocess && f->japanese && correction_ &&
                  (correction_->SeibunkaOn() || correction_->CorrectionOn());
  const auto start = std::chrono::steady_clock::now();
  f->text = !f->japanese    ? PostprocessLang(raw, f->language)
            : f->text_later ? TrimAscii(raw)
                            : PostprocessText(raw, f->said.times, f->in.cut_end, opt.llm_context ? &f->edits : nullptr);
  if (opt.punctuation >= 1 && !f->text_later)
    stats_.punctuation_wall_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void Engine::AccountFinal(FinalDraft& f) {
  const FinalPiece& in = f.in;
  f.audio_sec = static_cast<double>(in.n) / kSampleRate;
  stats_.audio_sec_total += f.audio_sec;
  stats_.wall_sec_total += f.said.wall;
  stats_.last_rtf = f.audio_sec > 0 ? f.said.wall / f.audio_sec : 0.0;
  if (!Auditing()) return;
  const std::string where = "\"t0\":" + FormatFixed(in.t0, 6) + ",\"t1\":" + FormatFixed(in.t1, 6) +
                            ",\"sp0\":" + FormatFixed(in.speech_t0, 6) + ",\"sp1\":" + FormatFixed(in.speech_t1, 6) +
                            ",\"cut_start\":" + (in.cut_start ? "1" : "0") + ",\"raw\":" + JsonQuote(f.said.text);
  if (TrimAscii(f.said.text).empty())
    Audit("drop", where + ",\"why\":\"empty_decode\",\"peak_db\":" +
                      FormatFixed(20.0 * std::log10(LoudestFrameRms(in.audio, in.n) + 1e-9), 1));
  else
    Audit("final", where);
}

void Engine::FinalSpeech(FinalDraft* f) const {
  const FinalPiece& in = f->in;
  for (const auto& o : in.overlaps) {
    const double a = std::max(in.base_t0 + static_cast<double>(o.start) / kSampleRate, in.speech_t0);
    const double b = std::min(in.base_t0 + static_cast<double>(o.end) / kSampleRate, in.speech_t1);
    if (b > a) f->overlaps.push_back({a, b, o.speaker});
  }
  const double bc_sec = impl_->opt.turns.backchannel_seconds;
  const double sec = in.speech_t1 - in.speech_t0;
  const std::string said = TrimAscii(f->text);
  f->backchannel = diarizer_ && sec <= 2.0 * bc_sec &&
                   ((!said.empty() && IsPureBackchannelText(said)) || (sec <= bc_sec && Utf8Length(said) <= 4));
  f->has_speaker = diarizer_ || ChannelSpeakerJob();
  f->host_shift = HostShift(job_.offset);
  /* Phase 19: absolute char times (python _char_stamps) */
  const std::vector<float>& times = f->said.times;
  if (times.empty() || PlainChars(f->said.text).size() != times.size()) return;
  for (float t : times) f->char_times.push_back(in.t0 + static_cast<double>(t));
  if (f->host_shift != 0.0)
    for (double t : f->char_times) f->host_char_times.push_back(t + f->host_shift);
}

AsrEvent Engine::FinalEvent(FinalDraft* f) {
  const FinalPiece& in = f->in;
  AsrEvent ev{};
  ev.type = ASR_EVENT_FINAL;
  ev.text = f->text.c_str();
  ev.raw_text = f->said.text.c_str();
  ev.spk_id = f->has_speaker ? in.speaker.c_str() : nullptr;
  ev.channel = job_.channel < 0 ? 0 : job_.channel;
  ev.t0_sec = in.t0;
  ev.t1_sec = in.t1;
  ev.speech_t0_sec = in.speech_t0;
  ev.speech_t1_sec = in.speech_t1;
  ev.rtf = stats_.last_rtf;
  ev.audio_sec = f->audio_sec;
  ev.language = f->language.c_str();
  ev.lost_head_sec = job_.lost_head_sec;
  ev.wall_sec = f->said.wall;
  ev.provider_used = impl_->provider_used.c_str();
  ev.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ev.turn_index = -1;
  ev.speaker_count = in.speaker_count;
  ev.overlapped = f->overlaps.empty() ? 0 : 1;
  ev.backchannel = f->backchannel ? 1 : 0;
  const std::vector<double>& chars = f->host_char_times.empty() ? f->char_times : f->host_char_times;
  ev.char_times = chars.empty() ? nullptr : chars.data();
  ev.char_count = static_cast<int32_t>(chars.size());
  FillIdentity(&ev, job_.offset + in.speech_t0, job_.offset + in.speech_t1, in.speaker);
  StampUnix(&ev, job_.offset);
  return ev;
}

void Engine::KeepFinal(const FinalDraft& f, const AsrEvent& ev) {
  const double t0 = job_.offset + f.in.speech_t0, t1 = job_.offset + f.in.speech_t1;
  TranscriptSegmentNative seg;
  seg.start = t0; /* session time: no overlap after a reset */
  seg.end = t1;
  seg.text = f.text;
  seg.speaker_live = f.has_speaker ? f.in.speaker : std::string();
  seg.overlapped = !f.overlaps.empty();
  seg.backchannel = f.backchannel;
  seg.lost_head_sec = ev.lost_head_sec;
  seg.channel = ev.channel;
  if (!f.char_times.empty()) {
    const std::u32string plain = PlainChars(f.said.text);
    for (size_t i = 0; i < plain.size(); ++i) seg.chars.push_back({plain[i], job_.offset + f.char_times[i]});
  }
  transcript_.AddFinal(std::move(seg));
  /* a fixed channel among speakers by voice is not in the list: the list is the voices' */
  if (ChannelSpeakerJob() && !SpeakersByVoice() && !f.in.speaker.empty()) impl_->channel_speakers.AddFinal(f.in.speaker, t0, t1);
}

/* off the ASR path: 正文化, the n-gram and the re-decode run on the text worker */
std::optional<CorrectionJob> Engine::FinalCorrection(const FinalDraft& f, const AsrEvent& ev, int64_t llm_id) {
  if (!correction_ || !f.japanese || !(f.text_later || correction_->SeibunkaOn() || !f.said.tokens.empty())) return std::nullopt;
  CorrectionJob job;
  job.id = ++correction_id_;
  job.llm_id = llm_id;
  job.text = f.text;
  if (correction_->CorrectionOn()) { /* 正文化 alone needs neither */
    job.tokens = f.said.tokens;
    if (f.in.audio && f.in.n > 0) job.audio.assign(f.in.audio, f.in.audio + f.in.n);
  }
  job.times = f.said.times;
  job.cut_end = f.in.cut_end;
  job.postprocess = f.text_later;
  job.overlapped = !f.overlaps.empty();
  job.t0_unix = ev.t0_unix;
  job.t1_unix = ev.t1_unix;
  job.session_t0 = job_.offset + f.in.speech_t0;
  job.session_t1 = job_.offset + f.in.speech_t1;
  job.channel = ev.channel;
  return job;
}

namespace {

/* how reliable the input was, for the LLM's judgement: speech level (RMS of 20 ms frames within
 * 40 dB of the loudest), peak, clipped samples of the final's own audio */
void AddAudioLevel(const float* audio, int32_t n, LlmFinal* f) {
  constexpr int32_t kFrame = 320;
  double peak = 0.0;
  int32_t clipped = 0;
  for (int32_t i = 0; i < n; ++i) {
    const double a = std::fabs(audio[i]);
    peak = std::max(peak, a);
    clipped += a >= 0.999;
  }
  std::vector<double> energy;
  for (int32_t i = 0; i + kFrame <= n; i += kFrame) {
    double e = 0.0;
    for (int32_t k = 0; k < kFrame; ++k) e += static_cast<double>(audio[i + k]) * audio[i + k];
    energy.push_back(e / kFrame);
  }
  const double top = energy.empty() ? 0.0 : *std::max_element(energy.begin(), energy.end());
  double sum = 0.0;
  int32_t count = 0;
  for (double e : energy)
    if (e >= top * 1e-4) {
      sum += e;
      ++count;
    }
  f->has_audio = true;
  f->audio_speech_dbfs = 10.0 * std::log10((count ? sum / count : 0.0) + 1e-12);
  f->audio_peak_dbfs = 20.0 * std::log10(peak + 1e-9);
  f->audio_clipped = clipped;
}

}  // namespace

/* python _emit_llm_context: right after its final (same id) */
AsrEvent Engine::LlmEvent(FinalDraft* d, const AsrEvent& ev, int64_t id) {
  const FinalPiece& in = d->in;
  const auto& opt = impl_->opt;
  const double hs = d->host_shift;
  LlmFinal f;
  f.id = id;
  f.t0 = in.t0 + hs;
  f.t1 = in.t1 + hs;
  f.speech_t0 = in.speech_t0 + hs;
  f.speech_t1 = in.speech_t1 + hs;
  f.speaker = d->has_speaker ? &in.speaker : nullptr;
  f.overlapped = !d->overlaps.empty();
  f.backchannel = d->backchannel;
  f.cut_end = in.cut_end;
  f.text = d->text;
  f.raw_text = d->said.text;
  f.tokens = &d->said.tokens;
  f.token_t0 = in.t0 + hs;
  f.low_logprob = opt.llm_low_logprob;
  f.edits = std::move(d->edits);
  f.punctuation = opt.punctuation == 2 ? "model" : (opt.punctuation == 1 ? "rule" : "off");
  f.numerals = opt.numerals_digits ? "digits" : "kanji";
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
  for (const auto& o : d->overlaps) f.overlaps.push_back({o.speaker, o.t0 + hs, o.t1 + hs});
  f.char_times = d->host_char_times.empty() ? &d->char_times : &d->host_char_times;
  if (in.audio && in.n > 0) AddAudioLevel(in.audio, in.n, &f);
  {
    std::lock_guard<std::mutex> lk(llm_mu_);
    llm_refs_.push_back({id, job_.offset + in.speech_t0, job_.offset + in.speech_t1, ev.t0_unix,
                         d->has_speaker ? in.speaker : std::string()});
    if (llm_refs_.size() > 4096) llm_refs_.pop_front();
  }
  d->llm_json = LlmContextJson(f);
  AsrEvent le{};
  le.type = ASR_EVENT_LLM_CONTEXT;
  le.text = d->llm_json.c_str();
  le.t0_sec = in.t0;
  le.t1_sec = in.t1;
  le.speech_t0_sec = in.speech_t0;
  le.speech_t1_sec = in.speech_t1;
  le.spk_id = ev.spk_id;
  le.turn_index = -1;
  le.speaker_count = in.speaker_count;
  StampUnix(&le, job_.offset);
  return le;
}

void Engine::AddSpeakerEvents(const FinalDraft& f, const AsrEvent& ev, std::vector<AsrEvent>* group) const {
  AsrEvent se = ev;
  se.type = ASR_EVENT_SPEAKER;
  se.t0_sec = se.speech_t0_sec = f.in.speech_t0; /* stream times: StampUnix moves them */
  se.t1_sec = se.speech_t1_sec = f.in.speech_t1;
  se.raw_text = nullptr;
  StampUnix(&se, job_.offset);
  group->push_back(se);
  for (const auto& o : f.overlaps) {
    AsrEvent oe{};
    oe.type = ASR_EVENT_OVERLAP;
    oe.spk_id = o.speaker.c_str();
    oe.other_spk_id = f.in.speaker.c_str();
    oe.t0_sec = oe.speech_t0_sec = o.t0;
    oe.t1_sec = oe.speech_t1_sec = o.t1;
    oe.backchannel = (o.t1 - o.t0) <= impl_->opt.turns.backchannel_seconds ? 1 : 0;
    oe.turn_index = -1;
    oe.speaker_count = f.in.speaker_count;
    StampUnix(&oe, job_.offset);
    group->push_back(oe);
  }
}

void Engine::EmitMetrics() {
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

}  // namespace sherpa_embed_asr
