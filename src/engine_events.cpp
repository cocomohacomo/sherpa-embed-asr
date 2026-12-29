/**
 * @file engine_events.cpp
 * @brief Engine: turn / relabel events, the speaker identity of an event, llm_context speaker updates.
 */
#include <algorithm>
#include <optional>
#include "engine_impl.hpp"
#include "text_format.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"

namespace sherpa_embed_asr {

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

bool Engine::ChannelSpeakerJob() const {
  if (job_.channel < 0) return false;
  if (!SpeakersByVoice()) return true;
  return job_.channel < static_cast<int32_t>(impl_->channels.size()) &&
         impl_->Ch(static_cast<size_t>(job_.channel)).fixed_speaker;
}

int32_t Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch) {
  return EmitRelabel(segs, final_batch ? "final" : "live");
}

int32_t Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, const char* kind) {
  if (segs.empty()) return 0;
  EmitLlmSpeakerUpdates(segs, kind);
  transcript_.SetRelabel(segs);
  std::vector<std::string> names(segs.size());
  for (size_t i = 0; i < segs.size(); ++i) names[i] = SpeakerDisplayName(segs[i].to);
  std::vector<size_t> send; /* the pieces to send, in batch order */
  send.reserve(segs.size());
  const bool by_user = std::string(kind) == "user";
  for (size_t i = 0; i < segs.size(); ++i) {
    if (impl_->opt.relabel_changed_only) {
      const auto [it, first] = impl_->relabel_told.try_emplace(SpeakerBook::PieceKey(segs[i].t0, segs[i].t1),
                                                               segs[i].to, names[i]);
      /* first: the host has the live id from the final; whether it has the
       * name is not known, so a named piece goes out, and the user's own edit
       * in any case (it may have cleared a name) */
      const bool changed = first ? by_user || !names[i].empty() || segs[i].to != segs[i].from
                                 : it->second.first != segs[i].to || it->second.second != names[i];
      if (!changed) continue;
      it->second = {segs[i].to, names[i]};
    }
    send.push_back(i);
  }
  for (size_t k = 0; k < send.size(); ++k) {
    const size_t i = send[k];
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
    ev.turn_index = static_cast<int32_t>(k);
    ev.speaker_count = static_cast<int32_t>(send.size());
    ev.provider_used = impl_->provider_used.c_str();
    ev.text = kind;
    if (!names[i].empty()) ev.speaker_name = names[i].c_str(); /* user-given display name */
    StampUnix(&ev, off);
    Emit(ev);
  }
  return static_cast<int32_t>(send.size());
}

/* llm_context schema /2: a final's speaker changed (relabel live / final /
 * the user's correction) -> llm_update kind=speaker for its id */
void Engine::EmitLlmSpeakerUpdates(const std::vector<RelabelSegment>& segs, const char* kind) {
  if (!impl_->opt.llm_context) return;
  /* segs by start time: each final looks only at the pieces near it (a live
   * relabel sends every piece of the session; 4096 finals x all pieces was
   * a quadratic scan under llm_mu_). The first piece in the batch order that
   * covers half the final decides, as before. */
  std::vector<size_t> order(segs.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return segs[a].t0 < segs[b].t0; });
  double max_len = 0.0;
  for (const auto& g : segs) max_len = std::max(max_len, g.t1 - g.t0);
  const bool by_user = std::string(kind) == "user";
  std::vector<std::string> out;
  {
    std::lock_guard<std::mutex> lk(llm_mu_);
    for (auto& r : llm_refs_) {
      const double len = std::max(1e-6, r.s1 - r.s0);
      /* pieces starting before the final's end and ending after its start */
      auto hi = std::lower_bound(order.begin(), order.end(), r.s1,
                                 [&](size_t i, double t) { return segs[i].t0 < t; });
      size_t best = segs.size();
      for (auto it = hi; it != order.begin();) {
        --it;
        const RelabelSegment& g = segs[*it];
        if (g.t0 + max_len < r.s0) break; /* no earlier piece reaches the final */
        if (std::min(r.s1, g.t1) - std::max(r.s0, g.t0) >= 0.5 * len) best = std::min(best, *it);
      }
      if (best == segs.size()) continue;
      const RelabelSegment& g = segs[best];
      if (g.to == r.speaker && !by_user) continue; /* unchanged (a user rename still reports) */
      r.speaker = g.to;
      const std::string name = SpeakerDisplayName(g.to);
      out.push_back(LlmUpdateJson(r.id, "speaker", ",\"speaker\":" + JsonQuote(g.to) + ",\"speaker_name\":" +
                                                      (name.empty() ? std::string("null") : JsonQuote(name)) +
                                                      ",\"by\":" + JsonQuote(kind)));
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
