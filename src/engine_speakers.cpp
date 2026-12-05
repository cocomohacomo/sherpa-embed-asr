/**
 * @file engine_speakers.cpp
 * @brief Engine: speakers during and after the meeting — relabel, voiceprints, the user's
 *        corrections (merge / move / rename) and the speaker list; diarization's
 *        speakers or the channels' (input_mode=separate, ChannelSpeakerBook).
 */
#include "engine_impl.hpp"
#include "error_code.hpp"

namespace sherpa_embed_asr {

namespace {
/* a speaker / voiceprint call's failure: the feature is off, or the request */
int32_t SpeakerErrCode(const std::string& why) {
  if (why.find("not enabled") != std::string::npos || why.find("no voiceprint store") != std::string::npos)
    return ASR_ERR_UNSUPPORTED;
  if (why.find("no labeled piece") != std::string::npos || why.find("no piece") != std::string::npos ||
      why.find("unknown speaker") != std::string::npos || why.find("no enrolled speaker") != std::string::npos)
    return ASR_ERR_NOT_FOUND;
  if (why.find("could not be opened") != std::string::npos) return ASR_ERR_ACCESS_DENIED; /* locked store */
  return TakeErrorCode(); /* what a lower layer noted (storage), else ASR_ERR_FAILED */
}
}  // namespace


bool Engine::ResetDiarization() {
  if (!impl_) return false;
  const bool ok = Drain();
  auto lock = WorkLock();
  transcript_.Clear();
  if (correction_) correction_->ClearSession();
  if (diarizer_) diarizer_->Reset();
  impl_->channel_speakers.Clear();
  impl_->merger.Clear();
  impl_->session_audio.Clear(true); /* the transcript's audio goes with it */
  /* continuous_time (B13): a new meeting, called between streams as
   * documented — the next stream starts the session axis at 0 again. Mid
   * stream the times go on (the rest of this stream must not collide with
   * the next one in the transcript). The finals' ids for user edits go with
   * the transcript. */
  /* a new meeting may be another room or microphone: the conditioner's
   * levels start again too (between streams only), so the same file gives
   * the same transcript whatever ran before it */
  if (!stream_open_)
    for (auto& c : impl_->channels) c->conditioner.Reset();
  if (impl_->opt.continuous_time && !stream_open_) {
    restart_axis_ = true;
    std::lock_guard<std::mutex> lk(llm_mu_);
    llm_refs_.clear();
  }
  PublishStats();
  return ok;
}

void Engine::ClearTranscript() {
  auto lock = WorkLock();
  transcript_.Clear();
  if (correction_) correction_->ClearSession(); /* new meeting: new terms */
}

int32_t Engine::Relabel(int32_t num_speakers) {
  if (!diarizer_) return 0;
  Drain(); /* python relabel_speakers: after the queued finals */
  auto lock = WorkLock();
  const std::vector<RelabelSegment> segs = diarizer_->Relabel(num_speakers);
  EmitRelabel(segs, true);
  return static_cast<int32_t>(segs.size());
}

bool Engine::VoiceprintAvailable() const {
  return diarizer_ && diarizer_->VoiceprintEnabled();
}

int32_t Engine::LabelSpeaker(double t0, double t1, const char* speaker_id,
                             const char* display_name) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  /* host times: the session axis (continuous_time) or the current stream */
  const auto segs = diarizer_->LabelSpeaker(
      ToSession(t0), ToSession(t1), speaker_id ? speaker_id : "",
      display_name ? display_name : "", &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err, SpeakerErrCode(err));
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::RejectSpeaker(double t0, double t1, const char* speaker_id) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs =
      diarizer_->RejectSpeaker(ToSession(t0), ToSession(t1), speaker_id ? speaker_id : "", &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err, SpeakerErrCode(err));
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::UnlabelSpeaker(double t0, double t1) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs = diarizer_->UnlabelSpeaker(ToSession(t0), ToSession(t1), &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err, SpeakerErrCode(err));
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::MergeSpeakers(const char* from, const char* into) {
  if ((impl_->separate && !SpeakersByVoice()) || !impl_->channel_speakers.Empty()) {
    SetLastError("the speakers are the input channels (input_mode=separate): rename them instead", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs = diarizer_->MergeSpeakers(from ? from : "", into ? into : "", &err);
  if (segs.empty()) {
    SetLastError(err.empty() ? "nothing to merge" : err, SpeakerErrCode(err));
    return -1;
  }
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::MoveSegment(double t0, double t1, const char* speaker_id, std::string* new_id) {
  if ((impl_->separate && !SpeakersByVoice()) || !impl_->channel_speakers.Empty()) {
    SetLastError("the speakers are the input channels (input_mode=separate): rename them instead", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs =
      diarizer_->MoveSegment(ToSession(t0), ToSession(t1), speaker_id ? speaker_id : "", &err, new_id);
  if (segs.empty()) {
    SetLastError(err.empty() ? "no piece at that time" : err, SpeakerErrCode(err));
    return -1;
  }
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

std::string Engine::LabelRequestsJson(int32_t k, double min_sec) {
  if (!diarizer_) return "[]";
  /* the pieces labeled so far: no Drain (a poll must not wait for the queue) */
  auto lock = WorkLock();
  return diarizer_->LabelRequestsJson(k, min_sec);
}

int32_t Engine::RenameSpeaker(const char* speaker_id, const char* display_name) {
  if (speaker_id && *speaker_id) {
    Drain();
    auto lock = WorkLock();
    /* a channel speaker (spoken, or a channel of this stream not yet heard) */
    bool channel = impl_->channel_speakers.Has(speaker_id);
    for (const auto& c : impl_->channels)
      if (c->index >= 0 && c->speaker == speaker_id) channel = true;
    if (channel) {
      const auto segs = impl_->channel_speakers.Rename(speaker_id, display_name ? display_name : "");
      if (segs.empty()) return 0;
      EmitRelabel(segs, "user");
      return static_cast<int32_t>(segs.size());
    }
  }
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  if (!speaker_id || !*speaker_id) {
    SetLastError("speaker_id required", ASR_ERR_INVALID_ARGUMENT);
    return -1;
  }
  diarizer_->RenameSpeaker(speaker_id, display_name ? display_name : "");
  /* hosts redraw from the relabel events, which now carry the name */
  const auto segs = diarizer_->HistoryRows(); /* unchanged ids, now with the name */
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

std::string Engine::SpeakersJson() const {
  auto lock = WorkLock();
  if (!impl_->channel_speakers.Empty()) return impl_->channel_speakers.Json(); /* input_mode=separate */
  return diarizer_ ? diarizer_->SpeakersJson() : "[]";
}

std::string Engine::VoiceprintSuggestJson(int32_t k) const {
  auto lock = WorkLock();
  return diarizer_ ? diarizer_->SuggestJson(k) : "[]";
}

bool Engine::SaveVoiceprint(const std::string& path) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return false;
  }
  auto lock = WorkLock();
  std::string err;
  if (!diarizer_->SaveVoiceprint(UserPath(path), &err)) { /* relative: under the user folder */
    SetLastError(err.empty() ? "voiceprint save failed" : err, SpeakerErrCode(err));
    return false;
  }
  return true;
}

bool Engine::DeleteVoiceprint(const std::string& speaker_id) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return false;
  }
  auto lock = WorkLock();
  std::string err;
  if (!diarizer_->DeleteVoiceprint(speaker_id, &err)) {
    SetLastError(err.empty() ? "voiceprint delete failed" : err, SpeakerErrCode(err));
    return false;
  }
  return true;
}

bool Engine::ReloadVoiceprint() {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return false;
  }
  auto lock = WorkLock();
  std::string err;
  if (!diarizer_->ReloadVoiceprint(&err)) {
    SetLastError(err.empty() ? "voiceprint reload failed" : err, SpeakerErrCode(err));
    return false;
  }
  return true;
}

std::string Engine::VoiceprintProfilesJson() const {
  auto lock = WorkLock();
  return diarizer_ ? diarizer_->ProfilesJson() : "[]";
}

int32_t Engine::EnrollSpeaker(const float* samples, int32_t n,
                              const char* speaker_id,
                              const char* display_name) {
  if (!diarizer_) {
    SetLastError("diarization off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  auto lock = WorkLock();
  std::string err;
  const int32_t added = diarizer_->EnrollSpeaker(
      samples, n, speaker_id ? speaker_id : "",
      display_name ? display_name : "", &err);
  if (added < 0) {
    SetLastError(err.empty() ? "enroll failed" : err, SpeakerErrCode(err));
    return -1;
  }
  return added;
}

}  // namespace sherpa_embed_asr
