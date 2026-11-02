/**
 * @file transcript.hpp
 * @brief Session transcript + export (python transcript.TranscriptStore).
 *
 * Finals and the latest relabel batch of a session; JSON / SRT / WebVTT /
 * text with the corrected speaker of every segment. Byte-identical to the
 * python reference (3-decimal times, subtitle ms = floor(t*1000+0.5)).
 */
#ifndef SHERPA_EMBED_ASR_TRANSCRIPT_HPP_
#define SHERPA_EMBED_ASR_TRANSCRIPT_HPP_

#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/diarization.hpp"

namespace sherpa_embed_asr {

struct TranscriptSegmentNative {
  double start = 0.0;
  double end = 0.0;
  std::string text;
  std::string speaker_live;
  std::vector<std::pair<std::string, double>> chars; /* UTF-8 char, abs time */
  bool overlapped = false;
  bool backchannel = false;
};

class TranscriptNative {
 public:
  void Clear();
  void AddFinal(TranscriptSegmentNative seg); /* ignored when text is empty */
  void SetRelabel(const std::vector<RelabelSegment>& segs) { relabel_ = segs; }
  std::string SpeakerOf(const TranscriptSegmentNative& s) const;
  /** fmt: json | srt | vtt | txt (text). false for an unknown format. */
  bool Export(const std::string& fmt, std::string* out) const;
  size_t size() const { return segments_.size(); }

 private:
  std::vector<TranscriptSegmentNative> segments_;
  std::vector<RelabelSegment> relabel_;
  std::string Json() const;
  std::string Cues(char sep, bool voice) const;
  std::string Text() const;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_TRANSCRIPT_HPP_ */
