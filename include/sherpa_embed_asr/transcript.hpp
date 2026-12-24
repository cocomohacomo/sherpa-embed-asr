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

#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/diarization.hpp"

namespace sherpa_embed_asr {

/* one character of a final and its absolute time: a code point, not a
 * UTF-8 string (16 bytes a character instead of ~40) */
struct TranscriptChar {
  char32_t c = 0;
  double t = 0.0;
};

struct TranscriptSegmentNative {
  double start = 0.0;
  double end = 0.0;
  std::string text;
  std::string normalized; /* 正文化 (docs/SEIBUNKA.md) */
  bool has_normalized = false; /* arrived; an empty 正文 (only an interjection) hides the segment */
  std::string speaker_live;
  std::vector<TranscriptChar> chars; /* char, abs time */
  bool overlapped = false;
  bool backchannel = false;
  bool edited = false; /* the user's text (EditText): a 正文 that comes later does not replace it */
  double lost_head_sec = 0.0; /* the start the engine no longer held (JSON export only) */
  int32_t channel = 0; /* input channel: two channels may have a final of the same times (not saved) */
};

class TranscriptNative {
 public:
  /* Thread-safe: finals come from the ordered worker, corrections from the
   * correction worker, exports from the API thread. */
  void Clear();
  void AddFinal(TranscriptSegmentNative seg); /* ignored when text is empty */
  void SetRelabel(const std::vector<RelabelSegment>& segs) {
    std::lock_guard<std::mutex> lock(mu_);
    relabel_ = segs;
  }
  /** An applied correction: the segment [start, end] whose text is @p original
   *  takes @p text (char times are dropped when the length changed). */
  bool ReplaceText(double start, double end, const std::string& original, const std::string& text,
                   int32_t channel = 0);
  /** The user's edit of the segment overlapping [start, end] most: it becomes
   *  the text and the 正文 (exports use it). *before = what it showed.
   *  false when no segment overlaps. */
  bool EditText(double start, double end, const std::string& text, std::string* before);
  /** The 正文 of the segment [start, end]: SRT / VTT / TXT use it, JSON keeps both.
   *  A segment the user edited keeps the user's text (true all the same). */
  bool SetNormalized(double start, double end, const std::string& text, int32_t channel = 0);
  std::string SpeakerOf(const TranscriptSegmentNative& s) const;
  /** fmt: json | srt | vtt | txt (text). false for an unknown format. */
  bool Export(const std::string& fmt, std::string* out) const;
  /** Saved sessions (docs/STORAGE.md): segments + the latest relabel batch.
   *  LoadBytes replaces them only when the bytes parse. */
  std::string SaveBytes() const;
  bool LoadBytes(const std::string& bytes, std::string* err);
  size_t size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return segments_.size();
  }

 private:
  mutable std::mutex mu_;
  std::vector<TranscriptSegmentNative> segments_;
  std::vector<RelabelSegment> relabel_;
  std::string Json() const;
  std::string Cues(char sep, bool voice) const;
  std::string Text() const;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_TRANSCRIPT_HPP_ */
