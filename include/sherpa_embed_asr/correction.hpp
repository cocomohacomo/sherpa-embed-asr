/**
 * @file correction.hpp
 * @brief Context correction of finals by choice, not generation
 *        (docs/LFM_CORRECTION.md). On a background thread, per final:
 *
 *  1. detect  — the whole final goes through LFM2.5 once (in-process,
 *     prefill only); LM surprisal + ASR token log-prob flag spans;
 *  2. propose — LFM's next-token candidates at each span (+ the user's
 *     dictionary terms);
 *  3. hear    — the final's audio is decoded again with the candidates as
 *     hotwords; only what the recognizer then outputs, inside the flagged
 *     spans, becomes an option (the LLM cannot hear, the ASR can);
 *  4. choose  — a choice question over the whole sentence (recognized vs
 *     re-decoded), answered by LFM sentence log-likelihood:
 *     P >= auto_prob → applied (ASR_EVENT_CORRECTION, applied=1, exports
 *     updated); P >= suggest_prob → suggestion for the user (applied=0).
 *
 *  Weakness counter-measures on the same scorer: commas the punctuation
 *  model over-inserts are dropped when LFM prefers the sentence without
 *  them (comma_delta); a final another voice overlapped is never changed
 *  automatically (suggestion only).
 */
#ifndef SHERPA_EMBED_ASR_CORRECTION_HPP_
#define SHERPA_EMBED_ASR_CORRECTION_HPP_

#include <map>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/decoded.hpp"
#include "sherpa_embed_asr/lfm_scorer.hpp"
#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/homophone.hpp"
#include "sherpa_embed_asr/seibunka.hpp"
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "sherpa_embed_asr/term_graph.hpp"

namespace sherpa_embed_asr {

using CharSpan = std::pair<size_t, size_t>; /* [begin, end) in code points */

/** Raw text with 【】 around the characters of tokens whose log-prob is below
 *  threshold ("" when none is); adjacent marks merge. */
std::string MarkLowConfidence(const std::vector<AsrToken>& tokens, double threshold);
/** Levenshtein distance in code points. */
int32_t CharEditDistance(const std::string& a, const std::string& b);
/** Code points of the tokens (whitespace dropped) and each one's token log-prob. */
std::u32string TokenChars(const std::vector<AsrToken>& tokens, std::vector<double>* logprobs);
/** Flag a char when logprob <= low_logprob, or when LM surprisal >= lm_surprisal
 *  and logprob <= lm_min_logprob; runs of flags become spans of <= max_len. */
std::vector<CharSpan> FlagSpans(const std::vector<double>& logprobs, const std::vector<double>& surprisal,
                                double low_logprob, double lm_surprisal, double lm_min_logprob,
                                size_t max_len = 4);
/** Every edit turning @p a into @p b lies within a span (± slack chars). */
bool ChangesInside(const std::u32string& a, const std::u32string& b, const std::vector<CharSpan>& spans,
                   size_t slack = 1);
/** @p text with 【】 around the spans. */
std::string MarkSpans(const std::u32string& text, const std::vector<CharSpan>& spans);
/** Acoustic check of a variant: substitutions / insertions need the new
 *  characters more confident than the replaced ones (and above low_logprob);
 *  a pure deletion needs the deleted characters at or below low_logprob;
 *  a change of kana script only (じろじろ → ジロジロ) never passes. */
bool AcousticallyBetter(const std::u32string& a, const std::vector<double>& a_lp, const std::u32string& b,
                        const std::vector<double>& b_lp, double low_logprob);
/** How the changes from @p a to @p b fall: every change region inside a
 *  flagged span (± slack) or a "term swap" — kana in @p a replaced by an
 *  occurrence of a session term in @p b (same sound, the session's
 *  spelling: ほんとに → 本当に). *only_swaps: no region needed a span.
 *  false when any region is neither (a deletion of a tail, a new word). */
bool ChangesAllowed(const std::u32string& a, const std::u32string& b, const std::vector<CharSpan>& spans,
                    const std::vector<std::u32string>& terms, size_t slack, bool* only_swaps);
/** Term spans of a text: katakana runs of 3+ and kanji runs of 2+ characters. */
std::vector<CharSpan> TermSpans(const std::u32string& text);
/** [{"text": .., "prob": ..}, ...] */
std::string CorrectionOptionsJson(const std::vector<std::pair<std::string, double>>& options);

/** The model path: $ASR_CORRECTION_GGUF, else option correction_model. */
std::string CorrectionModelPath(const std::string& option_path);

struct CorrectionParams {
  double auto_prob = 0.9;
  double suggest_prob = 0.1;
  double low_logprob = -0.5;
  double lm_surprisal = 10.5;
  double lm_min_logprob = -0.05;
  int32_t candidates = 4;
  int32_t max_spans = 3; /* spans proposed per final (weakest first) */
  float hotword_score = 2.f;
  double comma_delta = -3.0; /* 0 = keep every comma */
  bool repack = true;        /* llama.cpp weight repacking: ~1.5x faster, +~185 MB */
  /* session terms fed back into the re-decode (docs/LFM_HOTWORDS_OPENVINO.md) */
  int32_t session_terms = 0;     /* pool size; 0 = off */
  double term_asr_min = -0.1;    /* a term's mean ASR log-prob at least this */
  double term_lm_max = 6.0;      /* and its mean LFM surprisal at most this */
  float term_score = 1.5f;       /* hotword boost of pool terms */
  /* light backend (docs/LIGHT_CORRECTION.md): the character n-gram detects
   * and chooses, the session's keywords come from a co-occurrence graph
   * (TextRank) instead of LFM — no llama.cpp */
  bool light = true;
  std::string light_lm;              /* the n-gram (configs/seibunka_ngram.bin) */
  double light_surprisal = 11.0;     /* flag: n-gram surprisal (nats per char) ... */
  int32_t term_min_count = 2;        /* a pool term recurred at least this often */
  bool redecode_span = false;        /* hear the word-bounded windows of the spans only (not the whole final) */
  int32_t span_context = 1;          /* words of context each side of a window */
  double redecode_logprob = -1.0;    /* re-decode when a flagged char's ASR log-prob is at most this */
  /* queued finals with their correction stage; older ones beyond this keep only
   * 正文化 (a final is never dropped: docs/TEXT_WORKER.md) */
  int32_t queue_max = 64;
  /* stages: correction (detect / re-decode / choose) and 正文化 */
  bool correction = true;
  bool seibunka = false;
  SeibunkaParams sb;
  std::string seibunka_dict;     /* models/seibunka/kana_kanji.tsv */
  /* 正文化 scorer: a character n-gram (configs/seibunka_ngram.bin) when it
   * loads — no llama.cpp needed — else LFM2.5 (docs/SEIBUNKA_TINY.md) */
  std::string seibunka_lm;
  std::string seibunka_keep;     /* configs/seibunka_keep.tsv: spellings kept in kana */
  std::string seibunka_ranker;   /* BiGRU candidate ranker mixed into the n-gram ("" = off) */
  double seibunka_ranker_weight = 0.5;
  double seibunka_single_margin = 5.0;
  /* same-reading spellings: pending choices for the user (docs/HOMOPHONE.md) */
  bool homophone = true;
  HomophoneParams homophone_params;
  bool homophone_keep_evidence = true; /* ClearSession keeps the user's picks */
};

struct CorrectionJob {
  int64_t id = 0;
  std::string text;              /* the final as emitted */
  std::vector<AsrToken> tokens;  /* with log-probs */
  std::vector<float> audio;      /* the final's PCM, 16 kHz */
  std::vector<float> times;      /* char start times (punctuation pauses) */
  bool cut_end = false;
  bool overlapped = false;
  /* text is the ASR's own text: punctuation / dictionary / numerals run here
   * first (final_postprocess=false), and a NORMALIZED event always follows */
  bool postprocess = false;
  double t0_unix = 0.0, t1_unix = 0.0;
  double session_t0 = 0.0, session_t1 = 0.0; /* transcript key */
  /* backlog: the correction stage is skipped (audio / tokens freed), 正文化 still runs */
  bool degraded = false;
  std::string asr_text;          /* the ASR's own text (the NORMALIZED original) */
  std::chrono::steady_clock::time_point queued{}; /* Final -> NORMALIZED latency */
};

struct CorrectionResult {
  int64_t id = 0;
  bool applied = false;
  std::string original, text;
  double prob = 0.0;
  std::string options_json;
  double t0_unix = 0.0, t1_unix = 0.0, session_t0 = 0.0, session_t1 = 0.0;
  bool normalized = false; /* 正文化 of the final (ASR_EVENT_NORMALIZED), not a correction */
  bool update = false;     /* a second NORMALIZED of a final: its 正文 after an applied correction */
};

struct CorrectionHooks {
  /** Decode the audio again with these hotwords (sherpa format): tokens
   *  with their log-probs (the acoustic side of the decision). */
  std::function<std::vector<AsrToken>(const std::vector<float>& audio, const std::string& hotwords)> redecode;
  /** The final's text pipeline (punctuation, dictionary, numerals) on a raw text. */
  std::function<std::string(const std::string& raw, const std::vector<float>& times, bool cut_end)> postprocess;
  std::function<void(const CorrectionResult&)> emit;
  std::string dictionary_hotwords; /* user terms, already in sherpa format */
  std::function<std::string()> live_hotwords; /* terms added during the session (sherpa format) */
};

class CorrectionRuntime {
 public:
  CorrectionRuntime() = default;
  ~CorrectionRuntime() { Shutdown(); }
  CorrectionRuntime(const CorrectionRuntime&) = delete;
  CorrectionRuntime& operator=(const CorrectionRuntime&) = delete;

  /** Load the GGUF (in-process llama.cpp) and start the worker; false + *err otherwise. */
  bool Init(const std::string& model, CorrectionParams params, CorrectionHooks hooks, std::string* err);
  void Shutdown();
  bool Available() const { return thread_.joinable(); }
  /** Queue one final (dropped when 64 are already waiting). */
  bool Enqueue(CorrectionJob job);
  /** Block until the queue is empty and the worker idle (tests, flush). */
  void Wait();
  /** Wait() with a limit; false on timeout (the worker keeps going). */
  bool WaitFor(double seconds);
  /** Finals whose correction stage was skipped under backlog. */
  int64_t Degraded() const { return degraded_; }
  /** Final -> result latency (enqueue to emit): max and mean seconds. */
  double LatencyMaxSec() const { return lat_max_us_ / 1e6; }
  double LatencyMeanSec() const { return lat_n_ ? lat_sum_us_ / 1e6 / static_cast<double>(lat_n_) : 0.0; }
  int64_t Pending();
  /** Forget the session terms (new meeting). */
  void ClearSession();
  std::vector<std::string> SessionTerms();
  int64_t Applied() const { return applied_; }
  int64_t Normalized() const { return normalized_; }
  bool SeibunkaOn() const { return p_.seibunka; }
  bool CorrectionOn() const { return p_.correction; }
  /** Why 正文化 is off although asked for ("" when on or not asked). */
  const std::string& SeibunkaWarning() const { return seibunka_warning_; }
  /** Why the correction stage is off although asked for (no LFM / llama.cpp). */
  const std::string& CorrectionWarning() const { return correction_warning_; }
  /** Why the LLM scorer did not load and the n-gram took over ("" = it loaded or was not asked). */
  const std::string& LlmFallback() const { return llm_fallback_; }
  /** "ngram" (light) / "lfm" ("" when the correction is off). */
  const char* CorrectionScorer() const { return !p_.correction ? "" : p_.light ? "ngram" : "llm"; }
  /** "ngram" / "ngram+ranker" / "llm" ("" when 正文化 is off). */
  const char* SeibunkaScorer() const {
    return !p_.seibunka ? "" : sb_scorer_ != &ngram_ ? "llm" : ranker_.Loaded() ? "ngram+ranker" : "ngram";
  }
  int64_t Suggested() const { return suggested_; }
  /* the kana-kanji table / character n-gram once loaded (const lookups:
   * any thread; learned hotwords, docs/SPEAKER_HOTWORD_PLAN.md §5) */
  const KanaKanjiDict* Dict() const { return dict_.Loaded() ? &dict_ : nullptr; }
  const NgramScorer* Ngram() const { return ngram_.Loaded() ? &ngram_ : nullptr; }
  /** Pending homophone choices of the session (JSON array, docs/HOMOPHONE.md). */
  std::string HomophonesJson();
  /** The user's picks as "reading\tspelling\tnats" lines / add such lines. */
  std::string HomophoneEvidence();
  int32_t AddHomophoneEvidence(const std::string& lines);
  /** Replace the evidence lines (does not drop finals already in the session). */
  int32_t ReplaceHomophoneEvidence(const std::string& lines);
  /** Dictionary hotwords for the re-decode, updated when the host replaces the dictionary. */
  void SetDictionaryHotwords(std::string lines);
  /** The user's pick: one normalized result per final whose text changed
   *  (the caller emits them); empty + *err for an unknown id. */
  std::vector<CorrectionResult> ChooseHomophone(int64_t choice_id, const std::string& text, std::string* err);
  double WallSec() const { return wall_us_ / 1e6; }
  double CpuSec() const { return cpu_us_ / 1e6; }
  /** The decision for one final (worker thread; synchronous for tests):
   *  correction results, then the 正文化 of the (corrected) final. */
  std::vector<CorrectionResult> Process(CorrectionJob& job);

 private:
  std::vector<CorrectionResult> ProcessCorrection(const CorrectionJob& job);
  void Main();
  std::string DropCommas(const std::string& text);
  std::vector<AsrToken> RedecodeOffThread(const std::vector<float>& audio, const std::string& hot);
  /* redecode_span: the spans (and the session terms' readings) widened to
   * word boundaries + span_context words, each window's audio heard again
   * alone; the final with the windows replaced ("" when nothing to hear). */
  std::u32string RedecodeWindows(const CorrectionJob& job, const std::u32string& plain, const std::vector<double>& lps,
                                 const std::vector<CharSpan>& spans, const std::vector<std::string>& pool,
                                 const std::string& hot, std::vector<double>* heard_lp);
  /* word starts of plain (+ plain.size()): longest spellings / readings of the
   * kana-kanji table, else runs of one script */
  std::vector<size_t> WordCuts(const std::u32string& plain) const;

  CorrectionParams p_;
  CorrectionHooks hooks_;
  LfmScorer scorer_;
  NgramScorer ngram_;
  SeibunkaRanker ranker_;
  TextScorer* sb_scorer_ = nullptr; /* 正文化: &ngram_ or &scorer_ */
  std::string correction_warning_;
  std::string llm_fallback_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<CorrectionJob> queue_;
  /* the costly stage after 正文化: a final's 正文 goes out first, its correction
   * follows when the worker has no 正文 to do (an applied one updates the 正文) */
  std::deque<CorrectionJob> corr_queue_;
  std::vector<CorrectionResult> ProcessLater(CorrectionJob& job);
  CorrectionResult Normalize(const CorrectionJob& job, const std::string& text, bool update);
  bool busy_ = false;
  std::atomic<bool> stop_{false};
  std::atomic<int64_t> applied_{0}, suggested_{0}, normalized_{0}, wall_us_{0}, cpu_us_{0};
  std::atomic<int64_t> degraded_{0}, lat_max_us_{0}, lat_sum_us_{0}, lat_n_{0};
  KanaKanjiDict dict_;
  Seibunka seibunka_;          /* worker thread only */
  /* homophone choices: the worker adds finals, the host's thread picks */
  std::mutex homo_mu_;
  HomophoneSession homo_;
  bool homo_on_ = false;
  struct FinalMeta {
    double t0_unix, t1_unix, session_t0, session_t1;
  };
  std::map<int64_t, FinalMeta> homo_meta_;
  std::atomic<bool> clear_window_{false};
  std::string seibunka_warning_;
  std::deque<std::string> terms_; /* most recent last; guarded by mu_ */
  TermGraph graph_;               /* light: session keywords; guarded by mu_ */
  /* the scorer of detection / choice / comma filter: LFM or the n-gram */
  double LmLogLik(const std::string& text);
  std::vector<double> LmSurprisal(const std::string& text);
  bool LmLoaded() const { return p_.light ? ngram_.Loaded() : scorer_.Loaded(); }
  /** Kana readings a session term may stand for in a final; false without the
   *  kana-kanji table (正文化 off), when it cannot tell. */
  bool TermReadings(const std::u32string& term, std::vector<std::u32string>* out) const;
  std::thread thread_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CORRECTION_HPP_ */
