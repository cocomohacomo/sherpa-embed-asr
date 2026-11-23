/**
 * @file correction.cpp
 * @brief CorrectionRuntime: choice-based context correction on a background
 *        thread (docs/LFM_CORRECTION.md).
 */
#include "sherpa_embed_asr/correction.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "sherpa_embed_asr/textpost.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <time.h>
#endif

namespace sherpa_embed_asr {

namespace {
/* CPU time of the calling thread (the worker runs at idle priority, so its
 * wall time includes waiting for the ASR) */
double ThreadCpuSec() {
#if defined(_WIN32)
  FILETIME c, e, k, u;
  if (!GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) return 0.0;
  const auto t = [](const FILETIME& f) {
    return static_cast<double>((static_cast<uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7;
  };
  return t(k) + t(u);
#else
  timespec ts{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
#endif
}
bool IsMark(char32_t c) { return c == U'、' || c == U'。' || c == U'？' || c == U'！'; }
}  // namespace

std::string CorrectionModelPath(const std::string& option_path) {
  const char* env = std::getenv("ASR_CORRECTION_GGUF");
  return env && *env ? std::string(env) : option_path;
}

bool CorrectionRuntime::Init(const std::string& model, CorrectionParams params, CorrectionHooks hooks,
                             std::string* err) {
  p_ = params;
  hooks_ = std::move(hooks);
  /* 正文化 scorer: the character n-gram when it loads (no llama.cpp, a few
   * MB), else LFM2.5 */
  bool ngram = false;
  if (p_.seibunka) {
    if (dict_.Load(p_.seibunka_dict)) {
      std::string nerr;
      ngram = !p_.seibunka_lm.empty() && ngram_.Load(p_.seibunka_lm, &nerr);
      if (ngram) {
        /* the n-gram sees two characters of context: kana kept by convention,
         * word boundaries and a larger margin for one-kanji spellings make up
         * for it (docs/SEIBUNKA_TINY.md); LFM2.5 keeps its own behaviour */
        if (!p_.seibunka_keep.empty()) dict_.LoadKeep(p_.seibunka_keep);
        p_.sb.word_bounds = true;
        p_.sb.single_margin = p_.seibunka_single_margin;
      }
      seibunka_.Init(p_.sb, &dict_);
      std::string rerr;
      if (ngram && !p_.seibunka_ranker.empty() && ranker_.Load(p_.seibunka_ranker, &rerr))
        seibunka_.SetRanker(&ranker_, p_.seibunka_ranker_weight);
    } else {
      seibunka_warning_ = "kana-kanji table not found: " + p_.seibunka_dict;
      p_.seibunka = false;
    }
  }
  /* In-process LLM scoring is retired. Always the character n-gram. */
  p_.light = true;
  /* light correction without 正文化: the table still gives the session terms'
   * readings. Without it the term filter below cannot tell and every final
   * with a session term is heard again (~4x the correction's CPU, e2e RTF
   * 0.034 -> 0.062 on the JVNV meetings; docs/LIGHT_CORRECTION.md §3) */
  if (p_.correction && !p_.seibunka && !dict_.Loaded() && !p_.seibunka_dict.empty() &&
      dict_.Load(p_.seibunka_dict) && !p_.seibunka_keep.empty())
    dict_.LoadKeep(p_.seibunka_keep); /* the same table as with 正文化 (n-gram) on */
  if (p_.correction && !ngram_.Loaded()) {
    std::string nerr;
    if (p_.light_lm.empty() || !ngram_.Load(p_.light_lm, &nerr)) {
      correction_warning_ = "correction n-gram not found: " + p_.light_lm;
      p_.correction = false;
    }
  }
  /* 正文化 without a loaded n-gram: stay off (no LFM fallback). */
  if (p_.seibunka && !ngram) {
    if (seibunka_warning_.empty()) {
      seibunka_warning_ = p_.seibunka_lm.empty() ? "seibunka n-gram path empty"
                                                 : ("seibunka n-gram not found: " + p_.seibunka_lm);
    }
    p_.seibunka = false;
  }
  (void)model; /* GGUF path ignored; LfmScorer is unused */
  sb_scorer_ = &ngram_;
  /* homophone choices need the n-gram's masked estimate */
  homo_on_ = p_.homophone && p_.seibunka && ngram;
  if (homo_on_) homo_.Init(&ngram_, p_.homophone_params);
  if (!p_.correction && !p_.seibunka) {
    if (err) *err = !correction_warning_.empty() ? correction_warning_ : seibunka_warning_;
    return false;
  }
  stop_ = false;
  thread_ = std::thread([this] { Main(); });
  return true;
}

void CorrectionRuntime::Shutdown() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    queue_.clear();
    corr_queue_.clear();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

bool CorrectionRuntime::Enqueue(CorrectionJob job) {
  if (!thread_.joinable()) return false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    job.queued = std::chrono::steady_clock::now();
    queue_.push_back(std::move(job));
  }
  cv_.notify_all();
  return true;
}

int64_t CorrectionRuntime::Pending() {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<int64_t>(queue_.size() + corr_queue_.size()) + (busy_ ? 1 : 0);
}

void CorrectionRuntime::ClearSession() {
  std::lock_guard<std::mutex> lock(mu_);
  terms_.clear();
  graph_.Clear();
  clear_window_ = true; /* the worker drops the 正文化 window before its next final */
  std::lock_guard<std::mutex> hl(homo_mu_);
  if (p_.homophone_keep_evidence) homo_.ClearKeepEvidence();
  else homo_.Clear();
  homo_meta_.clear();
}

std::string CorrectionRuntime::HomophoneEvidence() {
  std::lock_guard<std::mutex> lock(homo_mu_);
  return homo_.Evidence();
}

int32_t CorrectionRuntime::AddHomophoneEvidence(const std::string& lines) {
  std::lock_guard<std::mutex> lock(homo_mu_);
  return homo_.AddEvidence(lines);
}

int32_t CorrectionRuntime::ReplaceHomophoneEvidence(const std::string& lines) {
  std::lock_guard<std::mutex> lock(homo_mu_);
  homo_.ClearEvidence();
  return homo_.AddEvidence(lines);
}

void CorrectionRuntime::SetDictionaryHotwords(std::string lines) {
  std::lock_guard<std::mutex> lock(mu_);
  hooks_.dictionary_hotwords = std::move(lines);
}

std::string CorrectionRuntime::HomophonesJson() {
  std::lock_guard<std::mutex> lock(homo_mu_);
  return HomophoneSession::Json(homo_.Pending());
}

std::vector<CorrectionResult> CorrectionRuntime::ChooseHomophone(int64_t choice_id, const std::string& text,
                                                                 std::string* err) {
  std::vector<CorrectionResult> out;
  std::lock_guard<std::mutex> lock(homo_mu_);
  if (!homo_on_) {
    if (err) *err = "homophone choices are off (seibunka with the n-gram scorer required)";
    return out;
  }
  for (const HomophoneUpdate& u : homo_.Choose(choice_id, text, err)) {
    if (u.text == u.before) continue; /* the pick was the current text */
    const auto m = homo_meta_.find(u.final_id);
    if (m == homo_meta_.end()) continue;
    CorrectionResult r;
    r.normalized = true;
    r.id = u.final_id;
    r.original = u.before;
    r.text = u.text;
    r.t0_unix = m->second.t0_unix;
    r.t1_unix = m->second.t1_unix;
    r.session_t0 = m->second.session_t0;
    r.session_t1 = m->second.session_t1;
    r.options_json = std::string("{\"applied\":[],\"suggestions\":[],\"by\":\"") + (u.by_user ? "user" : "auto") +
                     "\",\"choices\":" + HomophoneSession::Json(homo_.PendingOf(u.final_id)) + "}";
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<std::string> CorrectionRuntime::SessionTerms() {
  std::lock_guard<std::mutex> lock(mu_);
  if (p_.light) return graph_.Top(static_cast<size_t>(std::max<int32_t>(0, p_.session_terms)), p_.term_min_count);
  return std::vector<std::string>(terms_.begin(), terms_.end());
}

bool CorrectionRuntime::TermReadings(const std::u32string& term, std::vector<std::u32string>* out) const {
  out->clear();
  /* katakana: its hiragana; else the table's reading (+ the colloquial form
   * without a final う: ほんとう → ほんと) */
  bool kata = !term.empty();
  for (char32_t c : term) kata = kata && ((c >= 0x30a1 && c <= 0x30f6) || c == U'ー');
  if (kata) {
    std::u32string h;
    for (char32_t c : term) h.push_back(c == U'ー' ? c : c - 0x60);
    out->push_back(h);
    return true;
  }
  if (!dict_.Loaded()) return false;
  std::u32string r;
  if (dict_.ReadingOf(term, &r)) {
    out->push_back(r);
    if (r.size() >= 3 && r.back() == U'う') out->push_back(r.substr(0, r.size() - 1));
  }
  return true;
}

double CorrectionRuntime::LmLogLik(const std::string& text) {
  return p_.light ? ngram_.LogLik(text) : scorer_.LogLik(text);
}

std::vector<double> CorrectionRuntime::LmSurprisal(const std::string& text) {
  return p_.light ? ngram_.Surprisal(text) : scorer_.Surprisal(text);
}

void CorrectionRuntime::Wait() {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [this] { return stop_ || (queue_.empty() && corr_queue_.empty() && !busy_); });
}

bool CorrectionRuntime::WaitFor(double seconds) {
  std::unique_lock<std::mutex> lock(mu_);
  return cv_.wait_for(lock, std::chrono::duration<double>(std::max(0.0, seconds)),
                      [this] { return stop_ || (queue_.empty() && corr_queue_.empty() && !busy_); });
}

void CorrectionRuntime::Main() {
  /* below the ASR: the text worker catches up in the gaps, the finals never
   * wait for it (measured: a normal-priority worker slowed the ASR by ~50 %) */
#if defined(_WIN32)
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#elif defined(__linux__)
  sched_param sp{};
  pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
#endif
  for (;;) {
    CorrectionJob job;
    bool later = false;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return stop_ || !queue_.empty() || !corr_queue_.empty(); });
      if (stop_) return;
      later = queue_.empty(); /* 正文 first: a correction waits while any final has none */
      std::deque<CorrectionJob>& q = later ? corr_queue_ : queue_;
      job = std::move(q.front());
      q.pop_front();
      busy_ = true;
    }
    std::vector<CorrectionResult> out;
    const auto w0 = std::chrono::steady_clock::now();
    const double c0 = ThreadCpuSec();
    try {
      out = later ? ProcessLater(job) : Process(job);
    } catch (...) {
      out.clear(); /* a failed correction must never take the engine down */
    }
    if (!later && p_.correction && !job.degraded && !stop_) {
      /* its correction runs when the worker has no 正文 to do. Falling behind:
       * never drop a final — the oldest waiting corrections are given up
       * (their 正文 is out already; audio and tokens freed) */
      std::lock_guard<std::mutex> lock(mu_);
      corr_queue_.push_back(std::move(job));
      while (corr_queue_.size() > static_cast<size_t>(std::max<int32_t>(1, p_.queue_max))) {
        corr_queue_.pop_front();
        ++degraded_;
      }
    }
    wall_us_ += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - w0).count();
    cpu_us_ += static_cast<int64_t>((ThreadCpuSec() - c0) * 1e6);
    for (const CorrectionResult& r : out) {
      if (!r.update) ++(r.normalized ? normalized_ : r.applied ? applied_ : suggested_);
      if (hooks_.emit && !stop_) hooks_.emit(r);
    }
    if (!later) {
      const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - job.queued).count();
      int64_t m = lat_max_us_.load();
      while (us > m && !lat_max_us_.compare_exchange_weak(m, us)) {
      }
      lat_sum_us_ += us;
      ++lat_n_;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      busy_ = false;
    }
    cv_.notify_all();
  }
}

std::vector<AsrToken> CorrectionRuntime::RedecodeOffThread(const std::vector<float>& audio, const std::string& hot) {
  /* Not on this thread: onnxruntime's int8 kernels reload the AMX tile
   * configuration of the thread they run on, while ggml loads its own only
   * once per thread — LFM scores on this thread came out wrong after the
   * first re-decode (CPUs with AMX). A short-lived thread keeps them apart. */
  std::vector<AsrToken> out;
  std::thread t([&] {
    /* as low as the worker: Windows threads do not inherit the priority
     * (Linux threads inherit SCHED_IDLE) — the finals never wait for it */
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#elif defined(__linux__)
    sched_param sp{};
    pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
#endif
    const double c0 = ThreadCpuSec();
    try {
      out = hooks_.redecode(audio, hot);
    } catch (...) {
      out.clear();
    }
    cpu_us_ += static_cast<int64_t>((ThreadCpuSec() - c0) * 1e6); /* the re-decode is the correction's cost too */
  });
  t.join();
  return out;
}

std::vector<size_t> CorrectionRuntime::WordCuts(const std::u32string& plain) const {
  auto script = [](char32_t c) {
    if ((c >= 0x4E00 && c <= 0x9FFF) || c == 0x3005) return 1;
    if ((c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC) return 2;
    if (c >= 0x3041 && c <= 0x3096) return 3;
    return 4;
  };
  std::vector<size_t> cuts;
  const size_t n = plain.size();
  for (size_t i = 0; i < n;) {
    cuts.push_back(i);
    size_t len = 0;
    if (dict_.Loaded())
      for (size_t l = std::min<size_t>(6, n - i); l >= 2 && !len; --l) {
        const std::u32string w = plain.substr(i, l);
        if (dict_.ReadingOf(w, nullptr) || dict_.IsWord(w)) len = l;
      }
    if (!len) {
      /* one script run; kana runs at most 3 characters (particles, endings) */
      const int s = script(plain[i]);
      len = 1;
      while (i + len < n && script(plain[i + len]) == s && (s != 3 || len < 3)) ++len;
    }
    i += len;
  }
  cuts.push_back(n);
  return cuts;
}

std::u32string CorrectionRuntime::RedecodeWindows(const CorrectionJob& job, const std::u32string& plain,
                                                  const std::vector<double>& lps, const std::vector<CharSpan>& spans,
                                                  const std::vector<std::string>& pool, const std::string& hot,
                                                  std::vector<double>* heard_lp) {
  heard_lp->clear();
  const size_t n = plain.size();
  /* char start times (s from the final's audio start), as TokenChars counts chars */
  std::vector<double> ct;
  for (const AsrToken& t : job.tokens)
    for (char32_t c : Utf8ToU32(t.text))
      if (!(c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == 0x3000)) ct.push_back(t.t);
  if (ct.size() != n || n == 0) return TokenChars(RedecodeOffThread(job.audio, hot), heard_lp);
  /* what to hear: the spans and the places the session terms' readings occur */
  std::vector<CharSpan> want = spans;
  for (const std::string& t : pool) {
    std::vector<std::u32string> readings;
    TermReadings(Utf8ToU32(t), &readings);
    for (const std::u32string& r : readings)
      for (size_t p = r.size() >= 2 ? plain.find(r) : std::u32string::npos; p != std::u32string::npos;
           p = plain.find(r, p + 1))
        want.emplace_back(p, p + r.size());
  }
  if (want.empty()) return TokenChars(RedecodeOffThread(job.audio, hot), heard_lp);
  const std::vector<size_t> cuts = WordCuts(plain);
  const int ctx = std::max<int32_t>(0, p_.span_context);
  /* a window: [ctx_a, core_a) context, [core_a, core_b) the words to hear, [core_b, ctx_b) context */
  struct Win { size_t ctx_a, core_a, core_b, ctx_b; };
  std::vector<Win> win;
  for (const CharSpan& s : want) {
    size_t a = 0;
    while (a + 1 < cuts.size() && cuts[a + 1] <= s.first) ++a;
    size_t b = a;
    while (b + 1 < cuts.size() && cuts[b] < s.second) ++b;
    const size_t ca = a >= static_cast<size_t>(ctx) ? a - ctx : 0, cb = std::min(cuts.size() - 1, b + ctx);
    win.push_back({cuts[ca], cuts[a], cuts[b], cuts[cb]});
  }
  std::sort(win.begin(), win.end(), [](const Win& x, const Win& y) { return x.core_a < y.core_a; });
  std::vector<Win> merged;
  for (const Win& w : win) {
    if (!merged.empty() && w.ctx_a < merged.back().ctx_b) {
      Win& m = merged.back();
      m.core_b = std::max(m.core_b, w.core_b);
      m.ctx_b = std::max(m.ctx_b, w.ctx_b);
    } else {
      merged.push_back(w);
    }
  }
  const double sr = 16000.0, dur = static_cast<double>(job.audio.size()) / sr;
  const double pad = 0.3;
  std::u32string out;
  size_t at = 0;
  auto keep = [&](size_t a, size_t b) {
    out += plain.substr(a, b - a);
    heard_lp->insert(heard_lp->end(), lps.begin() + static_cast<std::ptrdiff_t>(a), lps.begin() + static_cast<std::ptrdiff_t>(b));
  };
  for (const Win& w : merged) {
    keep(at, w.core_a);
    at = w.core_a;
    const double t0 = w.ctx_a == 0 ? 0.0 : std::max(0.0, ct[w.ctx_a] - pad);
    const double t1 = w.ctx_b >= n ? dur : std::min(dur, ct[w.ctx_b] + pad);
    const size_t i0 = static_cast<size_t>(t0 * sr), i1 = std::min(job.audio.size(), static_cast<size_t>(t1 * sr));
    if (i1 <= i0) continue;
    const std::vector<float> clip(job.audio.begin() + static_cast<std::ptrdiff_t>(i0),
                                  job.audio.begin() + static_cast<std::ptrdiff_t>(i1));
    std::vector<double> lp;
    const std::u32string h = TokenChars(RedecodeOffThread(clip, hot), &lp);
    /* the clip's edges are cut mid-sound: take only what lies between the
     * context words as heard again (each found within 2 chars of its end),
     * else keep the window as it was */
    const std::u32string lc = plain.substr(w.ctx_a, w.core_a - w.ctx_a);
    const std::u32string rc = plain.substr(w.core_b, w.ctx_b - w.core_b);
    size_t h0 = 0, h1 = h.size();
    if (!lc.empty()) {
      const size_t p = h.find(lc);
      if (p == std::u32string::npos || p > 2) continue;
      h0 = p + lc.size();
    } else if (w.ctx_a > 0) {
      continue;
    }
    if (!rc.empty()) {
      const size_t p = h.rfind(rc);
      if (p == std::u32string::npos || p < h0 || p + rc.size() + 2 < h.size()) continue;
      h1 = p;
    } else if (w.ctx_b < n) {
      continue;
    }
    out += h.substr(h0, h1 - h0);
    heard_lp->insert(heard_lp->end(), lp.begin() + static_cast<std::ptrdiff_t>(h0), lp.begin() + static_cast<std::ptrdiff_t>(h1));
    at = w.core_b;
  }
  out += plain.substr(at);
  heard_lp->insert(heard_lp->end(), lps.begin() + static_cast<std::ptrdiff_t>(at), lps.end());
  return out;
}

std::string CorrectionRuntime::DropCommas(const std::string& text) {
  /* LFM only: the n-gram's choice did not help the comma F1 or the CER
   * (docs/LIGHT_CORRECTION.md §3) */
  if (p_.comma_delta >= 0.0 || p_.light) return text;
  const std::u32string t = Utf8ToU32(text);
  /* plain text and the plain index each comma follows (eval_lfm_punct.py) */
  std::u32string plain;
  std::vector<std::pair<size_t, size_t>> commas; /* (index in t, chars before it in plain) */
  for (size_t i = 0; i < t.size(); ++i) {
    if (IsMark(t[i])) {
      if (t[i] == U'、' && !plain.empty()) commas.emplace_back(i, plain.size());
      continue;
    }
    plain += t[i];
  }
  if (commas.empty()) return text;
  const double ll0 = LmLogLik(U32ToUtf8(plain));
  if (std::isnan(ll0)) return text;
  std::vector<bool> drop(t.size(), false);
  bool any = false;
  for (const auto& c : commas) {
    std::u32string with = plain;
    with.insert(c.second, 1, U'、');
    const double ll1 = LmLogLik(U32ToUtf8(with));
    if (!std::isnan(ll1) && ll1 - ll0 <= p_.comma_delta) {
      drop[c.first] = true;
      any = true;
    }
  }
  if (!any) return text;
  std::u32string out;
  for (size_t i = 0; i < t.size(); ++i)
    if (!drop[i]) out += t[i];
  return U32ToUtf8(out);
}

CorrectionResult CorrectionRuntime::Normalize(const CorrectionJob& job, const std::string& text, bool update) {
  if (clear_window_.exchange(false)) seibunka_.ClearSession();
  const SeibunkaOutput s = seibunka_.Normalize(text, sb_scorer_, !update);
  CorrectionResult r;
  r.normalized = true;
  r.update = update;
  r.id = job.id;
  r.original = job.postprocess ? job.asr_text : text; /* the change against what the host was shown */
  r.text = s.text;
  r.t0_unix = job.t0_unix;
  r.t1_unix = job.t1_unix;
  r.session_t0 = job.session_t0;
  r.session_t1 = job.session_t1;
  r.options_json = SeibunkaEditsJson(s);
  if (homo_on_) {
    /* the session's evidence decides what it can; the rest is pending
     * ("choices": [原価/喧嘩/other] for the host) */
    std::lock_guard<std::mutex> hl(homo_mu_);
    if (update) homo_.Forget(job.id);
    r.text = homo_.AddFinal(job.id, s);
    homo_meta_[job.id] = FinalMeta{job.t0_unix, job.t1_unix, job.session_t0, job.session_t1};
    if (homo_meta_.size() > 4096) homo_meta_.erase(homo_meta_.begin());
    r.options_json.pop_back();
    r.options_json += ",\"choices\":" + HomophoneSession::Json(homo_.PendingOf(job.id)) + "}";
  }
  return r;
}

std::vector<CorrectionResult> CorrectionRuntime::Process(CorrectionJob& job) {
  /* the 正文 pass (fast): post-processing (final_postprocess=false) and 正文化
   * of the final as decoded. Its correction comes later (ProcessLater): the
   * 正文 never waits for the LLM / the re-decode of this or earlier finals. */
  std::vector<CorrectionResult> out;
  job.asr_text = job.text;
  if (job.postprocess && hooks_.postprocess) job.text = hooks_.postprocess(job.text, job.times, job.cut_end);
  if (!job.postprocess) job.asr_text = job.text;
  if (p_.seibunka) {
    out.push_back(Normalize(job, job.text, false));
  } else if (job.postprocess) {
    /* no 正文化: the post-processed text itself is the update */
    CorrectionResult r;
    r.normalized = true;
    r.id = job.id;
    r.original = job.asr_text;
    r.text = job.text;
    r.t0_unix = job.t0_unix;
    r.t1_unix = job.t1_unix;
    r.session_t0 = job.session_t0;
    r.session_t1 = job.session_t1;
    r.options_json = "{}";
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<CorrectionResult> CorrectionRuntime::ProcessLater(CorrectionJob& job) {
  /* the correction of a final whose 正文 is out: an applied one sends the
   * CORRECTION, then the 正文 of the corrected text (a second NORMALIZED) */
  std::vector<CorrectionResult> out = ProcessCorrection(job);
  std::string text;
  for (const CorrectionResult& r : out)
    if (r.applied) text = r.text;
  if (!text.empty()) {
    if (p_.seibunka) {
      out.push_back(Normalize(job, text, true));
    } else if (job.postprocess) {
      CorrectionResult r;
      r.normalized = true;
      r.update = true;
      r.id = job.id;
      r.original = job.asr_text;
      r.text = text;
      r.t0_unix = job.t0_unix;
      r.t1_unix = job.t1_unix;
      r.session_t0 = job.session_t0;
      r.session_t1 = job.session_t1;
      r.options_json = "{}";
      out.push_back(std::move(r));
    }
  }
  return out;
}

std::vector<CorrectionResult> CorrectionRuntime::ProcessCorrection(const CorrectionJob& job) {
  std::vector<CorrectionResult> out;
  std::vector<double> lps;
  const std::u32string plain = TokenChars(job.tokens, &lps);
  if (plain.empty() || !LmLoaded()) return out;
  const std::string plain8 = U32ToUtf8(plain);

  /* 1. detect: the whole final through the LM once */
  const std::vector<double> sur = LmSurprisal(plain8);
  const std::vector<CharSpan> spans =
      FlagSpans(lps, sur, p_.low_logprob, p_.light ? p_.light_surprisal : p_.lm_surprisal, p_.lm_min_logprob);

  /* 2.-4. propose, hear, choose */
  std::u32string alt;
  double p_alt = 0.0;
  bool acoustic_ok = false;
  /* session terms recognized earlier (not this final's own) */
  const std::vector<std::string> pool = p_.session_terms > 0 ? SessionTerms() : std::vector<std::string>();
  if (p_.session_terms > 0 && p_.light) {
    /* light: this final's terms the ASR was sure of go into the session's
     * co-occurrence graph; only recurring, central ones come back (Top) */
    std::vector<std::string> mine;
    for (const CharSpan& t : TermSpans(plain)) {
      double a = 0.0;
      for (size_t i = t.first; i < t.second; ++i) a += lps[i];
      if (a / static_cast<double>(t.second - t.first) >= p_.term_asr_min)
        mine.push_back(U32ToUtf8(plain.substr(t.first, t.second - t.first)));
    }
    std::lock_guard<std::mutex> lock(mu_);
    graph_.AddFinal(mine);
  } else if (p_.session_terms > 0) {
    /* this final's terms join the pool when the ASR was sure of them and
     * LFM does not find them out of place: a wrong term would push the
     * same error into later finals */
    std::lock_guard<std::mutex> lock(mu_);
    for (const CharSpan& t : TermSpans(plain)) {
      double a = 0.0, l = 0.0;
      for (size_t i = t.first; i < t.second; ++i) {
        a += lps[i];
        l += i < sur.size() ? sur[i] : 0.0;
      }
      const double n = static_cast<double>(t.second - t.first);
      if (a / n < p_.term_asr_min || l / n > p_.term_lm_max) continue;
      const std::string term = U32ToUtf8(plain.substr(t.first, t.second - t.first));
      const auto it = std::find(terms_.begin(), terms_.end(), term);
      if (it != terms_.end()) terms_.erase(it);
      terms_.push_back(term);
      while (terms_.size() > static_cast<size_t>(p_.session_terms)) terms_.pop_front();
    }
  }
  bool term_swap = false;
  /* light: a session term matters to this final only when its reading is in
   * the final's kana (しごと → 仕事): otherwise the re-decode could only make
   * a change the gate rejects — hearing every final again cost ~4x the CPU */
  bool pool_hit = !p_.light;
  if (p_.light && !pool.empty()) {
    for (const std::string& t : pool) {
      std::vector<std::u32string> readings;
      if (!TermReadings(Utf8ToU32(t), &readings)) {
        pool_hit = true; /* no table: cannot tell */
        break;
      }
      for (const std::u32string& r : readings)
        if (r.size() >= 2 && plain.find(r) != std::u32string::npos) pool_hit = true;
      if (pool_hit) break;
    }
  }
  /* light: hear the final again only when the ASR doubted a character
   * enough (redecode_logprob): the flags at -0.5 mostly come to nothing and
   * the re-decode is the whole cost — CPU 0.037 -> 0.004 per audio second,
   * CER 12.90 -> 12.94 % on JVNV (docs/LIGHT_CORRECTION.md §3) */
  bool weak_enough = !spans.empty();
  if (p_.light && weak_enough) {
    double m = 0.0;
    for (const CharSpan& sp : spans)
      for (size_t i = sp.first; i < sp.second; ++i) m = std::min(m, lps[i]);
    weak_enough = m <= p_.redecode_logprob;
  }
  if ((weak_enough || (!pool.empty() && pool_hit)) && hooks_.redecode && !job.audio.empty()) {
    /* the weakest spans first (lowest ASR log-prob), at most max_spans:
     * bounds the work on a noisy final */
    std::vector<CharSpan> pick = spans;
    auto weakest = [&lps](const CharSpan& s) {
      double m = 0.0;
      for (size_t i = s.first; i < s.second; ++i) m = std::min(m, lps[i]);
      return m;
    };
    std::stable_sort(pick.begin(), pick.end(),
                     [&](const CharSpan& a, const CharSpan& b) { return weakest(a) < weakest(b); });
    if (pick.size() > static_cast<size_t>(p_.max_spans)) pick.resize(static_cast<size_t>(p_.max_spans));
    std::sort(pick.begin(), pick.end());
    std::vector<std::string> cands;
    for (const CharSpan& s : pick) {
      const std::string left = U32ToUtf8(plain.substr(0, s.first));
      const std::string span = U32ToUtf8(plain.substr(s.first, s.second - s.first));
      if (p_.light) continue; /* no proposer: the beam search hears the span again */
      for (std::string& c : scorer_.Propose(left, span, p_.candidates))
        if (std::find(cands.begin(), cands.end(), c) == cands.end()) cands.push_back(std::move(c));
    }
    if (!cands.empty() || !pool.empty() || p_.light) {
      std::string hot;
      char score[32], tscore[32];
      std::snprintf(score, sizeof(score), " :%.3g", static_cast<double>(p_.hotword_score));
      std::snprintf(tscore, sizeof(tscore), " :%.3g", static_cast<double>(p_.term_score));
      for (const std::string& c : cands) hot += (hot.empty() ? "" : "\n") + c + score;
      for (const std::string& t : pool)
        if (std::find(cands.begin(), cands.end(), t) == cands.end()) hot += (hot.empty() ? "" : "\n") + t + tscore;
      std::string dict_hw;
      {
        std::lock_guard<std::mutex> lock(mu_);
        dict_hw = hooks_.dictionary_hotwords;
      }
      if (!dict_hw.empty()) hot += (hot.empty() ? "" : "\n") + dict_hw;
      if (hooks_.live_hotwords) {
        const std::string live = hooks_.live_hotwords();
        if (!live.empty()) hot += (hot.empty() ? "" : "\n") + live;
      }
      std::vector<double> heard_lp;
      std::u32string heard;
      if (p_.light && p_.redecode_span) heard = RedecodeWindows(job, plain, lps, pick, pool, hot, &heard_lp);
      else heard = TokenChars(RedecodeOffThread(job.audio, hot), &heard_lp);
      std::vector<std::u32string> pool32;
      for (const std::string& t : pool) pool32.push_back(Utf8ToU32(t));
      if (!heard.empty() && heard != plain && ChangesAllowed(plain, heard, spans, pool32, 1, &term_swap)) {
        /* a pure term swap sounds the same: the session's spelling, decided
         * by LFM's choice alone; anything else needs the ASR's agreement */
        acoustic_ok = term_swap || AcousticallyBetter(plain, lps, heard, heard_lp, p_.low_logprob);
        const double ll0 = LmLogLik(plain8);
        const double ll1 = LmLogLik(U32ToUtf8(heard));
        if (!std::isnan(ll0) && !std::isnan(ll1)) {
          p_alt = 1.0 / (1.0 + std::exp(ll0 - ll1));
          alt = heard;
        }
      }
    }
  }

  auto base = [&job](CorrectionResult r) {
    r.id = job.id;
    r.original = job.text;
    r.t0_unix = job.t0_unix;
    r.t1_unix = job.t1_unix;
    r.session_t0 = job.session_t0;
    r.session_t1 = job.session_t1;
    return r;
  };
  auto text_of = [&](const std::u32string& raw) {
    const std::vector<float> no_times;
    const std::vector<float>& t = raw.size() == job.times.size() ? job.times : no_times;
    return hooks_.postprocess ? hooks_.postprocess(U32ToUtf8(raw), t, job.cut_end) : U32ToUtf8(raw);
  };

  /* decided: the heard variant when LFM's choice is clear and the ASR is
   * surer of it too (never under an overlapping voice), then the comma filter */
  const bool apply_alt = !alt.empty() && p_alt >= p_.auto_prob && acoustic_ok && !job.overlapped;
  const std::string decided = DropCommas(apply_alt ? text_of(alt) : job.text);
  if (decided != job.text) {
    CorrectionResult r;
    r.applied = true;
    r.text = decided;
    r.prob = apply_alt ? p_alt : 1.0;
    if (apply_alt) r.options_json = CorrectionOptionsJson({{job.text, 1.0 - p_alt}, {decided, p_alt}});
    out.push_back(base(std::move(r)));
  }
  /* undecided: offer it to the user */
  if (!alt.empty() && !apply_alt && p_alt >= p_.suggest_prob) {
    CorrectionResult r;
    r.text = text_of(alt);
    r.prob = p_alt;
    r.options_json = CorrectionOptionsJson({{job.text, 1.0 - p_alt}, {r.text, p_alt}});
    out.push_back(base(std::move(r)));
  } else if (alt.empty()) {
    /* nothing heard differently: mark what the ASR itself doubts */
    std::vector<CharSpan> low;
    for (const CharSpan& s : spans) {
      bool weak = false;
      for (size_t i = s.first; i < s.second; ++i) weak = weak || lps[i] <= p_.low_logprob;
      if (weak) low.push_back(s);
    }
    if (!low.empty()) {
      CorrectionResult r;
      r.text = MarkSpans(plain, low);
      /* no alternative: only where the ASR doubted itself. No options: a
       * host tells it from a suggestion (which always has them) */
      out.push_back(base(std::move(r)));
    }
  }
  return out;
}

}  // namespace sherpa_embed_asr
