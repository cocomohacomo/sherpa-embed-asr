/**
 * @file lfm_scorer.cpp
 * @brief LfmScorer: llama.cpp C API, prefill-only scoring.
 */
#include "sherpa_embed_asr/lfm_scorer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>

#include "sherpa_embed_asr/textpost.hpp"

#if SHERPA_EMBED_ASR_HAS_LLAMA
#include "llama.h"
#endif

namespace sherpa_embed_asr {

namespace {
bool IsJapanese(const std::u32string& s) {
  if (s.empty()) return false;
  for (char32_t c : s) {
    const bool kana = c >= 0x3040 && c <= 0x30ff;
    const bool kanji = (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf);
    if (!kana && !kanji && c != U'ー') return false;
  }
  return true;
}

bool ValidUtf8(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (n == 0 || i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k)
      if ((static_cast<unsigned char>(s[i + k]) >> 6) != 2) return false;
    i += n;
  }
  return true;
}
}  // namespace

#if SHERPA_EMBED_ASR_HAS_LLAMA

namespace {
void QuietLog(enum ggml_log_level, const char*, void*) {}
}  // namespace

LfmScorer::~LfmScorer() {
  if (ctx_) llama_free(static_cast<llama_context*>(ctx_));
  if (model_) llama_model_free(static_cast<llama_model*>(model_));
}

bool LfmScorer::Load(const std::string& gguf, int32_t threads, bool repack, std::string* err) {
  static std::once_flag once;
  std::call_once(once, [] {
    llama_log_set(QuietLog, nullptr);
    llama_backend_init();
  });
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  /* SHERPA_EMBED_ASR_LLAMA_NO_REPACK=1 also turns it off (sanitizer runs:
   * TSan cannot run ggml's AMX path) */
  const char* no_repack = std::getenv("SHERPA_EMBED_ASR_LLAMA_NO_REPACK");
  if (!repack || (no_repack && *no_repack == '1')) mp.use_extra_bufts = false;
  llama_model* model = llama_model_load_from_file(gguf.c_str(), mp);
  if (!model) {
    if (err) *err = "cannot load " + gguf;
    return false;
  }
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 512;
  cp.n_batch = 512;
  cp.n_ubatch = 64; /* small compute buffers: finals are short */
  cp.n_seq_max = 1;
  cp.n_threads = std::max(1, threads);
  cp.n_threads_batch = std::max(1, threads);
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) {
    llama_model_free(model);
    if (err) *err = "cannot create a llama context";
    return false;
  }
  model_ = model;
  ctx_ = ctx;
  const llama_vocab* vocab = llama_model_get_vocab(model);
  vocab_ = vocab;
  n_vocab_ = llama_vocab_n_tokens(vocab);
  n_ctx_ = static_cast<int32_t>(llama_n_ctx(ctx));
  bos_ = llama_vocab_bos(vocab);
  return true;
}

std::vector<int32_t> LfmScorer::Tokenize(const std::string& text) const {
  const auto* vocab = static_cast<const llama_vocab*>(vocab_);
  std::vector<llama_token> out(text.size() + 4);
  int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(),
                             static_cast<int32_t>(out.size()), false, false);
  if (n < 0) {
    out.resize(static_cast<size_t>(-n));
    n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(),
                       static_cast<int32_t>(out.size()), false, false);
  }
  out.resize(static_cast<size_t>(std::max(0, n)));
  return std::vector<int32_t>(out.begin(), out.end());
}

std::string LfmScorer::Piece(int32_t token) const {
  char buf[64];
  const int32_t n = llama_token_to_piece(static_cast<const llama_vocab*>(vocab_), token, buf, sizeof(buf), 0, false);
  return n > 0 ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

bool LfmScorer::Eval(const std::vector<int32_t>& toks, std::vector<double>* next_lp, std::vector<float>* last,
                     bool rows) {
  /* rows = false (Prime): only the last position's distribution is needed;
   * the others get NaN log-probs, which LogLik skips (identical for every
   * variant scored after the same prefix) */
  if (!ctx_) return false;
  auto* ctx = static_cast<llama_context*>(ctx_);
  std::vector<int32_t> full;
  full.reserve(toks.size() + 1);
  full.push_back(bos_);
  full.insert(full.end(), toks.begin(), toks.end());
  if (static_cast<int32_t>(full.size()) > n_ctx_) return false;
  auto extends = [&full](const std::vector<int32_t>& p) {
    return !p.empty() && p.size() <= full.size() && std::equal(p.begin(), p.end(), full.begin());
  };
  /* LFM2's conv state cannot be cut back, so the cache only grows: append to
   * what is cached, or restore the checkpoint and append, or start over */
  llama_memory_t mem = llama_get_memory(ctx);
  if (!extends(cached_)) {
    bool restored = false;
    if (extends(ckpt_tokens_) && !ckpt_state_.empty()) {
      llama_memory_seq_rm(mem, 0, -1, -1);
      restored = llama_state_seq_set_data(ctx, ckpt_state_.data(), ckpt_state_.size(), 0) > 0;
      if (restored) {
        cached_ = ckpt_tokens_;
        cached_lp_ = ckpt_lp_;
        last_ = ckpt_last_;
      }
    }
    if (!restored) {
      llama_memory_clear(mem, true);
      cached_.clear();
      cached_lp_.clear();
      last_.clear();
    }
  }
  const size_t start = cached_.size();
  if (start > 0) ++reused_;
  if (start > 0 && start < full.size()) /* first new token: from the stored distribution */
    cached_lp_.push_back(static_cast<double>(last_[static_cast<size_t>(full[start])]));
  const int32_t n = static_cast<int32_t>(full.size() - start);
  decoded_tokens_ += n;
  if (n > 0) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; ++i) {
      batch.token[i] = full[start + static_cast<size_t>(i)];
      batch.pos[i] = static_cast<llama_pos>(start + static_cast<size_t>(i));
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (rows || i == n - 1) ? 1 : 0;
    }
    batch.n_tokens = n;
    const int32_t rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
      llama_memory_clear(mem, true);
      cached_.clear();
      cached_lp_.clear();
      last_.clear();
      return false;
    }
    for (int32_t i = 0; i < n; ++i) {
      const size_t pos = start + static_cast<size_t>(i);
      if (!rows && i != n - 1) {
        cached_lp_.push_back(std::numeric_limits<double>::quiet_NaN());
        continue;
      }
      const float* row = llama_get_logits_ith(ctx, i);
      float mx = -std::numeric_limits<float>::infinity();
      for (int32_t v = 0; v < n_vocab_; ++v) mx = std::max(mx, row[v]);
      /* terms more than 30 nats below the maximum add < 1e-13 each: skip
       * their exp (most of the vocabulary) */
      double sum = 0.0;
      const float floor_ = mx - 30.f;
      for (int32_t v = 0; v < n_vocab_; ++v)
        if (row[v] > floor_) sum += std::exp(static_cast<double>(row[v] - mx));
      const float lse = static_cast<float>(static_cast<double>(mx) + std::log(sum));
      if (pos + 1 < full.size()) {
        cached_lp_.push_back(static_cast<double>(row[full[pos + 1]] - lse));
      } else {
        last_.resize(static_cast<size_t>(n_vocab_));
        for (int32_t v = 0; v < n_vocab_; ++v) last_[static_cast<size_t>(v)] = row[v] - lse;
      }
    }
    cached_ = full;
  }
  if (next_lp) *next_lp = cached_lp_;
  if (last) *last = last_;
  return true;
}

void LfmScorer::Checkpoint() {
  auto* ctx = static_cast<llama_context*>(ctx_);
  if (!ctx || cached_.empty()) return;
  ckpt_state_.resize(llama_state_seq_get_size(ctx, 0));
  const size_t got = llama_state_seq_get_data(ctx, ckpt_state_.data(), ckpt_state_.size(), 0);
  if (got == 0) {
    ckpt_state_.clear();
    ckpt_tokens_.clear();
    return;
  }
  ckpt_state_.resize(got);
  ckpt_tokens_ = cached_;
  ckpt_lp_ = cached_lp_;
  ckpt_last_ = last_;
}

void LfmScorer::Prime(const std::string& prefix) {
  const std::vector<int32_t> t = Tokenize(prefix);
  if (Eval(t, nullptr, nullptr, false)) {
    Checkpoint();
    primed_ = prefix;
    primed_tokens_ = t.size() + 1;
  }
}

double LfmScorer::LogLikAfter(const std::string& prefix, const std::string& text) {
  if (prefix.empty()) return LogLik(text);
  if (prefix != primed_) Prime(prefix);
  std::vector<double> lp;
  if (!Eval(Tokenize(prefix + text), &lp, nullptr)) return std::numeric_limits<double>::quiet_NaN();
  /* lp[k] = log P(token k + 1): count the tokens after the prefix's */
  double s = 0.0;
  for (size_t k = primed_tokens_ > 1 ? primed_tokens_ - 1 : 0; k < lp.size(); ++k)
    if (!std::isnan(lp[k])) s += lp[k];
  return s;
}

double LfmScorer::LogLik(const std::string& text) {
  std::vector<double> lp;
  if (!Eval(Tokenize(text), &lp, nullptr)) return std::numeric_limits<double>::quiet_NaN();
  double s = 0.0;
  for (double x : lp) {
    if (std::isnan(x)) { /* rows of a primed prefix: score this text from scratch */
      cached_.clear();
      cached_lp_.clear();
      ckpt_tokens_.clear();
      ckpt_state_.clear();
      primed_.clear();
      if (!Eval(Tokenize(text), &lp, nullptr)) return std::numeric_limits<double>::quiet_NaN();
      s = 0.0;
      for (double y : lp) s += y;
      return s;
    }
    s += x;
  }
  return s;
}

std::vector<double> LfmScorer::Surprisal(const std::string& text) {
  const std::vector<int32_t> toks = Tokenize(text);
  std::vector<double> lp;
  const size_t n_chars = Utf8ToU32(text).size();
  std::vector<double> out;
  if (!Eval(toks, &lp, nullptr)) return std::vector<double>(n_chars, 0.0);
  std::string pending;
  for (size_t k = 0; k < toks.size() && k < lp.size(); ++k) {
    pending += Piece(toks[k]);
    if (!ValidUtf8(pending)) continue; /* a character split across tokens */
    const size_t chars = Utf8ToU32(pending).size();
    pending.clear();
    out.insert(out.end(), chars, -lp[k]);
  }
  out.resize(n_chars, 0.0);
  return out;
}

std::vector<std::string> LfmScorer::Propose(const std::string& left, const std::string& span, int32_t k) {
  std::vector<std::string> out;
  const std::u32string span32 = Utf8ToU32(span);
  const std::vector<int32_t> base = Tokenize(left);
  std::vector<float> dist;
  if (!Eval(base, nullptr, &dist)) return out;
  Checkpoint(); /* every candidate continues from here */
  std::vector<int32_t> order(dist.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int32_t>(i);
  const size_t top = std::min<size_t>(order.size(), static_cast<size_t>(4 * k));
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                    [&](int32_t a, int32_t b) { return dist[static_cast<size_t>(a)] > dist[static_cast<size_t>(b)]; });
  for (size_t r = 0; r < top && static_cast<int32_t>(out.size()) < k; ++r) {
    const std::string piece = Piece(order[r]);
    if (!ValidUtf8(piece)) continue;
    const std::u32string p32 = Utf8ToU32(piece);
    if (!IsJapanese(p32)) continue;
    if (span32.compare(0, std::min(span32.size(), p32.size()), p32, 0, std::min(span32.size(), p32.size())) == 0)
      continue; /* the recognized word itself */
    std::u32string cand = p32;
    std::vector<int32_t> ext = base;
    ext.push_back(order[r]);
    for (int step = 0; step < 3 && cand.size() < span32.size(); ++step) {
      std::vector<float> d;
      if (!Eval(ext, nullptr, &d)) break;
      const int32_t nxt = static_cast<int32_t>(std::max_element(d.begin(), d.end()) - d.begin());
      const std::string p = Piece(nxt);
      if (!ValidUtf8(p) || !IsJapanese(Utf8ToU32(p))) break;
      cand += Utf8ToU32(p);
      ext.push_back(nxt);
    }
    if (cand.size() > span32.size() + 1) cand.resize(span32.size() + 1);
    const std::string c8 = U32ToUtf8(cand);
    if (cand != span32 && std::find(out.begin(), out.end(), c8) == out.end()) out.push_back(c8);
  }
  return out;
}

#else  /* !SHERPA_EMBED_ASR_HAS_LLAMA */

LfmScorer::~LfmScorer() = default;
bool LfmScorer::Load(const std::string&, int32_t, bool, std::string* err) {
  if (err) *err = "built without llama.cpp (configure with LLAMA_CPP_ROOT)";
  return false;
}
double LfmScorer::LogLik(const std::string&) { return std::numeric_limits<double>::quiet_NaN(); }
std::vector<double> LfmScorer::Surprisal(const std::string& text) {
  return std::vector<double>(Utf8ToU32(text).size(), 0.0);
}
std::vector<std::string> LfmScorer::Propose(const std::string&, const std::string&, int32_t) { return {}; }
std::vector<int32_t> LfmScorer::Tokenize(const std::string&) const { return {}; }
std::string LfmScorer::Piece(int32_t) const { return {}; }
bool LfmScorer::Eval(const std::vector<int32_t>&, std::vector<double>*, std::vector<float>*, bool) { return false; }
void LfmScorer::Checkpoint() {}
void LfmScorer::Prime(const std::string&) {}
double LfmScorer::LogLikAfter(const std::string&, const std::string&) { return std::numeric_limits<double>::quiet_NaN(); }

#endif

}  // namespace sherpa_embed_asr
