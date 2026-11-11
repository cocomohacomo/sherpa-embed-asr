/**
 * @file lfm_scorer.hpp
 * @brief In-process LFM2.5 scoring through llama.cpp's C API
 *        (docs/LFM_CORRECTION.md). Prefill only — no text generation:
 *        sentence log-likelihoods, per-character surprisal and the next-token
 *        candidates after a prefix. The KV cache keeps the longest common
 *        token prefix of consecutive calls, so scoring variants of one
 *        sentence decodes only their tails.
 *
 * Not thread-safe: one scorer per worker thread. Built only when CMake found
 * llama.cpp (SHERPA_EMBED_ASR_HAS_LLAMA); otherwise Load() fails.
 */
#ifndef SHERPA_EMBED_ASR_LFM_SCORER_HPP_
#define SHERPA_EMBED_ASR_LFM_SCORER_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa_embed_asr/text_scorer.hpp"

namespace sherpa_embed_asr {

class LfmScorer : public TextScorer {
 public:
  LfmScorer() = default;
  ~LfmScorer() override;
  LfmScorer(const LfmScorer&) = delete;
  LfmScorer& operator=(const LfmScorer&) = delete;

  /** Load a GGUF; false with *err on failure (or when built without llama.cpp).
   *  repack = llama.cpp's repacked weight buffers (faster kernels, a second
   *  copy of the weights in memory). */
  bool Load(const std::string& gguf, int32_t threads, bool repack, std::string* err);
  bool Loaded() const override { return ctx_ != nullptr; }

  /** log P(text) (natural log, BOS-conditioned); NaN when it cannot score. */
  double LogLik(const std::string& text);
  /** -log P of the token covering each code point of @p text (BOS-conditioned). */
  std::vector<double> Surprisal(const std::string& text);
  /** Up to @p k Japanese continuations of @p left that differ from @p span
   *  (top next tokens, each completed greedily to about the span's length,
   *  at most 3 more tokens) — the "mask" candidates of a choice question. */
  std::vector<std::string> Propose(const std::string& left, const std::string& span, int32_t k);
  /** Decode @p prefix once and keep its state: later calls on prefix + X
   *  decode only X (the 正文化 window). */
  void Prime(const std::string& prefix);
  /** log P(text | prefix): the rows after the prefix's tokens only, the same
   *  cut whether the primed state was reused or the whole string decoded
   *  again (a tokenization change at the seam). NaN on failure. */
  double LogLikAfter(const std::string& prefix, const std::string& text) override;
  /** Tokens decoded so far / decodes that reused the cache or the checkpoint (profiling). */
  int64_t DecodedTokens() const { return decoded_tokens_; }
  int64_t Reused() const { return reused_; }

 private:
  std::vector<int32_t> Tokenize(const std::string& text) const;
  std::string Piece(int32_t token) const;
  /** Decode BOS + toks; *next_lp[i] = log P(toks[i] | before); *last = log-softmax of the
   *  distribution after the last token (may be null). false on failure. */
  bool Eval(const std::vector<int32_t>& toks, std::vector<double>* next_lp, std::vector<float>* last,
            bool rows = true);
  /** Save the current state; a later Eval that extends its tokens restores it. */
  void Checkpoint();

  void* model_ = nullptr; /* llama_model* */
  void* ctx_ = nullptr;   /* llama_context* */
  const void* vocab_ = nullptr;
  int32_t n_vocab_ = 0;
  int32_t n_ctx_ = 0;
  int32_t bos_ = 1;
  std::vector<int32_t> cached_;    /* tokens in the KV cache (with BOS) */
  std::vector<double> cached_lp_;  /* cached_lp_[i] = log P(cached_[i + 1] | ...) */
  std::vector<float> last_;        /* log-softmax after the last cached token */
  std::vector<uint8_t> ckpt_state_;
  std::vector<int32_t> ckpt_tokens_;
  std::vector<double> ckpt_lp_;
  std::vector<float> ckpt_last_;
  int64_t decoded_tokens_ = 0, reused_ = 0;
  std::string primed_;          /* prefix of the checkpoint (LogLikAfter) */
  size_t primed_tokens_ = 0;    /* its token count with BOS */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_LFM_SCORER_HPP_ */
