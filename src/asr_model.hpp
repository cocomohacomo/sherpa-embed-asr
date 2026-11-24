/**
 * @file asr_model.hpp
 * @brief The ASR model behind the engine, in one place: which files make it,
 *        how its recognizers are made and how one piece of audio is decoded.
 *        Internal; not installed.
 *
 * Swapping the model: point model_dir (or asr_languages) at another
 * sherpa-onnx offline transducer folder (Zipformer: encoder / decoder / joiner
 * ONNX + tokens.txt). Named files are used when present; otherwise the folder's
 * own encoder* / decoder* / joiner* files are found (int8 first), so a model
 * with other file names needs no configuration. Another model family (CTC,
 * Paraformer, ...) is a new branch in CreateRecognizer only.
 */
#ifndef SHERPA_EMBED_ASR_ASR_MODEL_HPP_
#define SHERPA_EMBED_ASR_ASR_MODEL_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa_embed_asr/decoded.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif
#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {

constexpr int32_t kAsrSampleRate = 16000;
constexpr int32_t kAsrFeatureDim = 80; /* fbank bins of the sherpa-onnx Zipformers */

/* Files of a transducer model (UTF-8 paths). */
struct TransducerFiles {
  std::string dir, encoder, decoder, joiner, tokens;
  /* "" when all four exist, else the missing parts ("encoder decoder") */
  std::string Missing() const;
};

/* The model in `dir`. A wanted file (absolute, or a name in `dir`) is used
 * when it exists; a part that is missing or not given is the folder's
 * <part>*.onnx (int8 preferred), tokens.txt for the tokens. */
TransducerFiles FindTransducer(const std::string& dir, const TransducerFiles& wanted = {});

/* How a recognizer decodes. */
struct DecodeSpec {
  int32_t threads = 1;
  std::string provider = "cpu";
  bool beam = false; /* modified_beam_search (hotwords) instead of greedy_search */
  int32_t max_active_paths = 4;
  float hotwords_score = 0.f;
  float blank_penalty = 0.f; /* greedy only: the beam is not short of characters */
  bool debug = false;
};

/* One decode's raw result: text, tokens with start times (s, on the decoded
 * audio's clock) and log-probs when the C API has them. */
struct RawDecode {
  std::string text;
  std::vector<std::string> tokens;
  std::vector<float> times;
  std::vector<float> logprobs; /* empty without ys_log_probs */
  double wall = 0.0;
};

#if SHERPA_EMBED_ASR_HAS_SHERPA
/* nullptr when sherpa-onnx cannot load the model. The caller destroys it. */
const SherpaOnnxOfflineRecognizer* CreateRecognizer(const TransducerFiles& files, const DecodeSpec& spec);

/* Decode 16 kHz mono audio once (hotwords: sherpa's per-stream list, "" =
 * none). False when no stream could be made. */
bool DecodeOnce(const SherpaOnnxOfflineRecognizer* rec, const float* audio, int32_t n, const std::string& hotwords,
                RawDecode* out);
#endif

/* Mean of the token log-probs, or `none` without any. */
double MeanLogprob(const RawDecode& d, double none);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_ASR_MODEL_HPP_ */
