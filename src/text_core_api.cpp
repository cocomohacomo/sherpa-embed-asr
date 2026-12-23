/**
 * @file text_core_api.cpp
 * @brief C ABI of the text core alone (asr_text_*): 正文化, the masked
 *        estimate and the homophone choices without a recognizer — for
 *        hosts and the Python wrapper (sherpa_embed_asr.textcore), which
 *        runs the product's C++ instead of the Python reference
 *        (docs/HOMOPHONE.md).
 */
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "sherpa_embed_asr/asr_c_api.h"
#include "text_format.hpp"
#include "text_params.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/homophone.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"
#include "sherpa_embed_asr/seibunka.hpp"
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "sherpa_embed_asr/textpost.hpp"

using namespace sherpa_embed_asr;  // NOLINT

struct AsrText {
  std::mutex mu;
  KanaKanjiDict dict;
  NgramScorer ngram;
  SeibunkaRanker ranker;
  Seibunka seibunka;
  HomophoneSession homo;
  std::string error; /* creation failed: every call returns -1 */
  std::string note;  /* why the last call failed */
  int64_t next_final = 0;
};

namespace {

int Out(const std::string& text, char* out, int32_t out_len) {
  if (out && out_len > 0) {
    size_t n = std::min(text.size(), static_cast<size_t>(out_len - 1));
    if (n < text.size())
      while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    std::memcpy(out, text.data(), n);
    out[n] = '\0';
  }
  return static_cast<int>(text.size());
}

std::string UpdatesJson(const std::vector<HomophoneUpdate>& ups) {
  std::string js = "[";
  for (size_t i = 0; i < ups.size(); ++i) {
    const HomophoneUpdate& u = ups[i];
    js += (i ? "," : "") + std::string("{\"final\":") + std::to_string(u.final_id) + ",\"by\":\"" +
          (u.by_user ? "user" : "auto") + "\",\"before\":\"" + JsonEscape(u.before) + "\",\"text\":\"" + JsonEscape(u.text) +
          "\",\"choices\":[";
    for (size_t k = 0; k < u.choices.size(); ++k) js += (k ? "," : "") + std::to_string(u.choices[k]);
    js += "]}";
  }
  return js + "]";
}

}  // namespace

extern "C" {

ASR_API AsrText* asr_text_create(const char* options) {
  try {
    /* the engine's options and schema defaults (seibunka_*, homophone_*, root) */
    EngineOptionsNative o;
    std::string unknown;
    ParseOptions(options, &o, &unknown);
    const std::string& root = o.root;
    auto R = [&](const std::string& p) { return p.empty() ? p : ResolveUnder(root, p); };
    auto t = std::make_unique<AsrText>();
    std::string err;
    if (!t->dict.Load(R(o.seibunka_dict))) t->error = "kana-kanji table not found: " + R(o.seibunka_dict);
    else if (!t->ngram.Load(R(o.seibunka_lm.empty() ? "configs/seibunka_ngram.bin" : o.seibunka_lm), &err))
      t->error = "n-gram: " + err;
    if (!t->error.empty()) return t.release();
    if (!o.seibunka_keep.empty()) t->dict.LoadKeep(R(o.seibunka_keep));
    t->seibunka.Init(SeibunkaParamsFrom(o, true), &t->dict); /* as the engine's text worker */
    if (!o.seibunka_ranker.empty() && t->ranker.Load(R(o.seibunka_ranker), &err))
      t->seibunka.SetRanker(&t->ranker, o.seibunka_ranker_weight);
    const HomophoneParams hp = HomophoneParamsFrom(o);
    t->homo.Init(&t->ngram, hp);
    return t.release();
  } catch (...) {
    return nullptr;
  }
}

ASR_API void asr_text_destroy(AsrText* t) { delete t; }

ASR_API const char* asr_text_last_error(const AsrText* t) {
  return !t ? "null handle" : !t->error.empty() ? t->error.c_str() : t->note.c_str();
}

ASR_API int asr_text_normalize(AsrText* t, const char* text, char* out, int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    const SeibunkaOutput s = t->seibunka.Normalize(text ? text : "", &t->ngram);
    const int64_t id = ++t->next_final;
    const std::string final_text = t->homo.AddFinal(id, s);
    std::string edits = SeibunkaEditsJson(s); /* {"applied":[..],"suggestions":[..]} */
    edits.pop_back();
    const std::string js = "{\"final\":" + std::to_string(id) + ",\"text\":\"" + JsonEscape(final_text) + "\",\"marked\":\"" +
                           JsonEscape(t->homo.Marked(id)) + "\",\"edits\":" + edits + "},\"choices\":" +
                           HomophoneSession::Json(t->homo.PendingOf(id)) + "}";
    return Out(js, out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API int asr_text_choose(AsrText* t, int64_t choice_id, const char* text, char* out, int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    std::string err;
    const auto ups = t->homo.Choose(choice_id, text ? text : "", &err);
    if (ups.empty()) {
      t->note = err; /* asr_text_last_error; the handle stays usable */
      return -1;
    }
    return Out(UpdatesJson(ups), out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API int asr_text_pending(AsrText* t, char* out, int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    return Out(HomophoneSession::Json(t->homo.Pending()), out, out_len);
  } catch (...) { /* never across the C ABI */
    return -1;
  }
}

ASR_API int asr_text_final(AsrText* t, int64_t final_id, int32_t marked, char* out, int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    return Out(marked ? t->homo.Marked(final_id) : t->homo.Text(final_id), out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API int asr_text_mask_probs(AsrText* t, const char* left, const char* options, const char* right, char* out,
                                int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    std::vector<std::u32string> opts;
    const std::string all = options ? options : "";
    size_t pos = 0;
    while (pos <= all.size()) {
      size_t end = all.find('\n', pos);
      if (end == std::string::npos) end = all.size();
      opts.push_back(Utf8ToU32(all.substr(pos, end - pos)));
      pos = end + 1;
    }
    const std::vector<double> p = t->homo.MaskProbs(Utf8ToU32(left ? left : ""), opts, Utf8ToU32(right ? right : ""));
    std::string js = "[";
    for (size_t i = 0; i < p.size(); ++i) js += (i ? "," : "") + FormatFixed(p[i], 6);
    return Out(js + "]", out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API void asr_text_reset(AsrText* t) {
  if (!t) return;
  try {
    std::lock_guard<std::mutex> lock(t->mu);
    t->seibunka.ClearSession();
    t->homo.Clear();
    t->next_final = 0;
  } catch (...) {
  }
}

}  /* extern "C" */
