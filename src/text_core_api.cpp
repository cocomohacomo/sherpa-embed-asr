/**
 * @file text_core_api.cpp
 * @brief C ABI of the text core alone (asr_text_*): 正文化, the masked
 *        estimate and the homophone choices without a recognizer — for
 *        hosts and the Python wrapper (sherpa_embed_asr.textcore), which
 *        runs the product's C++ instead of the Python reference
 *        (docs/HOMOPHONE.md).
 */
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "sherpa_embed_asr/asr_c_api.h"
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

std::string Esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) continue;
    o += c;
  }
  return o;
}

/* "k=v;k=v" → the value of key (schema default when absent) */
std::string Opt(const std::string& options, const char* key) {
  size_t pos = 0;
  const std::string k = std::string(key) + "=";
  while (pos <= options.size()) {
    size_t end = options.find_first_of(";\n", pos);
    if (end == std::string::npos) end = options.size();
    if (options.compare(pos, k.size(), k) == 0) return options.substr(pos + k.size(), end - pos - k.size());
    pos = end + 1;
  }
  return std::string(key) == "root" ? std::string() : SchemaDefault(key);
}

std::string UpdatesJson(const std::vector<HomophoneUpdate>& ups) {
  std::string js = "[";
  for (size_t i = 0; i < ups.size(); ++i) {
    const HomophoneUpdate& u = ups[i];
    js += (i ? "," : "") + std::string("{\"final\":") + std::to_string(u.final_id) + ",\"by\":\"" +
          (u.by_user ? "user" : "auto") + "\",\"before\":\"" + Esc(u.before) + "\",\"text\":\"" + Esc(u.text) +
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
    const std::string o = options ? options : "";
    const std::string root = Opt(o, "root");
    auto R = [&](const std::string& p) { return p.empty() ? p : ResolveUnder(root, p); };
    auto* t = new AsrText();
    std::string err;
    if (!t->dict.Load(R(Opt(o, "seibunka_dict")))) t->error = "kana-kanji table not found: " + R(Opt(o, "seibunka_dict"));
    else if (!t->ngram.Load(R(Opt(o, "seibunka_lm")), &err)) t->error = "n-gram: " + err;
    if (!t->error.empty()) return t;
    const std::string keep = Opt(o, "seibunka_keep");
    if (!keep.empty()) t->dict.LoadKeep(R(keep));
    SeibunkaParams sp; /* as CorrectionRuntime::Init with the n-gram scorer */
    sp.window = std::atoi(Opt(o, "seibunka_window").c_str());
    sp.margin = std::atof(Opt(o, "seibunka_margin").c_str());
    sp.fillers = Opt(o, "seibunka_fillers") != "0";
    sp.word_bounds = true;
    sp.single_margin = std::atof(Opt(o, "seibunka_single_margin").c_str());
    t->seibunka.Init(sp, &t->dict);
    const std::string ranker = Opt(o, "seibunka_ranker");
    if (!ranker.empty() && t->ranker.Load(R(ranker), &err))
      t->seibunka.SetRanker(&t->ranker, std::atof(Opt(o, "seibunka_ranker_weight").c_str()));
    HomophoneParams hp;
    hp.confirm_prob = std::atof(Opt(o, "homophone_confirm_prob").c_str());
    hp.auto_prob = std::atof(Opt(o, "homophone_auto_prob").c_str());
    hp.user_bonus = std::atof(Opt(o, "homophone_user_bonus").c_str());
    t->homo.Init(&t->ngram, hp);
    return t;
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
    const std::string js = "{\"final\":" + std::to_string(id) + ",\"text\":\"" + Esc(final_text) + "\",\"marked\":\"" +
                           Esc(t->homo.Marked(id)) + "\",\"edits\":" + edits + "},\"choices\":" +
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
  std::lock_guard<std::mutex> lock(t->mu);
  return Out(HomophoneSession::Json(t->homo.Pending()), out, out_len);
}

ASR_API int asr_text_final(AsrText* t, int64_t final_id, int32_t marked, char* out, int32_t out_len) {
  if (!t || !t->error.empty()) return -1;
  std::lock_guard<std::mutex> lock(t->mu);
  return Out(marked ? t->homo.Marked(final_id) : t->homo.Text(final_id), out, out_len);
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
    char buf[32];
    for (size_t i = 0; i < p.size(); ++i) {
      std::snprintf(buf, sizeof(buf), "%s%.6f", i ? "," : "", p[i]);
      js += buf;
    }
    return Out(js + "]", out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API void asr_text_reset(AsrText* t) {
  if (!t) return;
  std::lock_guard<std::mutex> lock(t->mu);
  t->seibunka.ClearSession();
  t->homo.Clear();
  t->next_final = 0;
}

}  /* extern "C" */
