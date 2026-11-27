/**
 * @file engine_hotwords.cpp
 * @brief Engine: hotwords added during the session (greedy -> beam search swap) and
 *        the user's edits of finals (docs/REALTIME_FEEDBACK.md).
 */
#include "engine_impl.hpp"
#include "error_code.hpp"
#include "text_format.hpp"
#include "llm_context.hpp"
#include "sherpa_embed_asr/term_learner.hpp"

namespace sherpa_embed_asr {

int32_t Engine::SetHotwords(const char* terms) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)terms;
  SetLastError("built without sherpa-onnx", ASR_ERR_UNSUPPORTED);
  return -1;
#else
  if (!impl_->asr) {
    SetLastError("engine not ready", ASR_ERR_NOT_READY);
    return -1;
  }
  if (impl_->token_chars.empty()) impl_->token_chars = LoadTokenChars(impl_->asr_files.tokens);
  std::vector<std::string> ok, bad;
  std::string lines, lines_corr;
  const std::string all = terms ? terms : "";
  size_t pos = 0;
  while (pos <= all.size()) {
    size_t end = all.find('\n', pos);
    if (end == std::string::npos) end = all.size();
    std::string term = all.substr(pos, end - pos);
    pos = end + 1;
    /* "term", "term:score" or "term<TAB>score" */
    double score = 0.0;
    const size_t sep = term.find_last_of(":\t");
    if (sep != std::string::npos && sep + 1 < term.size()) {
      double v = 0.0;
      if (ParseWholeDouble(std::string_view(term).substr(sep + 1), &v) && v > 0.0) {
        score = v;
        term.resize(sep);
      }
    }
    while (!term.empty() && std::isspace(static_cast<unsigned char>(term.back()))) term.pop_back();
    size_t b = 0;
    while (b < term.size() && std::isspace(static_cast<unsigned char>(term[b]))) ++b;
    term = term.substr(b);
    if (term.empty() || std::find(ok.begin(), ok.end(), term) != ok.end()) continue;
    const std::u32string u = Utf8ToU32(term);
    const std::string line = TermDictionaryNative::HotwordLine(u, score, impl_->opt.hotwords_score, impl_->token_chars);
    if (line.empty()) {
      bad.push_back(term); /* a character the model cannot output */
      continue;
    }
    ok.push_back(term);
    lines += (lines.empty() ? "" : "\n") + line;
    lines_corr += (lines_corr.empty() ? "" : "\n") +
                  TermDictionaryNative::HotwordLine(u, score, impl_->opt.correction_hotword_score, impl_->token_chars);
  }
  bool build = false;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->live_terms = ok;
    impl_->live_rejected = bad;
    impl_->live_hotwords = lines;
    impl_->live_hotwords_corr = lines_corr;
    if (!lines.empty() && !impl_->asr_beam && !impl_->asr_building) {
      impl_->asr_building = true;
      build = true;
    }
  }
  if (build) {
    /* Greedy recognizers ignore hotwords. Rebuild as beam search, then swap.
     * WASM is single-threaded here, so rebuild inline instead of creating a
     * native thread; desktop keeps the background rebuild behavior. */
#if defined(__EMSCRIPTEN__)
    const SherpaOnnxOfflineRecognizer* r = impl_->CreateAsr(impl_->asr_provider, true);
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    if (r) {
      impl_->asr = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
          r, [](const SherpaOnnxOfflineRecognizer* p) { SherpaOnnxDestroyOfflineRecognizer(p); });
      impl_->asr_beam = true;
    }
    impl_->asr_building = false;
#else
    if (impl_->asr_builder.joinable()) impl_->asr_builder.join();
    impl_->asr_builder = std::thread([this] {
      const SherpaOnnxOfflineRecognizer* r = impl_->CreateAsr(impl_->asr_provider, true);
      std::lock_guard<std::mutex> lock(impl_->asr_mu);
      if (r) {
        impl_->asr = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
            r, [](const SherpaOnnxOfflineRecognizer* p) { SherpaOnnxDestroyOfflineRecognizer(p); });
        impl_->asr_beam = true;
      }
      impl_->asr_building = false;
    });
#endif
  }
  return static_cast<int32_t>(ok.size());
#endif
}

int32_t Engine::EditFinal(double t0, double t1, const char* text, bool learn, std::vector<std::string>* added) {
  std::string before;
  const std::string after = text ? text : "";
  if (after.empty()) {
    SetLastError("empty text", ASR_ERR_INVALID_ARGUMENT);
    return -1;
  }
  if (!transcript_.EditText(ToSession(t0), ToSession(t1), after, &before)) {
    SetLastError("no final at that time (the session transcript was cleared?)", ASR_ERR_NOT_FOUND);
    return -1;
  }
  if (impl_->opt.llm_context) /* schema /2: the user's text for the final(s) */
    for (int64_t id : LlmIdsIn(ToSession(t0), ToSession(t1)))
      EmitLlmUpdate(LlmUpdateJson(id, "user_edit", ",\"text\":" + JsonQuote(after) + ",\"before\":" + JsonQuote(before)));
  if (!learn) return 0;
  std::vector<std::string> terms;
  std::map<std::string, double> scores;
  if (impl_->opt.learned_hotwords == "fixed") {
    terms = TermsFromEdit(before, after);
  } else {
    TermLearnerParams tp;
    tp.score_min = impl_->opt.learned_hotword_min;
    tp.score_max = std::max(impl_->opt.learned_hotword_min, impl_->opt.learned_hotword_max);
    for (const LearnedTerm& t : LearnTermsFromEdit(before, after, correction_ ? correction_->Dict() : nullptr,
                                                   correction_ ? correction_->Ngram() : nullptr, tp)) {
      terms.push_back(t.term);
      scores[t.term] = t.score;
    }
  }
  if (terms.empty()) return 0;
  std::vector<std::string> all;
  {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    all = impl_->live_terms;
#endif
  }
  std::vector<std::string> fresh;
  for (const auto& t : terms)
    if (std::find(all.begin(), all.end(), t) == all.end()) {
      all.push_back(t);
      fresh.push_back(t);
    }
  if (fresh.empty()) return 0;
  std::string joined;
  {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    for (const auto& kv : scores) impl_->learned_scores[kv.first] = kv.second;
    for (const auto& t : all) {
      const auto it = impl_->learned_scores.find(t);
      const bool scored = it != impl_->learned_scores.end() && it->second > 0.0;
      joined += (joined.empty() ? "" : "\n") + t + (scored ? ":" + FormatGeneral(it->second, 3) : std::string());
    }
#endif
  }
  if (SetHotwords(joined.c_str()) < 0) return -1;
  int32_t n = 0;
  {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    for (const auto& t : fresh)
      if (std::find(impl_->live_terms.begin(), impl_->live_terms.end(), t) != impl_->live_terms.end()) {
        if (added) added->push_back(t);
        ++n;
      }
#endif
  }
  return n;
}

std::string Engine::HomophonesJson() { return correction_ ? correction_->HomophonesJson() : "[]"; }

std::string Engine::HomophoneEvidence() { return correction_ ? correction_->HomophoneEvidence() : ""; }

int32_t Engine::AddHomophoneEvidence(const char* lines) {
  if (!correction_) {
    SetLastError("the text stages are off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  return correction_->AddHomophoneEvidence(lines ? lines : "");
}

int32_t Engine::ReplaceHomophoneEvidence(const char* lines) {
  if (!correction_) {
    SetLastError("the text stages are off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  return correction_->ReplaceHomophoneEvidence(lines ? lines : "");
}

int32_t Engine::ChooseHomophone(int64_t choice_id, const char* text) {
  if (!correction_) {
    SetLastError("the text stages are off", ASR_ERR_UNSUPPORTED);
    return -1;
  }
  correction_->Wait(); /* finals still in the text worker first: their points join the re-estimate */
  std::string err;
  const std::vector<CorrectionResult> ups = correction_->ChooseHomophone(choice_id, text ? text : "", &err);
  if (!err.empty()) {
    SetLastError(err);
    return -1;
  }
  for (const CorrectionResult& r : ups) EmitCorrection(r); /* transcript + ASR_EVENT_NORMALIZED per final */
  return static_cast<int32_t>(ups.size());
}

std::string Engine::HotwordsJson() const {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  return "{}";
#else
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  auto list = [](const std::vector<std::string>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
      s += i ? ",\"" : "\"";
      for (char c : v[i]) {
        if (c == '"' || c == '\\') s += '\\';
        if (static_cast<unsigned char>(c) >= 0x20) s += c;
      }
      s += "\"";
    }
    return s + "]";
  };
  /* active: finals decode with them now; pending: the beam-search recognizer is being made */
  const bool active = impl_->asr_beam && !impl_->live_terms.empty();
  return "{\"terms\":" + list(impl_->live_terms) + ",\"rejected\":" + list(impl_->live_rejected) +
         ",\"active\":" + (active ? "true" : "false") + ",\"pending\":" + (impl_->asr_building ? "true" : "false") +
         ",\"dictionary\":" + (impl_->dict_hotwords.empty() ? "false" : "true") + "}";
#endif
}

}  // namespace sherpa_embed_asr
