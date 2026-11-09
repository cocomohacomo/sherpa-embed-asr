/**
 * @file engine_options.cpp
 * @brief Native option parsing, config=<json> preparation (shared schema,
 *        python AsrHarnessConfig.from_dict) and the option dump.
 */
#include "engine_options.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {

EngineOptionsNative::EngineOptionsNative() {
  std::string unknown;
  ParseOptions(SchemaDefaultOptions().c_str(), this, &unknown);
  if (!unknown.empty()) throw std::logic_error("config_schema.json defaults: unknown native options: " + unknown);
}

bool ParseNumber(const std::string& v, double* out) {
  /* locale-independent (a host may set a ',' decimal locale) and strict:
   * "0.3x" or "" is an error, not 0.3 / 0 like atof */
  std::istringstream in(v);
  in.imbue(std::locale::classic());
  double d = 0.0;
  in >> d;
  if (in.fail() || !std::isfinite(d)) return false;
  in >> std::ws;
  if (!in.eof()) return false;
  *out = d;
  return true;
}

bool ParseBool(const std::string& v) {
  return v == "1" || v == "true" || v == "yes" || v == "on" || v == "rule";
}

void ParseOptions(const char* text, EngineOptionsNative* o, std::string* unknown) {
  if (!text) return;
  std::string s(text);
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t end = s.find_first_of(";\n", pos);
    if (end == std::string::npos) end = s.size();
    std::string item = TrimAscii(s.substr(pos, end - pos));
    pos = end + 1;
    if (item.empty()) continue;
    const size_t eq = item.find('=');
    if (eq == std::string::npos) {
      *unknown += item + " ";
      continue;
    }
    std::string k = TrimAscii(item.substr(0, eq));
    const std::string v = TrimAscii(item.substr(eq + 1));
    if (k == "config") continue; /* applied by PrepareConfig */
    /* canonical (python) names map to the native option names */
    const std::string nk = NativeOptionName(k);
    if (!nk.empty()) k = nk;
    double parsed = 0.0;
    const bool number_ok = ParseNumber(v, &parsed);
    bool bad_number = false;
    /* numeric keys call num(); a bad value leaves the option unchanged */
    auto num = [&]() {
      if (!number_ok) bad_number = true;
      return number_ok ? parsed : 0.0;
    };
    /* copy only when the value is not a number (rare): restored below if a
     * numeric key used it */
    std::unique_ptr<EngineOptionsNative> before;
    if (!number_ok) before = std::make_unique<EngineOptionsNative>(*o);
    if (k == "embedding_model") o->embedding_model = v;
    else if (k == "segmentation_model") o->segmentation_model = v;
    else if (k == "early_commit_sec") o->early_commit_sec = num();
    else if (k == "early_commit_guard_sec") o->early_commit_guard_sec = num();
    else if (k == "early_commit_quiet_db") o->early_commit_quiet_db = num();
    else if (k == "early_commit_quiet_rel") o->early_commit_quiet_rel = num();
    else if (k == "early_commit_force_factor") o->early_commit_force_factor = num();
    else if (k == "pause_change_threshold") o->dia.pause_change_threshold = static_cast<float>(num());
    else if (k == "vad_threshold") o->vad_threshold = static_cast<float>(num());
    else if (k == "vad_min_silence") o->vad_min_silence = static_cast<float>(num());
    else if (k == "vad_min_speech") o->vad_min_speech = static_cast<float>(num());
    else if (k == "speech_pad_sec") o->speech_pad_sec = num();
    else if (k == "asr_lead_pad_sec") o->asr_lead_pad_sec = num() < 0.0 ? 0.0 : num();
    else if (k == "punctuation") o->punctuation = v == "model" ? 2 : (v == "off" || v == "0" ? 0 : 1);
    else if (k == "punct_model") o->punct_model = v;
    else if (k == "root") o->root = v;
    else if (k == "dictionary") o->dictionary = v;
    else if (k == "hotwords_score") o->hotwords_score = static_cast<float>(num());
    else if (k == "max_active_paths") o->max_active_paths = static_cast<int32_t>(num());
    else if (k == "emit_partials") o->emit_partials = ParseBool(v);
    else if (k == "partial_interval_sec") o->partial_interval_sec = num();
    else if (k == "partial_clock") o->partial_stream_clock = v == "stream";
    else if (k == "partial_max_duty") o->partial_max_duty = num();
    else if (k == "partial_growth") o->partial_growth = num();
    else if (k == "polish_residency") o->polish_lazy_unload = v == "lazy_unload";
    else if (k == "polish_idle_unload_sec") o->polish_idle_unload_sec = num();
    else if (k == "llm_context") o->llm_context = ParseBool(v);
    else if (k == "parallel_workers") o->parallel_workers = static_cast<int32_t>(num());
    else if (k == "asr_pool_threads") o->asr_pool_threads = static_cast<int32_t>(num());
    else if (k == "llm_low_logprob") o->llm_low_logprob = num();
    else if (k == "short_text_min_logprob") o->short_text_min_logprob = (v == "off" || v == "none") ? 1.0 : num();
    else if (k == "short_text_max_chars") o->short_text_max_chars = static_cast<int32_t>(num());
    else if (k == "sentence_commit") o->sentence_commit = ParseBool(v);
    else if (k == "turn_commit") o->turn_commit = ParseBool(v);
    else if (k == "asr_unit") o->segment_decode = v == "segment";
    else if (k == "diar_asr_parallel") o->diar_asr_parallel = ParseBool(v);
    else if (k == "change_cut") {
      std::string m;
      for (char ch : v)
        if (ch != ' ' && ch != '\t') m.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      o->dia.change_cut = m.empty() ? "quietest" : m;
    }
    else if (k == "numerals") o->numerals_digits = v != "kanji";
    else if (k == "punct_cut_end_threshold") o->punct_cut_end_threshold = num();
    else if (k == "relabel_on_flush") o->relabel_on_flush = ParseBool(v);
    else if (k == "relabel_threshold") o->dia.relabel_threshold = static_cast<float>(num());
    else if (k == "relabel_center") o->dia.relabel_center = ParseBool(v);
    else if (k == "relabel_center_threshold") o->dia.relabel_center_threshold = static_cast<float>(num());
    else if (k == "live_center") o->dia.live_center = ParseBool(v);
    else if (k == "live_center_threshold") o->dia.live_center_threshold = static_cast<float>(num());
    else if (k == "live_center_sticky") o->dia.live_center_sticky = static_cast<float>(num());
    else if (k == "live_center_min_pieces") o->dia.live_center_min_pieces = static_cast<int32_t>(num());
    else if (k == "relabel_micro_threshold") o->dia.relabel_micro_threshold = static_cast<float>(num());
    else if (k == "relabel_min_cluster_sec") o->dia.relabel_min_cluster_sec = static_cast<float>(num());
    else if (k == "live_relabel_sec") o->dia.live_relabel_sec = static_cast<float>(num());
    else if (k == "min_new_speaker_sec") o->dia.min_new_speaker_sec = static_cast<float>(num());
    else if (k == "expected_speakers") o->dia.expected_speakers = static_cast<int32_t>(num());
    else if (k == "extra_speaker_min_sec") o->dia.extra_speaker_min_sec = static_cast<float>(num());
    else if (k == "relabel_absorb_share") o->dia.relabel_absorb_share = static_cast<float>(num());
    else if (k == "asr_split_shift_sec") o->asr_split_shift_sec = num();
    else if (k == "turn_commit_window_sec") o->turn_commit_window_sec = num();
    else if (k == "turn_commit_threshold") o->turn_commit_threshold = static_cast<float>(num());
    else if (k == "turn_commit_pause_sec") o->turn_commit_pause_sec = static_cast<float>(num());
    else if (k == "turn_commit_guard_sec") o->turn_commit_guard_sec = num();
    else if (k == "turn_commit_interval_sec") o->turn_commit_interval_sec = num();
    else if (k == "sentence_commit_min_sec") o->sentence_commit_min_sec = num();
    else if (k == "sentence_commit_gap_sec") o->sentence_commit_gap_sec = num();
    else if (k == "sentence_commit_guard_sec") o->sentence_commit_guard_sec = num();
    else if (k == "sentence_commit_logodds") o->sentence_commit_logodds = num();
    else if (k == "sentence_commit_min_evidence") o->sentence_commit_min_evidence = static_cast<int32_t>(num());
    else if (k == "similarity_threshold") o->dia.similarity_threshold = static_cast<float>(num());
    else if (k == "sticky_similarity") o->dia.sticky_similarity = static_cast<float>(num());
    else if (k == "change_threshold") o->dia.change_threshold = static_cast<float>(num());
    else if (k == "change_detection") o->dia.change_detection = ParseBool(v);
    else if (k == "seg_overlap") o->dia.seg_overlap = ParseBool(v);
    else if (k == "seg_aizuchi") o->dia.seg_aizuchi = ParseBool(v);
    else if (k == "seg_skip_no_change") o->dia.seg_skip_no_change = ParseBool(v);
    else if (k == "speaker_gap_seconds") o->dia.speaker_gap_seconds = static_cast<float>(num());
    else if (k == "sticky_max_sec") o->dia.sticky_max_sec = static_cast<float>(num());
    else if (k == "trim_silence_db") o->dia.trim_silence_db = static_cast<float>(num());
    else if (k == "soft_cap") o->dia.soft_cap = static_cast<int32_t>(num());
    else if (k == "speaker_memory") o->dia.speaker_memory = static_cast<int32_t>(num());
    else if (k == "change_window_sec") o->dia.change_window_sec = static_cast<float>(num());
    else if (k == "change_hop_sec") o->dia.change_hop_sec = static_cast<float>(num());
    else if (k == "min_piece_sec") o->dia.min_piece_sec = static_cast<float>(num());
    else if (k == "change_snap_pause_sec") o->dia.change_snap_pause_sec = static_cast<float>(num());
    else if (k == "change_snap_db") o->dia.change_snap_db = static_cast<float>(num());
    else if (k == "embed_cache") o->dia.embed_cache = ParseBool(v);
    else if (k == "embed_cache_max") o->dia.embed_cache_max = static_cast<int32_t>(num());
    else if (k == "embed_backend") o->dia.embed_backend = v;
    else if (k == "trunk_model") o->dia.trunk_model = v;
    else if (k == "head_model") o->dia.head_model = v;
    else if (k == "embed_trunk_share") o->dia.embed_trunk_share = ParseBool(v);
    else if (k == "absorb_backchannel") o->turns.absorb_backchannel = ParseBool(v);
    else if (k == "backchannel_seconds") o->turns.backchannel_seconds = num();
    else if (k == "max_gap_seconds") o->turns.max_gap_seconds = num();
    else if (k == "max_turn_seconds") o->turns.max_turn_seconds = num();
    else if (k == "diarization_backend") o->diarization_backend = v;
    else if (k == "voiceprint_bundle") o->voiceprint_bundle = v;
    else if (k == "voiceprint_store") o->voiceprint_store = v;
    else if (k == "voiceprint_calibration") o->voiceprint_calibration = v;
    else if (k == "voiceprint_policy") o->voiceprint_policy = v;
    else if (k == "voiceprint_pin_identified") o->voiceprint_pin_identified = ParseBool(v);
    else if (k == "voiceprint_link_unverified") o->voiceprint_link_unverified = ParseBool(v);
    else if (k == "voiceprint_create_store") o->voiceprint_create_store = ParseBool(v);
    else if (k == "voiceprint_promote_min_sec") o->voiceprint_promote_min_sec = static_cast<float>(num());
    else if (k == "voiceprint_promote_every_sec") o->voiceprint_promote_every_sec = static_cast<float>(num());
    else *unknown += k + " ";
    if (bad_number) {
      *o = *before;
      *unknown += k + "=" + v + "(not a number) ";
    }
  }
}


std::string OptionValue(const std::string& opts, const std::string& key) {
  std::string found;
  size_t pos = 0;
  while (pos <= opts.size()) {
    size_t end = opts.find_first_of(";\n", pos);
    if (end == std::string::npos) end = opts.size();
    const std::string item = TrimAscii(opts.substr(pos, end - pos));
    const size_t eq = item.find('=');
    if (eq != std::string::npos && TrimAscii(item.substr(0, eq)) == key) found = TrimAscii(item.substr(eq + 1));
    pos = end + 1;
  }
  return found;
}

AsrPolishLevel PolishLevelFromText(const std::string& v) {
  if (v == "keba" || v == "a") return ASR_POLISH_KEBA;
  if (v == "filler" || v == "b") return ASR_POLISH_FILLER;
  if (v == "normalize" || v == "c" || v == "seibun") return ASR_POLISH_NORMALIZE;
  if (v == "summarize" || v == "summary") return ASR_POLISH_SUMMARIZE;
  if (v == "clean") return ASR_POLISH_CLEAN;
  if (v == "formal") return ASR_POLISH_FORMAL;
  return ASR_POLISH_OFF;
}

void ApplyOwnedStrings(const std::map<std::string, std::string>& owned, AsrConfig* c) {
  auto str = [&](const char* name, const char** field) {
    const auto it = owned.find(name);
    if (it != owned.end()) *field = it->second.c_str();
  };
  str("model_dir", &c->model_dir);
  str("vad_model_path", &c->vad_model_path);
  str("encoder_path", &c->encoder_path);
  str("decoder_path", &c->decoder_path);
  str("joiner_path", &c->joiner_path);
  str("tokens_path", &c->tokens_path);
  str("provider", &c->provider);
}

bool PrepareConfig(const AsrConfig& in, const char* options, PreparedConfig* out) {
  out->cfg = in;
  const std::string user = options ? options : "";
  const std::string path = OptionValue(user, "config");
  if (path.empty()) {
    out->options = user;
    return true;
  }
  const std::string root = DiscoverInstallRoot(OptionValue(user, "root"));
  std::string native;
  std::map<std::string, std::string> fields;
  if (!LoadConfigJson(ResolveUnder(root, path), &native, &fields, &out->error)) return false;
  out->options = native + user; /* the caller's options override the file */
  for (const auto& f : fields) {
    const std::string& k = f.first;
    const std::string& v = f.second;
    double d = 0.0;
    if (!ParseNumber(v, &d)) d = 0.0; /* JSON numbers; non-numeric only for string fields */
    if (k == "sample_rate") out->cfg.sample_rate = static_cast<int32_t>(d);
    else if (k == "num_threads_asr") out->cfg.num_threads_asr = static_cast<int32_t>(d);
    else if (k == "enable_diarization") out->cfg.enable_diarization = ParseBool(v) ? 1 : 0;
    else if (k == "max_speakers") out->cfg.max_speakers = static_cast<int32_t>(d);
    else if (k == "max_speech_sec") out->cfg.max_speech_sec = static_cast<float>(d);
    else if (k == "rtf_warn_threshold") out->cfg.rtf_warn_threshold = static_cast<float>(d);
    else if (k == "debug") out->cfg.debug = ParseBool(v) ? 1 : 0;
    else if (k == "polish_level") out->cfg.polish_level = PolishLevelFromText(v);
    else out->owned[k] = v; /* string fields (paths, provider) */
  }
  return true;
}


std::map<std::string, std::string> DumpOptions(const EngineOptionsNative& o, const AsrConfig& c) {
  std::map<std::string, std::string> m;
  auto num = [](double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return std::string(buf);
  };
  auto flag = [](bool b) { return std::string(b ? "true" : "false"); };
  m["embedding_model"] = o.embedding_model;
  m["segmentation_model"] = o.segmentation_model;
  m["early_commit_sec"] = num(o.early_commit_sec);
  m["early_commit_guard_sec"] = num(o.early_commit_guard_sec);
  m["early_commit_quiet_db"] = num(o.early_commit_quiet_db);
  m["early_commit_quiet_rel"] = num(o.early_commit_quiet_rel);
  m["early_commit_force_factor"] = num(o.early_commit_force_factor);
  m["pause_change_threshold"] = num(o.dia.pause_change_threshold);
  m["vad_threshold"] = num(o.vad_threshold);
  m["vad_min_silence"] = num(o.vad_min_silence);
  m["vad_min_speech"] = num(o.vad_min_speech);
  m["speech_pad_sec"] = num(o.speech_pad_sec);
  m["asr_lead_pad_sec"] = num(o.asr_lead_pad_sec);
  m["punctuation"] = o.punctuation == 2 ? "model" : (o.punctuation == 1 ? "rule" : "off");
  m["punct_model"] = o.punct_model;
  m["dictionary"] = o.dictionary;
  m["hotwords_score"] = num(o.hotwords_score);
  m["max_active_paths"] = num(o.max_active_paths);
  m["emit_partials"] = flag(o.emit_partials);
  m["partial_interval_sec"] = num(o.partial_interval_sec);
  m["partial_clock"] = o.partial_stream_clock ? "stream" : "wall";
  m["partial_max_duty"] = num(o.partial_max_duty);
  m["partial_growth"] = num(o.partial_growth);
  m["polish_residency"] = o.polish_lazy_unload ? "lazy_unload" : "resident";
  m["polish_idle_unload_sec"] = num(o.polish_idle_unload_sec);
  m["llm_context"] = flag(o.llm_context);
  m["parallel_workers"] = num(o.parallel_workers);
  m["asr_pool_threads"] = num(o.asr_pool_threads);
  m["llm_low_logprob"] = num(o.llm_low_logprob);
  m["short_text_min_logprob"] = o.short_text_min_logprob >= 0.0 ? "none" : num(o.short_text_min_logprob);
  m["short_text_max_chars"] = num(o.short_text_max_chars);
  m["sentence_commit"] = flag(o.sentence_commit);
  m["turn_commit"] = flag(o.turn_commit);
  m["asr_unit"] = o.segment_decode ? "segment" : "piece";
  m["diar_asr_parallel"] = o.diar_asr_parallel ? "true" : "false";
  m["numerals"] = o.numerals_digits ? "digits" : "kanji";
  m["punct_cut_end_threshold"] = num(o.punct_cut_end_threshold);
  m["relabel_on_flush"] = flag(o.relabel_on_flush);
  m["relabel_threshold"] = num(o.dia.relabel_threshold);
  m["relabel_center"] = flag(o.dia.relabel_center);
  m["relabel_center_threshold"] = num(o.dia.relabel_center_threshold);
  m["live_center"] = flag(o.dia.live_center);
  m["live_center_threshold"] = num(o.dia.live_center_threshold);
  m["live_center_sticky"] = num(o.dia.live_center_sticky);
  m["live_center_min_pieces"] = num(o.dia.live_center_min_pieces);
  m["relabel_micro_threshold"] = num(o.dia.relabel_micro_threshold);
  m["relabel_min_cluster_sec"] = num(o.dia.relabel_min_cluster_sec);
  m["live_relabel_sec"] = num(o.dia.live_relabel_sec);
  m["min_new_speaker_sec"] = num(o.dia.min_new_speaker_sec);
  m["expected_speakers"] = num(o.dia.expected_speakers);
  m["extra_speaker_min_sec"] = num(o.dia.extra_speaker_min_sec);
  m["relabel_absorb_share"] = num(o.dia.relabel_absorb_share);
  m["asr_split_shift_sec"] = num(o.asr_split_shift_sec);
  m["turn_commit_window_sec"] = num(o.turn_commit_window_sec);
  m["turn_commit_threshold"] = num(o.turn_commit_threshold);
  m["turn_commit_pause_sec"] = num(o.turn_commit_pause_sec);
  m["turn_commit_guard_sec"] = num(o.turn_commit_guard_sec);
  m["turn_commit_interval_sec"] = num(o.turn_commit_interval_sec);
  m["sentence_commit_min_sec"] = num(o.sentence_commit_min_sec);
  m["sentence_commit_gap_sec"] = num(o.sentence_commit_gap_sec);
  m["sentence_commit_guard_sec"] = num(o.sentence_commit_guard_sec);
  m["sentence_commit_logodds"] = num(o.sentence_commit_logodds);
  m["sentence_commit_min_evidence"] = num(o.sentence_commit_min_evidence);
  m["similarity_threshold"] = num(o.dia.similarity_threshold);
  m["sticky_similarity"] = num(o.dia.sticky_similarity);
  m["change_threshold"] = num(o.dia.change_threshold);
  m["change_detection"] = flag(o.dia.change_detection);
  m["seg_overlap"] = flag(o.dia.seg_overlap);
  m["seg_aizuchi"] = flag(o.dia.seg_aizuchi);
  m["seg_skip_no_change"] = flag(o.dia.seg_skip_no_change);
  m["speaker_gap_seconds"] = num(o.dia.speaker_gap_seconds);
  m["sticky_max_sec"] = num(o.dia.sticky_max_sec);
  m["trim_silence_db"] = num(o.dia.trim_silence_db);
  m["soft_cap"] = num(o.dia.soft_cap);
  m["speaker_memory"] = num(o.dia.speaker_memory);
  m["change_window_sec"] = num(o.dia.change_window_sec);
  m["change_hop_sec"] = num(o.dia.change_hop_sec);
  m["min_piece_sec"] = num(o.dia.min_piece_sec);
  m["change_cut"] = o.dia.change_cut;
  m["change_snap_pause_sec"] = num(o.dia.change_snap_pause_sec);
  m["change_snap_db"] = num(o.dia.change_snap_db);
  m["embed_cache"] = o.dia.embed_cache ? "true" : "false";
  m["embed_cache_max"] = num(o.dia.embed_cache_max);
  m["embed_backend"] = o.dia.embed_backend;
  m["trunk_model"] = o.dia.trunk_model;
  m["head_model"] = o.dia.head_model;
  m["embed_trunk_share"] = o.dia.embed_trunk_share ? "true" : "false";
  m["absorb_backchannel"] = flag(o.turns.absorb_backchannel);
  m["backchannel_seconds"] = num(o.turns.backchannel_seconds);
  m["max_gap_seconds"] = num(o.turns.max_gap_seconds);
  m["max_turn_seconds"] = num(o.turns.max_turn_seconds);
  m["diarization_backend"] = o.diarization_backend;
  m["voiceprint_bundle"] = o.voiceprint_bundle;
  m["voiceprint_store"] = o.voiceprint_store;
  m["voiceprint_calibration"] = o.voiceprint_calibration;
  m["voiceprint_policy"] = o.voiceprint_policy;
  m["voiceprint_pin_identified"] = flag(o.voiceprint_pin_identified);
  m["voiceprint_link_unverified"] = flag(o.voiceprint_link_unverified);
  m["voiceprint_create_store"] = flag(o.voiceprint_create_store);
  m["voiceprint_promote_min_sec"] = num(o.voiceprint_promote_min_sec);
  m["voiceprint_promote_every_sec"] = num(o.voiceprint_promote_every_sec);
  /* AsrConfig (struct:<field>) */
  auto cs = [](const char* p) { return std::string(p ? p : ""); };
  m["struct:model_dir"] = cs(c.model_dir);
  m["struct:vad_model_path"] = cs(c.vad_model_path);
  m["struct:encoder_path"] = cs(c.encoder_path);
  m["struct:decoder_path"] = cs(c.decoder_path);
  m["struct:joiner_path"] = cs(c.joiner_path);
  m["struct:tokens_path"] = cs(c.tokens_path);
  m["struct:provider"] = cs(c.provider);
  m["struct:sample_rate"] = num(c.sample_rate);
  m["struct:num_threads_asr"] = num(c.num_threads_asr);
  m["struct:enable_diarization"] = flag(c.enable_diarization != 0);
  m["struct:max_speakers"] = num(c.max_speakers);
  m["struct:max_speech_sec"] = num(c.max_speech_sec);
  m["struct:rtf_warn_threshold"] = num(c.rtf_warn_threshold);
  m["struct:debug"] = flag(c.debug != 0);
  static const char* kLevels[] = {"off", "keba", "filler", "normalize", "summarize", "clean", "formal"};
  const int lv = static_cast<int>(c.polish_level);
  m["struct:polish_level"] = (lv >= 0 && lv <= 6) ? kLevels[lv] : "off";
  return m;
}

}  // namespace sherpa_embed_asr
