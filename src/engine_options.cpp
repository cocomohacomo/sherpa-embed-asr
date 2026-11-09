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

namespace {

std::string Fmt(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  return std::string(buf);
}
std::string Flag(bool b) { return std::string(b ? "true" : "false"); }

/* Strict number of the current value; a numeric setter that reads a bad
 * value marks the option (ParseOptions then restores and reports it). */
struct NumArg {
  bool ok = false;
  double value = 0.0;
  mutable bool used_bad = false;
  double operator()() const {
    if (!ok) used_bad = true;
    return ok ? value : 0.0;
  }
};

/* One native option: parse into, and dump from, EngineOptionsNative. The
 * single table replaces the parse if-chain and the dump list (R4). */
struct OptionSpec {
  const char* key;
  void (*set)(EngineOptionsNative* o, const std::string& v, const NumArg& num);
  std::string (*get)(const EngineOptionsNative& o); /* nullptr: not dumped */
  bool runtime = false;                            /* asr_engine_set_options may change it */
};

const std::vector<OptionSpec>& OptionTable() {
  static const std::vector<OptionSpec> table = {
  {"embedding_model", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->embedding_model = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.embedding_model; }},
  {"segmentation_model", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->segmentation_model = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.segmentation_model; }},
  {"early_commit_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->early_commit_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.early_commit_sec); }},
  {"early_commit_guard_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->early_commit_guard_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.early_commit_guard_sec); }},
  {"early_commit_quiet_db", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->early_commit_quiet_db = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.early_commit_quiet_db); }},
  {"early_commit_quiet_rel", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->early_commit_quiet_rel = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.early_commit_quiet_rel); }},
  {"early_commit_force_factor", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->early_commit_force_factor = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.early_commit_force_factor); }},
  {"pause_change_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.pause_change_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.pause_change_threshold); }},
  {"vad_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->vad_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.vad_threshold); }},
  {"vad_min_silence", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->vad_min_silence = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.vad_min_silence); }},
  {"vad_min_speech", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->vad_min_speech = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.vad_min_speech); }},
  {"speech_pad_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->speech_pad_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.speech_pad_sec); }},
  {"asr_lead_pad_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->asr_lead_pad_sec = num() < 0.0 ? 0.0 : num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.asr_lead_pad_sec); }},
  {"punctuation", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->punctuation = v == "model" ? 2 : (v == "off" || v == "0" ? 0 : 1); },
   [](const EngineOptionsNative& o) -> std::string { return o.punctuation == 2 ? "model" : (o.punctuation == 1 ? "rule" : "off"); }},
  {"punct_model", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->punct_model = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.punct_model; }},
  {"root", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->root = v; },
   nullptr},
  {"dictionary", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dictionary = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.dictionary; }},
  {"hotwords_score", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->hotwords_score = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.hotwords_score); }},
  {"max_active_paths", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->max_active_paths = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.max_active_paths); }},
  {"emit_partials", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->emit_partials = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.emit_partials); }, true},
  {"partial_interval_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_interval_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_interval_sec); }, true},
  {"partial_clock", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->partial_stream_clock = v == "stream"; },
   [](const EngineOptionsNative& o) -> std::string { return o.partial_stream_clock ? "stream" : "wall"; }, true},
  {"partial_max_duty", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_max_duty = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_max_duty); }, true},
  {"partial_growth", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_growth = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_growth); }, true},
  {"polish_residency", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->polish_lazy_unload = v == "lazy_unload"; },
   [](const EngineOptionsNative& o) -> std::string { return o.polish_lazy_unload ? "lazy_unload" : "resident"; }},
  {"polish_idle_unload_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->polish_idle_unload_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.polish_idle_unload_sec); }},
  {"llm_context", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->llm_context = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.llm_context); }},
  {"parallel_workers", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->parallel_workers = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.parallel_workers); }},
  {"asr_pool_threads", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->asr_pool_threads = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.asr_pool_threads); }},
  {"llm_low_logprob", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->llm_low_logprob = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.llm_low_logprob); }},
  {"short_text_min_logprob", [](EngineOptionsNative* o, const std::string& v, const NumArg& num) { o->short_text_min_logprob = (v == "off" || v == "none") ? 1.0 : num(); },
   [](const EngineOptionsNative& o) -> std::string { return o.short_text_min_logprob >= 0.0 ? "none" : Fmt(o.short_text_min_logprob); }},
  {"short_text_max_chars", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->short_text_max_chars = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.short_text_max_chars); }},
  {"sentence_commit", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->sentence_commit = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.sentence_commit); }},
  {"turn_commit", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->turn_commit = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.turn_commit); }},
  {"asr_unit", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->segment_decode = v == "segment"; },
   [](const EngineOptionsNative& o) -> std::string { return o.segment_decode ? "segment" : "piece"; }},
  {"diar_asr_parallel", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->diar_asr_parallel = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return o.diar_asr_parallel ? "true" : "false"; }},
  {"change_cut", [](EngineOptionsNative* o, const std::string& v, const NumArg&) {
      std::string m;
      for (char ch : v)
      if (ch != ' ' && ch != '\t') m.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      o->dia.change_cut = m.empty() ? "quietest" : m;
    },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.change_cut; }},
  {"numerals", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->numerals_digits = v != "kanji"; },
   [](const EngineOptionsNative& o) -> std::string { return o.numerals_digits ? "digits" : "kanji"; }},
  {"punct_cut_end_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->punct_cut_end_threshold = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.punct_cut_end_threshold); }},
  {"relabel_on_flush", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->relabel_on_flush = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.relabel_on_flush); }},
  {"relabel_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.relabel_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.relabel_threshold); }},
  {"relabel_center", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.relabel_center = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.relabel_center); }},
  {"relabel_center_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.relabel_center_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.relabel_center_threshold); }},
  {"live_center", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.live_center = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.live_center); }},
  {"live_center_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.live_center_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.live_center_threshold); }},
  {"live_center_sticky", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.live_center_sticky = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.live_center_sticky); }},
  {"live_center_min_pieces", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.live_center_min_pieces = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.live_center_min_pieces); }},
  {"relabel_micro_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.relabel_micro_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.relabel_micro_threshold); }},
  {"relabel_min_cluster_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.relabel_min_cluster_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.relabel_min_cluster_sec); }},
  {"live_relabel_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.live_relabel_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.live_relabel_sec); }},
  {"min_new_speaker_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.min_new_speaker_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.min_new_speaker_sec); }},
  {"expected_speakers", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.expected_speakers = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.expected_speakers); }},
  {"extra_speaker_min_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.extra_speaker_min_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.extra_speaker_min_sec); }},
  {"relabel_absorb_share", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.relabel_absorb_share = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.relabel_absorb_share); }},
  {"asr_split_shift_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->asr_split_shift_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.asr_split_shift_sec); }},
  {"turn_commit_window_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turn_commit_window_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turn_commit_window_sec); }},
  {"turn_commit_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turn_commit_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turn_commit_threshold); }},
  {"turn_commit_pause_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turn_commit_pause_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turn_commit_pause_sec); }},
  {"turn_commit_guard_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turn_commit_guard_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turn_commit_guard_sec); }},
  {"turn_commit_interval_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turn_commit_interval_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turn_commit_interval_sec); }},
  {"sentence_commit_min_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->sentence_commit_min_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.sentence_commit_min_sec); }},
  {"sentence_commit_gap_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->sentence_commit_gap_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.sentence_commit_gap_sec); }},
  {"sentence_commit_guard_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->sentence_commit_guard_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.sentence_commit_guard_sec); }},
  {"sentence_commit_logodds", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->sentence_commit_logodds = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.sentence_commit_logodds); }},
  {"sentence_commit_min_evidence", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->sentence_commit_min_evidence = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.sentence_commit_min_evidence); }},
  {"similarity_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.similarity_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.similarity_threshold); }},
  {"sticky_similarity", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.sticky_similarity = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.sticky_similarity); }},
  {"change_threshold", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.change_threshold = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.change_threshold); }},
  {"change_detection", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.change_detection = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.change_detection); }},
  {"seg_overlap", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.seg_overlap = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.seg_overlap); }},
  {"seg_aizuchi", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.seg_aizuchi = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.seg_aizuchi); }},
  {"seg_skip_no_change", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.seg_skip_no_change = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.dia.seg_skip_no_change); }},
  {"speaker_gap_seconds", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.speaker_gap_seconds = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.speaker_gap_seconds); }},
  {"sticky_max_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.sticky_max_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.sticky_max_sec); }},
  {"trim_silence_db", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.trim_silence_db = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.trim_silence_db); }},
  {"soft_cap", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.soft_cap = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.soft_cap); }},
  {"speaker_memory", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.speaker_memory = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.speaker_memory); }},
  {"change_window_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.change_window_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.change_window_sec); }},
  {"change_hop_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.change_hop_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.change_hop_sec); }},
  {"min_piece_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.min_piece_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.min_piece_sec); }},
  {"change_snap_pause_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.change_snap_pause_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.change_snap_pause_sec); }},
  {"change_snap_db", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.change_snap_db = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.change_snap_db); }},
  {"embed_cache", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.embed_cache = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.embed_cache ? "true" : "false"; }},
  {"embed_cache_max", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->dia.embed_cache_max = static_cast<int32_t>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.dia.embed_cache_max); }},
  {"embed_backend", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.embed_backend = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.embed_backend; }},
  {"trunk_model", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.trunk_model = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.trunk_model; }},
  {"head_model", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.head_model = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.head_model; }},
  {"embed_trunk_share", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->dia.embed_trunk_share = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.embed_trunk_share ? "true" : "false"; }},
  {"absorb_backchannel", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->turns.absorb_backchannel = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.turns.absorb_backchannel); }},
  {"backchannel_seconds", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turns.backchannel_seconds = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turns.backchannel_seconds); }},
  {"max_gap_seconds", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turns.max_gap_seconds = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turns.max_gap_seconds); }},
  {"max_turn_seconds", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->turns.max_turn_seconds = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.turns.max_turn_seconds); }},
  {"diarization_backend", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->diarization_backend = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.diarization_backend; }},
  {"voiceprint_bundle", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_bundle = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.voiceprint_bundle; }},
  {"voiceprint_store", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_store = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.voiceprint_store; }},
  {"voiceprint_calibration", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_calibration = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.voiceprint_calibration; }},
  {"voiceprint_policy", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_policy = v; },
   [](const EngineOptionsNative& o) -> std::string { return o.voiceprint_policy; }},
  {"voiceprint_pin_identified", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_pin_identified = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.voiceprint_pin_identified); }},
  {"voiceprint_link_unverified", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_link_unverified = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.voiceprint_link_unverified); }},
  {"voiceprint_create_store", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->voiceprint_create_store = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.voiceprint_create_store); }},
  {"voiceprint_promote_min_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->voiceprint_promote_min_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.voiceprint_promote_min_sec); }},
  {"voiceprint_promote_every_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->voiceprint_promote_every_sec = static_cast<float>(num()); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.voiceprint_promote_every_sec); }},
  };
  return table;
}

const OptionSpec* FindOption(const std::string& key) {
  static const std::map<std::string, const OptionSpec*> index = [] {
    std::map<std::string, const OptionSpec*> m;
    for (const auto& spec : OptionTable()) m[spec.key] = &spec;
    return m;
  }();
  const auto it = index.find(key);
  return it == index.end() ? nullptr : it->second;
}

}  // namespace

bool IsRuntimeOption(const std::string& key) {
  const OptionSpec* spec = FindOption(key);
  return spec && spec->runtime;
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
    NumArg num;
    num.ok = ParseNumber(v, &num.value);
    const OptionSpec* spec = FindOption(k);
    if (!spec) {
      *unknown += k + " ";
      continue;
    }
    /* copy only when the value is not a number (rare): restored below if a
     * numeric key used it */
    std::unique_ptr<EngineOptionsNative> before;
    if (!num.ok) before = std::make_unique<EngineOptionsNative>(*o);
    spec->set(o, v, num);
    const bool bad_number = num.used_bad;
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
  auto num = [](double v) { return Fmt(v); };
  auto flag = [](bool b) { return Flag(b); };
  for (const auto& spec : OptionTable())
    if (spec.get) m[spec.key] = spec.get(o);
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
