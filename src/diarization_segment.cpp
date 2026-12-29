/**
 * @file diarization_segment.cpp
 * @brief Utterance labeling: change points, segmentation-3.0 pieces, LabelSegment.
 *        (split from diarization.cpp; python/sherpa_embed_asr/diarization/).
 */
#include "diarization_internal.hpp"

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

void OnlineSpeakerClusterer::Plan(const float* audio, int32_t n, int64_t stream_origin,
                                  std::vector<std::pair<int32_t, int32_t>>* spans,
                                  std::vector<std::vector<float>>* embs) const {
  const int32_t sr = opt_.sample_rate;
  const int32_t win = static_cast<int32_t>(opt_.change_window_sec * sr);
  const int32_t hop = std::max(1, static_cast<int32_t>(opt_.change_hop_sec * sr));
  const int32_t min_piece = static_cast<int32_t>(opt_.min_piece_sec * sr);
  const bool can_split = opt_.change_detection && n >= std::max(2 * min_piece, win + hop);
  spans->clear();
  embs->clear();
  if (!EmbeddingLoaded() || win <= 0 || !can_split) {
    spans->emplace_back(0, n);
    embs->push_back({});
    return;
  }
  std::vector<int32_t> starts;
  for (int32_t s = 0; s + win <= n; s += hop) starts.push_back(s);
  if (starts.back() + win < n) starts.push_back(n - win);
  std::set<int> needed;
  if (opt_.change_cut == "pause_only") {
    const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
    const std::vector<bool> snap_mask =
        PauseMask(audio, n, sr, opt_.change_snap_pause_sec, opt_.change_snap_db);
    std::vector<int> left, right;
    for (int32_t s : starts) {
      const int32_t b = s + win;
      if (b < min_piece || n - b < min_piece) continue;
      if (PauseCenter(snap_mask, b, hop / 2, frame) < 0) continue;
      ContextWindows(starts, b, win, &left, &right);
      needed.insert(left.begin(), left.end());
      needed.insert(right.begin(), right.end());
    }
  } else {
    for (int i = 0; i < static_cast<int>(starts.size()); ++i) needed.insert(i);
  }
  if (needed.empty()) {
    spans->emplace_back(0, n);
    embs->push_back({});
    return;
  }
  std::vector<std::vector<float>> w(starts.size());
  /* P2: shared-trunk path embeds every needed window in one trunk forward. */
  if (UseTrunk() && opt_.embed_trunk_share) {
    std::vector<int32_t> need_starts;
    need_starts.reserve(needed.size());
    std::vector<int> need_idx;
    need_idx.reserve(needed.size());
    for (int i : needed) {
      need_idx.push_back(i);
      need_starts.push_back(starts[static_cast<size_t>(i)]);
    }
    const auto batch =
        trunk_->emb.EmbedWindows(audio, n, need_starts, win);
    for (size_t k = 0; k < need_idx.size(); ++k) {
      const int i = need_idx[k];
      const int32_t s = need_starts[k];
      w[static_cast<size_t>(i)] = batch[k];
      /* B2: the crop of the first / last window sits at the trunk's edge
       * (receptive field cut off): embed those two on their own */
      if (opt_.share_edge_windows && (s == 0 || s + win >= n)) {
        w[static_cast<size_t>(i)] = Embed(audio + s, win);
        embed_cache_.CountCall();
        continue;
      }
      embed_cache_.CountCall();
      if (opt_.embed_cache && !batch[k].empty())
        embed_cache_.Put({stream_origin + s, win}, batch[k], opt_.embed_cache_max);
    }
  } else {
    for (int i : needed) {
      const int32_t s = starts[static_cast<size_t>(i)];
      w[static_cast<size_t>(i)] =
          EmbedCached(stream_origin + s, audio + s, win);
    }
  }
  const std::vector<int32_t> cuts = ChangePoints(audio, n, starts, win, w, min_piece);
  std::vector<int32_t> bounds{0};
  bounds.insert(bounds.end(), cuts.begin(), cuts.end());
  bounds.push_back(n);
  for (size_t i = 0; i + 1 < bounds.size(); ++i) {
    const int32_t a = bounds[i], b = bounds[i + 1];
    std::vector<int> inside;
    for (size_t j = 0; j < starts.size(); ++j)
      if (starts[j] >= a && starts[j] + win <= b) inside.push_back(static_cast<int>(j));
    spans->emplace_back(a, b);
    embs->push_back(WindowsMissing(w, inside) ? std::vector<float>() : MeanNormalized(w, inside));
  }
}

std::vector<int32_t> OnlineSpeakerClusterer::ChangePoints(
    const float* audio, int32_t n, const std::vector<int32_t>& starts, int32_t win,
    const std::vector<std::vector<float>>& w, int32_t min_piece) const {
  const int32_t sr = opt_.sample_rate;
  const std::vector<bool> paused = PauseMask(audio, n, sr, opt_.pause_min_sec, opt_.pause_db);
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t hop_c = static_cast<int32_t>(opt_.change_hop_sec * sr);
  std::vector<std::pair<float, int32_t>> cands;
  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t b = starts[i] + win;
    if (b < min_piece || n - b < min_piece) continue;
    std::vector<int> left, right;
    ContextWindows(starts, b, win, &left, &right);
    if (WindowsMissing(w, left) || WindowsMissing(w, right)) continue;
    const float sim = Dot(MeanNormalized(w, left), MeanNormalized(w, right));
    float bar = opt_.change_threshold;
    if (!paused.empty()) {
      const int32_t f0 = std::max(0, (b - hop_c / 2) / frame);
      const int32_t f1 = std::min(static_cast<int32_t>(paused.size()), (b + hop_c / 2) / frame + 1);
      for (int32_t f = f0; f < f1; ++f)
        if (paused[static_cast<size_t>(f)]) {
          bar = std::max(opt_.change_threshold, opt_.pause_change_threshold);
          break;
        }
    }
    if (sim < bar) cands.emplace_back(sim, b);
  }
  std::sort(cands.begin(), cands.end());
  std::vector<int32_t> cuts;
  for (const auto& c : cands) {
    bool ok = true;
    for (int32_t x : cuts)
      if (std::abs(c.second - x) < min_piece) ok = false;
    if (ok) cuts.push_back(c.second);
  }
  const int32_t hop = static_cast<int32_t>(opt_.change_hop_sec * sr);
  const std::string& mode = opt_.change_cut;
  const bool use_pause = mode == "pause" || mode == "pause_only";
  const std::vector<bool> snap_mask =
      use_pause ? PauseMask(audio, n, sr, opt_.change_snap_pause_sec, opt_.change_snap_db) : std::vector<bool>();
  std::vector<int32_t> snapped;
  for (int32_t c : cuts) {
    const int32_t p = PauseCenter(snap_mask, c, hop / 2, frame);
    if (p >= 0)
      snapped.push_back(p);
    else if (mode != "pause_only")
      snapped.push_back(Quietest(audio, n, c, hop / 2, static_cast<int32_t>(0.02 * sr)));
  }
  std::sort(snapped.begin(), snapped.end());
  std::vector<int32_t> out;
  int32_t prev = 0;
  for (int32_t c : snapped) {
    if (c - prev >= min_piece / 2 && n - c >= min_piece / 2) {
      out.push_back(c);
      prev = c;
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
std::vector<int32_t> OnlineSpeakerClusterer::SpeakerChanges(const float* audio, int32_t n, int32_t min_piece) const {
  std::vector<int32_t> out;
  if (!segmenter_.Loaded() || n < 2 * min_piece) return out;
  const std::vector<int32_t> cls = segmenter_.Frames(audio, n);
  int32_t cur = -1, last_f = -1;
  std::vector<int32_t> raw;
  for (int32_t f = 0; f < static_cast<int32_t>(cls.size()); ++f) {
    const int32_t s = PowersetSingle(cls[static_cast<size_t>(f)]);
    if (s < 0) continue;
    if (cur >= 0 && s != cur) raw.push_back(((last_f + f) / 2) * kSegFrameShift + kSegFrameSize / 2);
    cur = s;
    last_f = f;
  }
  const int32_t fr = static_cast<int32_t>(0.02 * opt_.sample_rate);
  int32_t prev = 0;
  for (int32_t c : raw) {
    c = Quietest(audio, n, c, static_cast<int32_t>(0.15 * opt_.sample_rate), fr);
    if (c - prev >= min_piece && n - c >= min_piece) {
      out.push_back(c);
      prev = c;
    }
  }
  return out;
}

std::string OnlineSpeakerClusterer::Partner(const std::vector<float>& emb,
                                            const std::string& primary) const {
  if (emb.empty() || prototypes_.empty()) return {};
  std::vector<float> e = emb;
  L2Normalize(&e);
  const std::vector<float> sims = Similarities(e);
  std::string best;
  float best_sim = -1.f;
  for (size_t i = 0; i < prototypes_.size(); ++i) {
    if (prototypes_[i].spk_id == primary || !AnyNonZero(prototypes_[i].centroid)) continue;
    if (sims[i] > best_sim) {
      best = prototypes_[i].spk_id;
      best_sim = sims[i];
    }
  }
  return best;
}

std::vector<SpeakerPiece> OnlineSpeakerClusterer::ApplySegmentation(
    const float* audio, int32_t n, double t0, int64_t stream_origin,
    std::vector<SpeakerPiece> pieces) {
  const int32_t sr = opt_.sample_rate;
  const std::vector<int32_t> cls = segmenter_.Frames(audio, n);
  const int32_t nf = static_cast<int32_t>(cls.size());
  std::vector<int32_t> f_lo(static_cast<size_t>(nf)), f_hi(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    const int32_t c = f * kSegFrameShift + kSegFrameSize / 2;
    f_lo[static_cast<size_t>(f)] = std::clamp(c - kSegFrameShift / 2, 0, n);
    f_hi[static_cast<size_t>(f)] = std::clamp(f_lo[static_cast<size_t>(f)] + kSegFrameShift, 0, n);
  }
  std::vector<SpeakerPiece> out;
  for (SpeakerPiece piece : pieces) {
    std::vector<int32_t> idx;
    for (int32_t f = 0; f < nf; ++f)
      if (f_lo[static_cast<size_t>(f)] >= piece.start && f_hi[static_cast<size_t>(f)] <= piece.end) idx.push_back(f);
    if (idx.empty()) {
      out.push_back(piece);
      continue;
    }
    int excl[3] = {0, 0, 0};
    for (int32_t f : idx) {
      const int32_t s = PowersetSingle(cls[static_cast<size_t>(f)]);
      if (s >= 0) ++excl[s];
    }
    int dom = -1;
    if (excl[0] || excl[1] || excl[2]) dom = static_cast<int>(std::max_element(excl, excl + 3) - excl);
    if (opt_.seg_overlap && dom >= 0) {
      const int32_t min_frames = std::max(1, static_cast<int32_t>(opt_.seg_min_overlap_sec * sr / kSegFrameShift));
      std::vector<bool> two;
      for (int32_t f : idx) {
        const int32_t c = cls[static_cast<size_t>(f)];
        two.push_back(PowersetSize(c) == 2 && PowersetHas(c, dom));
      }
      for (const auto& run : Runs(two, idx, min_frames)) {
        const int32_t a = run.first, b = run.second;
        std::set<int> others;
        for (int32_t f = a; f < b; ++f)
          for (int s = 0; s < 3; ++s)
            if (s != dom && PowersetHas(cls[static_cast<size_t>(f)], s)) others.insert(s);
        std::vector<float> emb;
        if (!others.empty()) {
          const int pl = *others.begin();
          std::vector<float> clip;
          size_t cnt = 0;
          for (int32_t f = 0; f < nf; ++f)
            if (PowersetSingle(cls[static_cast<size_t>(f)]) == pl) ++cnt;
          if (static_cast<int64_t>(cnt) * kSegFrameShift >= static_cast<int64_t>(0.4 * sr)) {
            for (int32_t f = 0; f < nf; ++f)
              if (PowersetSingle(cls[static_cast<size_t>(f)]) == pl)
                clip.insert(clip.end(), audio + f_lo[static_cast<size_t>(f)], audio + f_hi[static_cast<size_t>(f)]);
            /* Clip is reassembled frames — not a contiguous ring span. */
            emb = Embed(clip.data(), static_cast<int32_t>(clip.size()));
          }
        }
        const int32_t lo = f_lo[static_cast<size_t>(a)], hi = f_hi[static_cast<size_t>(b - 1)];
        if (emb.empty())
          emb = EmbedCached(stream_origin + lo, audio + lo, hi - lo);
        piece.overlaps.push_back({lo, hi, Partner(emb, piece.speaker)});
      }
    }
    if (!(opt_.seg_aizuchi && dom >= 0)) {
      out.push_back(piece);
      continue;
    }
    /* aizuchi: short exclusive runs of another local speaker */
    const int32_t min_frames = std::max(1, static_cast<int32_t>(opt_.seg_min_aizuchi_sec * sr / kSegFrameShift));
    std::vector<bool> other;
    for (int32_t f : idx) {
      const int32_t s = PowersetSingle(cls[static_cast<size_t>(f)]);
      other.push_back(s >= 0 && s != dom);
    }
    const auto runs = Runs(other, idx, min_frames);
    if (runs.empty()) {
      out.push_back(piece);
      continue;
    }
    std::vector<SpeakerPiece> sub;
    int32_t cursor = piece.start;
    const int pi = IndexOf(piece.speaker);
    const int32_t frag = static_cast<int32_t>(0.2 * sr);
    for (const auto& run : runs) {
      int32_t lo = f_lo[static_cast<size_t>(run.first)], hi = f_hi[static_cast<size_t>(run.second - 1)];
      if (lo - cursor < frag) lo = cursor;
      if (piece.end - hi < frag) hi = piece.end;
      if (hi - lo > static_cast<int32_t>(opt_.min_piece_sec * sr) * 2) continue;
      std::vector<float> emb =
          EmbedCached(stream_origin + lo, audio + lo, hi - lo);
      std::vector<float> sims;
      if (!emb.empty()) {
        std::vector<float> e = emb;
        L2Normalize(&e);
        sims = Similarities(e);
      }
      const std::string spk = Partner(emb, piece.speaker);
      if (spk.empty() || pi < 0) continue;
      const int si = IndexOf(spk);
      if (!sims.empty() && sims[static_cast<size_t>(si)] <= sims[static_cast<size_t>(pi)]) continue;
      if (lo > cursor) {
        SpeakerPiece head = piece;
        head.start = cursor;
        head.end = lo;
        head.overlaps = ClipOv(piece.overlaps, cursor, lo);
        sub.push_back(head);
      }
      SpeakerPiece a;
      a.start = lo;
      a.end = hi;
      a.speaker = spk;
      sub.push_back(a);
      TouchProto(si, t0 + static_cast<double>(hi) / sr);
      cursor = hi;
    }
    if (sub.empty()) {
      out.push_back(piece);
      continue;
    }
    if (cursor < piece.end) {
      SpeakerPiece tail = piece;
      tail.start = cursor;
      tail.overlaps = ClipOv(piece.overlaps, cursor, piece.end);
      sub.push_back(tail);
    }
    if (pi >= 0) TouchProto(pi, t0 + static_cast<double>(piece.end) / sr);
    out.insert(out.end(), sub.begin(), sub.end());
  }
  return out;
}

std::vector<SpeakerPiece> OnlineSpeakerClusterer::LabelSegment(const float* audio,
                                                               int32_t n, double t0,
                                                               int64_t cache_origin) {
  std::vector<SpeakerPiece> out;
  created_.clear();
  if (!audio || n <= 0) return out;
  const int32_t sr = opt_.sample_rate;
  const int64_t origin = cache_origin >= 0 ? cache_origin : static_cast<int64_t>(std::llround(t0 * sr));
  PruneEmbedCache(origin);
  std::vector<std::pair<int32_t, int32_t>> spans;
  std::vector<std::vector<float>> embs;
  Plan(audio, n, origin, &spans, &embs);
  for (size_t k = 0; k < spans.size(); ++k) {
    const int32_t a = spans[k].first, b = spans[k].second;
    std::vector<float> emb = embs[k];
    if (emb.empty()) emb = EmbedCached(origin + a, audio + a, b - a);
    SpeakerPiece p;
    p.start = a;
    p.end = b;
    p.speaker = AssignEmbedding(emb, t0 + static_cast<double>(a) / sr,
                                t0 + static_cast<double>(b) / sr, k == 0);
    const size_t before = history_.size();
    Record(emb, t0 + static_cast<double>(a) / sr, t0 + static_cast<double>(b) / sr, p.speaker);
    if (deferred_ && history_.size() > before) {
      /* shown from the user's answers only: a person or "?" (S2) */
      HistoryItem& h = history_.back();
      h.cluster = h.spk;
      h.spk = h.current = DeferredDecide(BuildDeferred(), h);
      p.speaker = h.spk;
    }
    out.push_back(p);
  }
  /* merge adjacent same-speaker pieces */
  std::vector<SpeakerPiece> merged;
  for (auto& p : out) {
    if (!merged.empty() && merged.back().speaker == p.speaker && merged.back().end == p.start) {
      merged.back().end = p.end;
      merged.back().overlaps.insert(merged.back().overlaps.end(), p.overlaps.begin(), p.overlaps.end());
    } else {
      merged.push_back(p);
    }
  }
  /* E4 micro: skip when overlap and aizuchi are both off.
   * P4: also skip when Plan found no speaker-change cut (single span). */
  const bool want_seg =
      segmenter_.Loaded() && n >= static_cast<int32_t>(0.5 * sr) &&
      (opt_.seg_overlap || opt_.seg_aizuchi);
  const bool skip_no_change = opt_.seg_skip_no_change && spans.size() <= 1;
  if (want_seg && !skip_no_change) {
    ++seg_calls_;
    merged = ApplySegmentation(audio, n, t0, origin, std::move(merged));
  } else if (want_seg && skip_no_change) {
    ++seg_skips_;
  }
  if (opt_.trim_silence_db > 0) TrimPieces(audio, n, sr, &merged, opt_.trim_silence_db);
  return merged;
}

void TrimPieces(const float* audio, int32_t n, int32_t sr, std::vector<SpeakerPiece>* pieces,
                float rel_db) {
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t nf = n / frame;
  if (nf < 3) return;
  std::vector<double> db(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    db[static_cast<size_t>(f)] = 20.0 * std::log10(std::sqrt(s / frame + 1e-12));
  }
  const double floor_db = Percentile(db, 90.0) - rel_db;
  const int32_t margin = static_cast<int32_t>(0.05 * sr);
  for (SpeakerPiece& p : *pieces) {
    const int32_t f0 = p.start / frame;
    const int32_t f1 = std::min(nf, (p.end + frame - 1) / frame);
    int first = -1, last = -1;
    for (int32_t f = f0; f < f1; ++f)
      if (db[static_cast<size_t>(f)] > floor_db) {
        if (first < 0) first = f;
        last = f;
      }
    if (first < 0) {
      p.speech_start = p.start;
      p.speech_end = p.end;
      continue;
    }
    int32_t s0 = std::max(p.start, first * frame - margin);
    int32_t s1 = std::min(p.end, (last + 1) * frame + margin);
    if (s1 <= s0) {
      s0 = p.start;
      s1 = p.end;
    }
    p.speech_start = s0;
    p.speech_end = s1;
  }
}

}  // namespace sherpa_embed_asr
