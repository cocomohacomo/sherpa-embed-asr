/**
 * @file diarization_relabel.cpp
 * @brief Session relabeling: history, offline re-clustering, live relabel.
 *        (split from diarization.cpp; python/sherpa_embed_asr/diarization/).
 */
#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include "diarization_internal.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

namespace {
/* Relabel clusters micro clusters with an m x m matrix of doubles (8 m^2
 * bytes, per clustering run): m is capped so a long session cannot ask for
 * gigabytes (20000 items, one micro each: ~3 GB). Past the cap a long piece
 * joins its nearest micro cluster even below relabel_micro_threshold; up to
 * the cap (~2 h of 2.5 s pieces in the worst case, one micro a piece) the
 * result is unchanged. 3072: <= 72 MB a matrix. */
constexpr size_t kRelabelMaxMicro = 3072;
}  // namespace

void OnlineSpeakerClusterer::Record(const std::vector<float>& emb, double t0, double t1,
                                    const std::string& spk) {
  if (emb.empty() || static_cast<int32_t>(history_.size()) >= opt_.relabel_max_items) return;
  /* python: l2(float32) then float64 */
  std::vector<float> ef = emb;
  L2Normalize(&ef);
  std::vector<double> e(ef.begin(), ef.end());
  int32_t micro = -1;
  if (t1 - t0 >= opt_.relabel_min_sec) {
    double best = -2.0;
    int32_t best_k = -1;
    for (size_t k = 0; k < micro_.size(); ++k) {
      double nn = 0.0, d = 0.0;
      for (size_t i = 0; i < e.size(); ++i) {
        nn += micro_[k][i] * micro_[k][i];
        d += e[i] * micro_[k][i];
      }
      const double v = d / std::sqrt(nn);
      if (v > best) {
        best = v;
        best_k = static_cast<int32_t>(k);
      }
    }
    if (best_k >= 0 && (best >= opt_.relabel_micro_threshold || micro_.size() >= kRelabelMaxMicro)) {
      if (best < opt_.relabel_micro_threshold) ++record_forced_; /* the cap, not the voice, decided */
      for (size_t i = 0; i < e.size(); ++i) micro_[static_cast<size_t>(best_k)][i] += e[i];
      micro = best_k;
    } else {
      micro_.push_back(e);
      micro = static_cast<int32_t>(micro_.size()) - 1;
    }
  }
  if (micro >= 0) {
    const double w = std::max(1e-3, t1 - t0);
    if (mu_sum_.size() != e.size()) {
      mu_sum_.assign(e.size(), 0.0);
      mu_w_ = 0.0;
      mu_n_ = 0;
    }
    for (size_t i = 0; i < e.size(); ++i) mu_sum_[i] += w * e[i];
    mu_w_ += w;
    ++mu_n_;
  }
  history_.push_back({t0, t1, std::move(e), spk, micro, spk, spk});
}

namespace {
/* python RELABEL_K_MIN_SEC / RELABEL_K_SHARE */
constexpr double kRelabelKMinSec = 3.0;
constexpr double kRelabelKShare = 0.02;
}  // namespace

std::vector<RelabelSegment> OnlineSpeakerClusterer::Relabel(int32_t num_speakers, bool live) {
  std::vector<RelabelSegment> rows = RelabelAuto(num_speakers, live);
  ApplyUserEdits(&rows);
  return rows;
}

namespace {
/* a += b, sized on first use */
void AddTo(std::vector<double>* a, const std::vector<double>& b) {
  if (a->empty()) a->assign(b.size(), 0.0);
  for (size_t d = 0; d < b.size() && d < a->size(); ++d) (*a)[d] += b[d];
}

double Cosine(const std::vector<double>& a, const std::vector<double>& b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t d = 0; d < a.size() && d < b.size(); ++d) {
    ab += a[d] * b[d];
    aa += a[d] * a[d];
    bb += b[d] * b[d];
  }
  return ab / (std::sqrt(aa) * std::sqrt(bb) + 1e-12);
}
}  // namespace

/* Clusters whose voices as recorded are plainly the same become one, closest
 * first (python _merge_same_voice). Centring compares voices with the
 * session's mean voice: with one speaker that mean is the speaker, and what
 * is left (mood, distance) would split them. */
void OnlineSpeakerClusterer::MergeSameVoice(const std::vector<std::vector<size_t>>& groups, std::vector<size_t>* alive,
                                            std::vector<std::vector<size_t>>* members) const {
  std::vector<std::vector<double>> voice; /* parallel to *alive */
  for (size_t a : *alive) {
    voice.emplace_back();
    for (size_t g : (*members)[a])
      for (size_t i : groups[g]) AddTo(&voice.back(), history_[i].emb);
  }
  const size_t n = alive->size();
  std::vector<std::vector<double>> sim(n, std::vector<double>(n, -9.0)); /* x < y */
  for (size_t x = 0; x < n; ++x)
    for (size_t y = x + 1; y < n; ++y) sim[x][y] = Cosine(voice[x], voice[y]);
  while (alive->size() > 1) {
    double best = -9.0;
    size_t bx = 0, by = 0;
    for (size_t x = 0; x < alive->size(); ++x)
      for (size_t y = x + 1; y < alive->size(); ++y)
        if (sim[x][y] > best) {
          best = sim[x][y];
          bx = x;
          by = y;
        }
    if (best < opt_.relabel_raw_merge) break;
    AddTo(&voice[bx], voice[by]);
    auto& into = (*members)[(*alive)[bx]];
    auto& from = (*members)[(*alive)[by]];
    into.insert(into.end(), from.begin(), from.end());
    from.clear();
    const auto at = static_cast<std::ptrdiff_t>(by);
    alive->erase(alive->begin() + at);
    voice.erase(voice.begin() + at);
    sim.erase(sim.begin() + at);
    for (auto& r : sim) r.erase(r.begin() + at);
    for (size_t o = 0; o < alive->size(); ++o)
      if (o != bx) sim[std::min(o, bx)][std::max(o, bx)] = Cosine(voice[o], voice[bx]);
  }
}

/* Sum of each cluster's long pieces as recorded, not centred (python _cluster_voices); empty = none. */
std::vector<std::vector<double>> OnlineSpeakerClusterer::ClusterVoices(const std::vector<int32_t>& assign,
                                                                       size_t n_cl) const {
  std::vector<std::vector<double>> voice(n_cl);
  for (size_t i = 0; i < history_.size(); ++i)
    if (history_[i].micro >= 0) AddTo(&voice[static_cast<size_t>(assign[i])], history_[i].emb);
  return voice;
}

/* Clusters too small for a new speaker by relabel_min_cluster_sec alone are
 * one all the same with a few seconds of a voice unlike every known cluster's
 * (python _relabel_distinct): a short meeting could otherwise never get back
 * a speaker the live labels had merged. */
void OnlineSpeakerClusterer::AddDistinctVoices(const std::vector<int32_t>& assign, const std::vector<double>& total,
                                               std::vector<char>* known) const {
  const std::vector<std::vector<double>> voice = ClusterVoices(assign, total.size());
  for (size_t c = 0; c < total.size(); ++c) {
    if ((*known)[c] || voice[c].empty() || total[c] < kRelabelKMinSec) continue;
    bool distinct = true;
    for (size_t o = 0; o < total.size() && distinct; ++o)
      if ((*known)[o] && !voice[o].empty())
        distinct = voice[o].size() == voice[c].size() && Cosine(voice[c], voice[o]) < opt_.relabel_new_similarity;
    if (distinct) (*known)[c] = 1;
  }
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::RelabelAuto(int32_t num_speakers, bool live) {
  size_t k = num_speakers > 0 ? static_cast<size_t>(num_speakers) : 0;
  std::vector<RelabelSegment> out;
  if (history_.empty()) return out;
  /* groups follow micro order (micro clusters are never empty) */
  const size_t m = micro_.size();
  std::vector<std::vector<size_t>> groups(m);
  for (size_t i = 0; i < history_.size(); ++i)
    if (history_[i].micro >= 0) groups[static_cast<size_t>(history_[i].micro)].push_back(i);
  if (m == 0) {
    for (const auto& h : history_) out.push_back({h.t0, h.t1, h.spk, h.current});
    return out;
  }
  auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
  };
  const size_t dim0 = history_[groups[0][0]].emb.size();
  /* per-piece vectors: as recorded, or session-centred (python
   * _relabel_vectors); centring needs one embedding dimension. */
  bool center = opt_.relabel_center;
  for (const auto& h : history_)
    if (h.emb.size() != dim0) center = false;
  /* centred: new vectors; else the recorded embeddings themselves (not a
   * copy of the whole history) */
  std::vector<std::vector<double>> centred;
  std::vector<const std::vector<double>*> vec_of(history_.size());
  if (center) {
    centred.reserve(history_.size());
    std::vector<double> mu(dim0, 0.0);
    double wsum = 0.0;
    for (const auto& h : history_) {
      if (h.micro < 0) continue;
      const double w = std::max(1e-3, h.t1 - h.t0);
      for (size_t d = 0; d < dim0; ++d) mu[d] += w * h.emb[d];
      wsum += w;
    }
    for (double& x : mu) x /= wsum;
    for (const auto& h : history_) {
      std::vector<double> v(dim0);
      double nn = 0.0;
      for (size_t d = 0; d < dim0; ++d) {
        v[d] = h.emb[d] - mu[d];
        nn += v[d] * v[d];
      }
      nn = std::sqrt(nn) + 1e-12;
      for (double& x : v) x /= nn;
      centred.push_back(std::move(v));
    }
    for (size_t i = 0; i < history_.size(); ++i) vec_of[i] = &centred[i];
  } else {
    for (size_t i = 0; i < history_.size(); ++i) vec_of[i] = &history_[i].emb;
  }
  auto vec = [&](size_t i) -> const std::vector<double>& { return *vec_of[i]; };
  /* a micro-cluster set: each long piece's micro cluster, the members, and
   * the sums the average linkage works on (python: M @ M.T) — centred
   * vectors when centring, else the raw (unit) embeddings */
  struct MicroSet {
    std::vector<int32_t> of;
    size_t m = 0;
    std::vector<std::vector<size_t>> groups;
    std::vector<std::vector<double>> M;
  };
  auto make_set = [&](std::vector<int32_t> of, size_t mm) {
    MicroSet ms;
    ms.of = std::move(of);
    ms.m = mm;
    ms.groups.assign(mm, {});
    for (size_t i = 0; i < history_.size(); ++i)
      if (ms.of[i] >= 0) ms.groups[static_cast<size_t>(ms.of[i])].push_back(i);
    ms.M.assign(mm, std::vector<double>(dim0, 0.0));
    for (size_t g = 0; g < mm; ++g)
      for (size_t i : ms.groups[g])
        for (size_t d = 0; d < dim0; ++d) ms.M[g][d] += center ? vec(i)[d] : history_[i].emb[d];
    return ms;
  };
  /* the micro clusters as Record makes them, at another threshold (same
   * pieces, same order, raw cosine to the running sums) */
  auto micro_at = [&](double thr, size_t* mm) {
    std::vector<int32_t> of(history_.size(), -1);
    std::vector<std::vector<double>> sums;
    std::vector<double> norm; /* sqrt(sums[q] . sums[q]), recomputed (same order) when sums[q] grows */
    auto renorm = [&](size_t q) {
      double nn = 0.0;
      for (size_t x = 0; x < sums[q].size(); ++x) nn += sums[q][x] * sums[q][x];
      norm[q] = std::sqrt(nn);
    };
    for (size_t i = 0; i < history_.size(); ++i) {
      const auto& h = history_[i];
      if (h.micro < 0) continue; /* short (or not recorded as long): not a micro member */
      double best = -2.0;
      int32_t bk = -1;
      for (size_t q = 0; q < sums.size(); ++q) {
        double d = 0.0;
        for (size_t x = 0; x < h.emb.size(); ++x) d += h.emb[x] * sums[q][x];
        const double v = d / norm[q];
        if (v > best) {
          best = v;
          bk = static_cast<int32_t>(q);
        }
      }
      if (bk >= 0 && (best >= thr || sums.size() >= kRelabelMaxMicro)) {
        if (best < thr) ++consensus_forced_; /* the cap, not the voice, decided */
        for (size_t x = 0; x < h.emb.size(); ++x) sums[static_cast<size_t>(bk)][x] += h.emb[x];
        renorm(static_cast<size_t>(bk));
        of[i] = bk;
      } else {
        sums.push_back(h.emb);
        norm.push_back(0.0);
        renorm(sums.size() - 1);
        of[i] = static_cast<int32_t>(sums.size()) - 1;
      }
    }
    *mm = sums.size();
    return of;
  };
  std::vector<int32_t> base_of(history_.size());
  for (size_t i = 0; i < history_.size(); ++i) base_of[i] = history_[i].micro;
  const MicroSet base = make_set(base_of, m);
  const double base_thr = center ? opt_.relabel_center_threshold : opt_.relabel_threshold;
  /* B[a][b] = M_a . M_b: depends on the micro set only, not on the merge
   * threshold, so the consensus runs fill it once per micro set and copy it
   * (a copy is m^2, a fill m^2 * dim) */
  auto fill_b = [&](const MicroSet& ms) {
    const size_t m = ms.m;
    std::vector<std::vector<double>> B(m, std::vector<double>(m, 0.0));
    for (size_t a = 0; a < m; ++a) /* symmetric: the same products in the same order */
      for (size_t b = a; b < m; ++b) B[a][b] = B[b][a] = dot(ms.M[a], ms.M[b]);
    return B;
  };
  auto cluster = [&](const MicroSet& ms, const double merge_thr, const size_t k,
                     std::vector<int32_t>* assign_out, const std::vector<std::vector<double>>* b0) -> size_t {
    const size_t m = ms.m;
    const auto& groups = ms.groups;
    std::vector<std::vector<double>> B = b0 ? *b0 : fill_b(ms);
    std::vector<double> sizes(m);
    for (size_t a = 0; a < m; ++a) sizes[a] = static_cast<double>(groups[a].size());
    std::vector<size_t> alive(m);
    for (size_t a = 0; a < m; ++a) alive[a] = a;
    std::vector<std::vector<size_t>> members(m);
    for (size_t a = 0; a < m; ++a) members[a] = {a};
    /* python _relabel_merge_k: with a speaker count, merge (no threshold)
     * until no more than k clusters are big; small ones follow. */
    std::vector<double> cdur(m, 0.0);
    double big_sec = 0.0;
    if (k > 0) {
      double total = 0.0;
      for (size_t g = 0; g < m; ++g) {
        for (size_t i : groups[g]) cdur[g] += history_[i].t1 - history_[i].t0;
        total += cdur[g];
      }
      big_sec = std::max(kRelabelKMinSec, kRelabelKShare * total);
    }
    auto n_big = [&]() {
      size_t n = 0;
      for (size_t a : alive) n += cdur[a] >= big_sec ? 1 : 0;
      return n;
    };
    /* Average linkage. Each row a keeps its best partner b > a (first max,
     * as the full scan found it); a merge recomputes only the rows it
     * touched, so the pair chosen (ties included) is the full scan's and the
     * cost is O(m^2) a merge at worst, not O(m^2) every merge always
     * (O(m^3): ~4 s at 2 h of pieces, every live_relabel_sec). */
    constexpr size_t kNone = static_cast<size_t>(-1);
    std::vector<char> is_alive(m, 1);
    std::vector<size_t> rb(m, kNone);
    std::vector<double> rv(m, -9.0);
    auto val = [&](size_t a, size_t b) { return B[a][b] / (sizes[a] * sizes[b]); };
    auto row = [&](size_t a) {
      rb[a] = kNone;
      rv[a] = -9.0;
      for (size_t b = a + 1; b < m; ++b) {
        if (!is_alive[b]) continue;
        const double v = val(a, b);
        if (v > rv[a]) {
          rv[a] = v;
          rb[a] = b;
        }
      }
    };
    for (size_t a = 0; a < m; ++a) row(a);
    while (k > 0 ? (alive.size() > k && n_big() > k) : alive.size() > 1) {
      double best = -9.0;
      size_t ba = 0, bb = 0;
      for (size_t a : alive) /* alive is ascending: the full scan's order */
        if (rb[a] != kNone && rv[a] > best) {
          best = rv[a];
          ba = a;
          bb = rb[a];
        }
      if (k == 0 && best < merge_thr) break;
      for (size_t q = 0; q < m; ++q) B[ba][q] += B[bb][q];
      for (size_t q = 0; q < m; ++q) B[q][ba] += B[q][bb];
      sizes[ba] += sizes[bb];
      cdur[ba] += cdur[bb];
      members[ba].insert(members[ba].end(), members[bb].begin(), members[bb].end());
      members[bb].clear();
      alive.erase(std::find(alive.begin(), alive.end(), bb));
      is_alive[bb] = 0;
      rb[bb] = kNone;
      for (size_t a : alive) {
        if (a == ba || rb[a] == ba || rb[a] == bb) {
          row(a); /* its best changed or is gone */
        } else if (a < ba) {
          const double v = val(a, ba); /* only (a, ba) changed in this row */
          if (v > rv[a] || (v == rv[a] && ba < rb[a])) {
            rv[a] = v;
            rb[a] = ba;
          }
        }
      }
    }
    if (k == 0 && center && opt_.relabel_raw_merge > 0.f) MergeSameVoice(groups, &alive, &members);
    std::vector<int32_t> cluster_of(m, 0);
    if (k > 0) {
      /* the k largest clusters keep a slot; the others join the most similar */
      std::vector<size_t> keep = alive;
      std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) {
        if (cdur[a] != cdur[b]) return cdur[a] > cdur[b];
        return a < b;
      });
      keep.resize(std::min(keep.size(), std::max<size_t>(1, k)));
      std::sort(keep.begin(), keep.end());
      for (size_t c = 0; c < keep.size(); ++c)
        for (size_t g : members[keep[c]]) cluster_of[g] = static_cast<int32_t>(c);
      for (size_t a : alive) {
        if (std::find(keep.begin(), keep.end(), a) != keep.end()) continue;
        int32_t bc = 0;
        double bv = -9.0;
        for (size_t c = 0; c < keep.size(); ++c) {
          const double v = B[a][keep[c]] / (sizes[a] * sizes[keep[c]]);
          if (v > bv) {
            bv = v;
            bc = static_cast<int32_t>(c);
          }
        }
        for (size_t g : members[a]) cluster_of[g] = bc;
      }
      alive = keep;
    } else {
      for (size_t c = 0; c < alive.size(); ++c)
        for (size_t g : members[alive[c]]) cluster_of[g] = static_cast<int32_t>(c);
    }
    const size_t n_cl = alive.size();
    const size_t dim = history_[groups[0][0]].emb.size();
    std::vector<std::vector<double>> cent(n_cl, std::vector<double>(dim, 0.0));
    for (size_t g = 0; g < m; ++g)
      for (size_t i : groups[g])
        for (size_t d = 0; d < dim; ++d) cent[static_cast<size_t>(cluster_of[g])][d] += vec(i)[d];
    for (auto& c : cent) {
      double nn = 0.0;
      for (double x : c) nn += x * x;
      nn = std::sqrt(nn) + 1e-12;
      for (double& x : c) x /= nn;
    }
    /* short pieces follow where their live id went (by long-piece speech) */
    std::vector<std::pair<std::string, std::vector<double>>> follow;
    for (const auto& h : history_) {
      const int32_t hm = ms.of[static_cast<size_t>(&h - history_.data())];
      if (hm < 0) continue;
      const int32_t c = cluster_of[static_cast<size_t>(hm)];
      auto it = std::find_if(follow.begin(), follow.end(), [&](const auto& f) { return f.first == h.current; });
      if (it == follow.end()) {
        follow.push_back({h.current, std::vector<double>(n_cl, 0.0)});
        it = follow.end() - 1;
      }
      it->second[static_cast<size_t>(c)] += h.t1 - h.t0;
    }
    auto target_of = [&](const std::string& spk) -> int32_t {
      for (const auto& f : follow) {
        if (f.first != spk) continue;
        int32_t best = -1;
        double bv = -1.0;
        for (size_t c = 0; c < f.second.size(); ++c)
          if (f.second[c] > 0.0 && f.second[c] > bv) {
            bv = f.second[c];
            best = static_cast<int32_t>(c);
          }
        return best;
      }
      return -1;
    };
    std::vector<int32_t> assign(history_.size());
    for (size_t i = 0; i < history_.size(); ++i) {
      const auto& h = history_[i];
      const int32_t hm = ms.of[i];
      const int32_t tgt = (hm < 0 && opt_.relabel_short_follow) ? target_of(h.current) : -1;
      if (hm >= 0) {
        assign[i] = cluster_of[static_cast<size_t>(hm)];
      } else if (tgt >= 0) {
        assign[i] = tgt;
      } else {
        int32_t bi = 0;
        double bv = -1e300;
        for (size_t c = 0; c < n_cl; ++c) {
          const double v = vec(i).size() == dim ? dot(cent[c], vec(i)) : -1e300;
          if (v > bv) {
            bv = v;
            bi = static_cast<int32_t>(c);
          }
        }
        assign[i] = bi;
      }
    }
    /* python relabel_absorb_share: small clusters go to the nearest large one */
    if (opt_.relabel_absorb_share > 0 && k == 0 && !live) { /* final pass only */
      std::vector<double> size(n_cl, 0.0);
      for (size_t i = 0; i < history_.size(); ++i) size[static_cast<size_t>(assign[i])] += history_[i].t1 - history_[i].t0;
      double all = 0.0;
      for (double v : size) all += v;
      const double floor_sec = opt_.relabel_absorb_share * all;
      std::vector<size_t> major;
      for (size_t c = 0; c < n_cl; ++c)
        if (size[c] >= floor_sec) major.push_back(c);
      if (opt_.relabel_alike_share > opt_.relabel_absorb_share) {
        /* a smaller cluster that sounds like a large one is that person in another mood */
        const std::vector<std::vector<double>> voice = ClusterVoices(assign, n_cl);
        const double large_sec = opt_.relabel_alike_share * all;
        const std::vector<size_t> all_major = major;
        major.erase(std::remove_if(major.begin(), major.end(), [&](size_t c) {
          if (size[c] >= large_sec || voice[c].empty()) return false;
          return std::any_of(all_major.begin(), all_major.end(), [&](size_t o) {
            return size[o] >= large_sec && voice[o].size() == voice[c].size() &&
                   Cosine(voice[c], voice[o]) >= opt_.relabel_alike_similarity;
          });
        }), major.end());
      }
      if (!major.empty()) {
        std::vector<int32_t> into(n_cl);
        for (size_t c = 0; c < n_cl; ++c) {
          if (std::find(major.begin(), major.end(), c) != major.end()) {
            into[c] = static_cast<int32_t>(c);
            continue;
          }
          size_t best = major[0];
          double bv = -1e300;
          for (size_t mj : major) {
            const double v = dot(cent[c], cent[mj]);
            if (v > bv || (v == bv && mj < best)) { /* python max(key=(sim, -m)) */
              bv = v;
              best = mj;
            }
          }
          into[c] = static_cast<int32_t>(best);
        }
        for (auto& a : assign) a = into[static_cast<size_t>(a)];
      }
    }
    *assign_out = std::move(assign);
    return n_cl;
  };
  /* python _relabel_names: label per history item; commit = false counts
   * only (placeholders for new clusters, no id used up) */
  auto label_all = [&](const std::vector<int32_t>& assign, const size_t n_cl, const size_t k,
                       const bool commit) -> std::vector<std::string> {
    /* cluster -> id: keep the online id sharing the most speech (one-to-one) */
    std::vector<std::pair<std::pair<int32_t, std::string>, double>> share;
    for (size_t i = 0; i < history_.size(); ++i) {
      const std::pair<int32_t, std::string> key{assign[i], history_[i].current};
      auto it = std::find_if(share.begin(), share.end(), [&](const auto& s) { return s.first == key; });
      if (it == share.end()) share.push_back({key, history_[i].t1 - history_[i].t0});
      else it->second += history_[i].t1 - history_[i].t0;
    }
    std::sort(share.begin(), share.end(), [](const auto& a, const auto& b) {
      if (a.second != b.second) return a.second > b.second;
      if (a.first.first != b.first.first) return a.first.first < b.first.first;
      return a.first.second < b.first.second;
    });
    std::vector<std::string> names(n_cl);
    std::vector<std::string> used;
    for (const auto& s : share) {
      const size_t c = static_cast<size_t>(s.first.first);
      if (!names[c].empty() || std::find(used.begin(), used.end(), s.first.second) != used.end()) continue;
      names[c] = s.first.second;
      used.push_back(s.first.second);
    }
    /* a cluster may only introduce a new speaker with enough speech */
    std::vector<double> total(n_cl, 0.0);
    for (size_t i = 0; i < history_.size(); ++i)
      total[static_cast<size_t>(assign[i])] += history_[i].t1 - history_[i].t0;
    std::vector<char> known(n_cl, 0);
    for (size_t c = 0; c < n_cl; ++c)
      known[c] = !names[c].empty() || k > 0 || total[c] >= opt_.relabel_min_cluster_sec;
    if (k == 0 && opt_.relabel_new_similarity > 0.f) AddDistinctVoices(assign, total, &known);
    for (size_t c = 0; c < n_cl; ++c)
      if (names[c].empty() && known[c])
        names[c] = commit ? "spk_" + std::to_string(next_id_++) : std::string(1, '\0') + "new" + std::to_string(c);
    std::vector<std::string> labels(history_.size());
    for (size_t i = 0; i < history_.size(); ++i) {
      const std::string& nm = names[static_cast<size_t>(assign[i])];
      labels[i] = nm.empty() ? history_[i].current : nm;
    }
    return labels;
  };
  /* one clustering: automatic, or k speakers when the automatic result
   * does not already have k (returns the k it used: 0 = automatic) */
  auto one = [&](const MicroSet& ms, double thr, std::vector<int32_t>* assign, size_t* n_out,
                 const std::vector<std::vector<double>>* b0 = nullptr) -> size_t {
    size_t kk = k;
    size_t n = cluster(ms, thr, 0, assign, b0);
    if (kk > 0) {
      std::vector<std::string> labels = label_all(*assign, n, 0, false);
      std::sort(labels.begin(), labels.end());
      labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
      if (labels.size() == kk) kk = 0; /* the automatic result already has k speakers: keep it */
      else n = cluster(ms, thr, kk, assign, b0);
    }
    *n_out = n;
    return kk;
  };
  std::vector<int32_t> assign;
  size_t n_cl = 0;
  if (opt_.relabel_consensus && m > 1) {
    /* Consensus (docs/DIAR_SAME_GENDER.md §7): the clustering again with the
     * micro threshold and the merge threshold each a step down / up (9
     * runs). A single run flips whole speakers on one borderline merge; the
     * pieces the runs keep together stay together. Atoms = pieces with the
     * same label in every run; atoms are merged by average linkage on the
     * share of runs that put them together (>= 1/2), or down to k. */
    const double steps[3] = {-0.05, 0.0, 0.05};
    std::vector<std::vector<int32_t>> runs;
    size_t k_used = k;
    size_t base_run = 0, base_n = 0; /* the run at the base thresholds (dm = dt = 0) */
    for (double dm : steps) {
      MicroSet set;
      if (dm == 0.0) {
        set = base;
      } else {
        size_t mm = 0; /* set by micro_at before make_set reads it (no argument-order trap) */
        std::vector<int32_t> of = micro_at(opt_.relabel_micro_threshold + dm, &mm);
        set = make_set(std::move(of), mm);
      }
      const std::vector<std::vector<double>> b0 = fill_b(set); /* this set's 3 runs share it */
      for (double dt : steps) {
        std::vector<int32_t> a;
        size_t n = 0;
        const size_t kk = one(set, base_thr + dt, &a, &n, &b0);
        if (dm == 0.0 && dt == 0.0) {
          k_used = kk;
          base_run = runs.size();
          base_n = n;
        }
        runs.push_back(std::move(a));
      }
    }
    const size_t R = runs.size();
    std::map<std::vector<int32_t>, size_t> atom_of;
    std::vector<size_t> atom(history_.size());
    std::vector<std::vector<int32_t>> atom_lab;
    std::vector<double> atom_w;
    for (size_t i = 0; i < history_.size(); ++i) {
      std::vector<int32_t> key(R);
      for (size_t r = 0; r < R; ++r) key[r] = runs[r][i];
      auto it = atom_of.find(key);
      if (it == atom_of.end()) {
        it = atom_of.emplace(key, atom_lab.size()).first;
        atom_lab.push_back(key);
        atom_w.push_back(0.0);
      }
      atom[i] = it->second;
      atom_w[it->second] += std::max(1e-3, history_[i].t1 - history_[i].t0);
    }
    const size_t A = atom_lab.size();
    if (A > kRelabelMaxMicro) {
      /* the A x A matrix below would not be bounded (A can reach the
       * history size: 20000 -> ~3 GB): keep the single run's labels, as
       * relabel_consensus=0 gives (counted in ConsensusSkipped) */
      ++consensus_skipped_;
      assign = runs[base_run]; /* the base run, already clustered above */
      n_cl = base_n;
      k = k_used;
    } else {
    /* S[a][b] = sum of w_a w_b C(a, b) over the members (average linkage numerators) */
    std::vector<std::vector<double>> S(A, std::vector<double>(A, 0.0));
    for (size_t a = 0; a < A; ++a)
      for (size_t b = 0; b < A; ++b) {
        size_t same = 0;
        for (size_t r = 0; r < R; ++r) same += atom_lab[a][r] == atom_lab[b][r] ? 1 : 0;
        S[a][b] = atom_w[a] * atom_w[b] * static_cast<double>(same) / static_cast<double>(R);
      }
    std::vector<double> W = atom_w;
    std::vector<size_t> alive(A);
    for (size_t a = 0; a < A; ++a) alive[a] = a;
    std::vector<size_t> top(A);
    for (size_t a = 0; a < A; ++a) top[a] = a;
    /* each row keeps its best partner b > a (first max, as the full scan):
     * a merge recomputes only the rows it touched (see cluster above) */
    constexpr size_t kNoAtom = static_cast<size_t>(-1);
    std::vector<char> live_atom(A, 1);
    std::vector<size_t> sb(A, kNoAtom);
    std::vector<double> sv(A, -1.0);
    auto sval = [&](size_t a, size_t b) { return S[a][b] / (W[a] * W[b]); };
    auto srow = [&](size_t a) {
      sb[a] = kNoAtom;
      sv[a] = -1.0;
      for (size_t b = a + 1; b < A; ++b) {
        if (!live_atom[b]) continue;
        const double v = sval(a, b);
        if (v > sv[a]) {
          sv[a] = v;
          sb[a] = b;
        }
      }
    };
    for (size_t a = 0; a < A; ++a) srow(a);
    for (;;) {
      if (alive.size() <= 1 || (k_used > 0 && alive.size() <= k_used)) break;
      double best = -1.0;
      size_t ba = 0, bb = 0;
      for (size_t a : alive) /* ascending: the full scan's order */
        if (sb[a] != kNoAtom && sv[a] > best) {
          best = sv[a];
          ba = a;
          bb = sb[a];
        }
      if (k_used == 0 && best < 0.5) break;
      for (size_t q = 0; q < A; ++q) S[ba][q] += S[bb][q];
      for (size_t q = 0; q < A; ++q) S[q][ba] += S[q][bb];
      W[ba] += W[bb];
      for (size_t& t : top)
        if (t == bb) t = ba;
      alive.erase(std::find(alive.begin(), alive.end(), bb));
      live_atom[bb] = 0;
      sb[bb] = kNoAtom;
      for (size_t a : alive) {
        if (a == ba || sb[a] == ba || sb[a] == bb) {
          srow(a);
        } else if (a < ba) {
          const double v = sval(a, ba);
          if (v > sv[a] || (v == sv[a] && ba < sb[a])) {
            sv[a] = v;
            sb[a] = ba;
          }
        }
      }
    }
    /* small leftovers (rare label combinations) join the closest large one */
    if (k_used == 0 && !live && opt_.relabel_absorb_share > 0) {
      double all = 0.0;
      for (size_t a : alive) all += W[a];
      std::vector<size_t> major;
      for (size_t a : alive)
        if (W[a] >= opt_.relabel_absorb_share * all) major.push_back(a);
      if (!major.empty())
        for (size_t a : alive) {
          if (std::find(major.begin(), major.end(), a) != major.end()) continue;
          size_t bj = major[0];
          double bv = -1.0;
          for (size_t mj : major) {
            const double v = S[a][mj] / (W[a] * W[mj]);
            if (v > bv) {
              bv = v;
              bj = mj;
            }
          }
          for (size_t& t : top)
            if (t == a) t = bj;
        }
    }
    std::vector<size_t> ids;
    for (size_t a = 0; a < A; ++a)
      if (std::find(ids.begin(), ids.end(), top[a]) == ids.end()) ids.push_back(top[a]);
    std::sort(ids.begin(), ids.end());
    assign.assign(history_.size(), 0);
    for (size_t i = 0; i < history_.size(); ++i)
      assign[i] = static_cast<int32_t>(std::find(ids.begin(), ids.end(), top[atom[i]]) - ids.begin());
    n_cl = ids.size();
    k = k_used;
    }
  } else {
    k = one(base, base_thr, &assign, &n_cl);
  }
  const std::vector<std::string> labels = label_all(assign, n_cl, k, true);
  for (size_t i = 0; i < history_.size(); ++i)
    out.push_back({history_[i].t0, history_[i].t1, history_[i].spk, labels[i]});
  return out;
}

bool OnlineSpeakerClusterer::MaybeLiveRelabel(double t_now, std::vector<RelabelSegment>* out) {
  /* A relabel holds the finalization worker for its run. Without consensus
   * it is bounded by the micro cap (measured worst case, RelabelAuto alone:
   * 0.37 / 0.92 / 0.81 s at 2880 / 6000 / 20000 pieces), so it keeps the
   * plain interval: fresher labels, <= ~3 % of the worker. Consensus clusters
   * 9 times (2.5 / 4.5 / 9.5 s): past 2880 pieces its interval grows 3x as
   * fast as the history (<= ~2.5 % past 2880; shorter sessions unchanged).
   * Deterministic (no wall clock): the same input relabels at the same points.
   * See docs/DECODE_INTEGRITY_DECISIONS.md. */
  const double grown = static_cast<double>(history_.size()) / 2880.0;
  const double scale = opt_.relabel_consensus && grown > 1.0 ? grown * 3.0 : 1.0;
  if (opt_.live_relabel_sec <= 0 || t_now - last_live_relabel_ < opt_.live_relabel_sec * scale) return false;
  int32_t long_pieces = 0;
  for (const auto& h : history_) long_pieces += h.micro >= 0 ? 1 : 0;
  if (long_pieces < opt_.live_relabel_min_pieces) return false;
  last_live_relabel_ = t_now;
  *out = Relabel(0, true);
  ApplyRelabel(*out);
  return true;
}

void OnlineSpeakerClusterer::ApplyRelabel(const std::vector<RelabelSegment>& segs) {
  std::vector<std::string> order;
  std::vector<std::vector<double>> sums;
  std::vector<double> dur, last;
  std::vector<bool> has_sum;
  auto idx = [&](const std::string& id) -> size_t {
    for (size_t i = 0; i < order.size(); ++i)
      if (order[i] == id) return i;
    order.push_back(id);
    sums.emplace_back();
    dur.push_back(0.0);
    last.push_back(-1e9);
    has_sum.push_back(false);
    return order.size() - 1;
  };
  for (size_t i = 0; i < history_.size() && i < segs.size(); ++i) {
    HistoryItem& h = history_[i];
    h.current = segs[i].to;
    const size_t k = idx(h.current);
    last[k] = std::max(last[k], h.t1);
    if (h.micro >= 0) {
      if (!has_sum[k]) {
        sums[k].assign(h.emb.size(), 0.0);
        has_sum[k] = true;
      }
      for (size_t d = 0; d < h.emb.size(); ++d) sums[k][d] += h.emb[d];
      dur[k] += h.t1 - h.t0;
    }
  }
  const float mem = static_cast<float>(std::max(1, opt_.speaker_memory));
  for (size_t k = 0; k < order.size(); ++k) {
    if (!has_sum[k]) continue;
    std::vector<float> cent;
    cent.reserve(sums[k].size());
    for (double x : sums[k]) cent.push_back(static_cast<float>(x));
    L2Normalize(&cent);
    const int i = IndexOf(order[k]);
    if (i < 0) {
      Prototype p;
      p.spk_id = order[k];
      p.centroid = cent;
      p.weight = 1.f;
      p.last_end = last[k];
      p.touch = ++touch_;
      prototypes_.push_back(std::move(p));
    }
    Prototype& p = prototypes_[static_cast<size_t>(i < 0 ? static_cast<int>(prototypes_.size()) - 1 : i)];
    p.centroid = cent;
    p.weight = std::min(static_cast<float>(dur[k]), mem);
    p.last_end = std::max(p.last_end, last[k]);
  }
  if (!history_.empty()) last_spk_ = history_.back().current;
  for (auto& p : prototypes_) p.retractable = false; /* ids / centroids rebuilt */
  EnforceSoftCap();
}

/* ---- user feedback (docs/REALTIME_FEEDBACK.md) ---------------------------- */

std::string OnlineSpeakerClusterer::Resolve(const std::string& id) const { return book_.Resolve(id); }

std::vector<RelabelSegment> OnlineSpeakerClusterer::CurrentRows() const {
  std::vector<RelabelSegment> rows;
  rows.reserve(history_.size());
  /* deferred: `to` starts as the clustering's id, ApplyDeferred decides */
  for (const auto& h : history_) rows.push_back({h.t0, h.t1, h.spk, deferred_ ? h.cluster : h.current});
  ApplyDeferred(&rows);
  return rows;
}

void OnlineSpeakerClusterer::ApplyUserEdits(std::vector<RelabelSegment>* rows) const {
  book_.ApplyUser(rows);
  ApplyDeferred(rows);
}

/* ---- deferred speakers ------------------------------------------------------ */

/* a piece's answer: the user's, else an identified voiceprint (enrolled
 * people are known from the first minute; the user still wins) */
const std::string* OnlineSpeakerClusterer::DeferredLabel(const HistoryItem& h) const {
  const auto k = PieceKey(h.t0, h.t1);
  if (const std::string* p = book_.Pinned(k, SpeakerBook::Source::kUser)) return p;
  return book_.Pinned(k, SpeakerBook::Source::kVoiceprint);
}

OnlineSpeakerClusterer::DeferredModel OnlineSpeakerClusterer::BuildDeferred() const {
  DeferredModel m;
  double wsum = 0.0;
  for (const auto& h : history_) {
    const double w = h.t1 - h.t0;
    if (m.mu.empty()) m.mu.assign(h.emb.size(), 0.0);
    if (h.emb.size() != m.mu.size()) continue;
    for (size_t i = 0; i < h.emb.size(); ++i) m.mu[i] += w * h.emb[i];
    wsum += w;
  }
  if (wsum <= 0.0) return m;
  for (double& x : m.mu) x /= wsum;
  for (const auto& h : history_) {
    const std::string* p = DeferredLabel(h);
    if (!p || h.emb.size() != m.mu.size()) continue;
    const std::string who = Resolve(*p);
    auto it = std::find_if(m.people.begin(), m.people.end(), [&](const auto& x) { return x.first == who; });
    if (it == m.people.end()) {
      m.people.emplace_back(who, std::vector<double>(m.mu.size(), 0.0));
      it = m.people.end() - 1;
    }
    double nn = 0.0;
    for (size_t i = 0; i < h.emb.size(); ++i) nn += (h.emb[i] - m.mu[i]) * (h.emb[i] - m.mu[i]);
    const double w = (h.t1 - h.t0) / (std::sqrt(nn) + 1e-12);
    for (size_t i = 0; i < h.emb.size(); ++i) it->second[i] += w * (h.emb[i] - m.mu[i]);
  }
  /* clusters -> people: the answered time of each cluster, by person */
  std::map<std::string, std::map<std::string, double>> votes;
  for (const auto& h : history_)
    if (const std::string* p = DeferredLabel(h)) votes[Resolve(h.cluster)][Resolve(*p)] += h.t1 - h.t0;
  for (const auto& v : votes) {
    const auto best = std::max_element(v.second.begin(), v.second.end(),
                                       [](const auto& a, const auto& b) { return a.second < b.second; });
    m.cluster_person[v.first] = best->first;
  }
  for (auto& p : m.people) {
    double nn = 0.0;
    for (double x : p.second) nn += x * x;
    nn = std::sqrt(nn) + 1e-12;
    for (double& x : p.second) x /= nn;
  }
  return m;
}

std::vector<std::pair<double, std::string>> OnlineSpeakerClusterer::DeferredSims(const DeferredModel& m,
                                                                                 const HistoryItem& h) const {
  std::vector<std::pair<double, std::string>> sims;
  if (h.emb.size() != m.mu.size()) return sims;
  double nn = 0.0;
  for (size_t i = 0; i < h.emb.size(); ++i) nn += (h.emb[i] - m.mu[i]) * (h.emb[i] - m.mu[i]);
  nn = std::sqrt(nn) + 1e-12;
  for (const auto& p : m.people) {
    double d = 0.0;
    for (size_t i = 0; i < h.emb.size(); ++i) d += (h.emb[i] - m.mu[i]) / nn * p.second[i];
    sims.emplace_back(d, p.first);
  }
  std::sort(sims.begin(), sims.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  return sims;
}

std::string OnlineSpeakerClusterer::DeferredDecide(const DeferredModel& m, const HistoryItem& h,
                                                  const std::string* cluster) const {
  if (const std::string* p = DeferredLabel(h)) return Resolve(*p);
  const auto sims = DeferredSims(m, h);
  if (!sims.empty()) {
    if (sims.size() == 1 ? sims[0].first >= deferred_far_ + deferred_margin_
                         : sims[0].first - sims[1].first >= deferred_margin_ && sims[0].first >= deferred_far_)
      return sims[0].second;
  }
  /* the voice cluster already stands for an answered person (its id is
   * theirs: an enrolled voiceprint, or the id the user's answer made) */
  if (deferred_cluster_) {
    const std::string c = Resolve(cluster ? *cluster : h.cluster);
    const auto it = m.cluster_person.find(c);
    if (it != m.cluster_person.end()) return it->second;
    for (const auto& p : m.people)
      if (p.first == c) return c;
  }
  return "?";
}

void OnlineSpeakerClusterer::ApplyDeferred(std::vector<RelabelSegment>* rows) const {
  if (!deferred_ || !rows || rows->empty()) return;
  const DeferredModel m = BuildDeferred();
  std::map<std::pair<int64_t, int64_t>, const HistoryItem*> by_key;
  for (const auto& h : history_) by_key[PieceKey(h.t0, h.t1)] = &h;
  for (auto& r : *rows) {
    const auto it = by_key.find(PieceKey(r.t0, r.t1));
    if (it != by_key.end()) {
      const std::string cl = r.to; /* the clustering's id after this relabel */
      r.to = DeferredDecide(m, *it->second, &cl);
    }
  }
}

std::string OnlineSpeakerClusterer::LabelRequestsJson(int32_t k, double min_sec) const {
  const DeferredModel m = BuildDeferred();
  struct Cand {
    const HistoryItem* h;
    bool fresh;
    double top, gap;
    std::vector<std::pair<double, std::string>> sims;
  };
  std::vector<Cand> cands;
  for (const auto& h : history_) {
    if (h.t1 - h.t0 < min_sec || DeferredLabel(h)) continue;
    Cand c{&h, false, -9.0, -9.0, DeferredSims(m, h)};
    if (!c.sims.empty()) {
      c.top = c.sims[0].first;
      c.gap = c.sims.size() > 1 ? c.sims[0].first - c.sims[1].first : c.sims[0].first;
    }
    c.fresh = c.top < deferred_far_;
    if (c.fresh || DeferredDecide(m, h) == "?") cands.push_back(std::move(c));
  }
  /* hybrid: new voices first (oldest first), then the least sure */
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.fresh != b.fresh) return a.fresh;
    if (a.fresh) return a.h->t0 < b.h->t0;
    return a.gap < b.gap;
  });
  if (k >= 0 && static_cast<int32_t>(cands.size()) > k) cands.resize(static_cast<size_t>(k));
  std::string o = "[";
  for (size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    o += (i ? "," : "") + std::string("{\"t0\":") + FormatFixed(c.h->t0, 3) + ",\"t1\":" + FormatFixed(c.h->t1, 3) +
         ",\"why\":\"" + (c.fresh ? "new_voice" : "uncertain") + "\",\"candidates\":[";
    for (size_t j = 0; j < c.sims.size() && j < 3; ++j)
      o += std::string(j ? "," : "") + "{\"speaker\":" + JsonQuote(c.sims[j].second) +
           ",\"score\":" + FormatFixed(c.sims[j].first, 3) + "}";
    o += "]}";
  }
  return o + "]";
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::MergeSpeakers(const std::string& from, const std::string& into,
                                                                  std::string* err) {
  const std::string a = Resolve(from), b = Resolve(into);
  if (a.empty() || b.empty() || a == b) {
    if (err) *err = "merge needs two different speakers";
    return {};
  }
  bool found_a = false;
  for (const auto& h : history_) found_a |= Resolve(h.current) == a;
  if (!found_a) {
    if (err) *err = "unknown speaker: " + from;
    return {};
  }
  book_.Merge(a, b); /* the user's pins and the name follow */
  /* the user said these are one person: keep every piece of both together
   * through later relabels (new pieces stay automatic) */
  for (auto& h : history_) {
    if (Resolve(h.current) == b) {
      h.current = b;
      book_.Pin(PieceKey(h.t0, h.t1), b, SpeakerBook::Source::kUser);
    }
  }
  if (last_spk_ == a) last_spk_ = b;
  const std::vector<RelabelSegment> rows = CurrentRows();
  ApplyRelabel(rows); /* centroids from the pieces as they now stand */
  prototypes_.erase(std::remove_if(prototypes_.begin(), prototypes_.end(),
                                   [&](const Prototype& p) { return p.spk_id == a; }),
                    prototypes_.end());
  return rows;
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::MoveSegment(double t0, double t1, const std::string& id,
                                                                std::string* err, std::string* new_id) {
  int best = -1;
  double best_ov = 0.0;
  for (size_t i = 0; i < history_.size(); ++i) {
    const double ov = std::min(t1, history_[i].t1) - std::max(t0, history_[i].t0);
    if (ov > best_ov) {
      best_ov = ov;
      best = static_cast<int>(i);
    }
  }
  if (best < 0) {
    if (err) *err = "no speaker piece overlaps the given time";
    return {};
  }
  const std::string target = id.empty() ? "spk_" + std::to_string(next_id_++) : Resolve(id);
  if (new_id) *new_id = target;
  HistoryItem& h = history_[static_cast<size_t>(best)];
  h.current = target;
  book_.Pin(PieceKey(h.t0, h.t1), target, SpeakerBook::Source::kUser);
  const std::vector<RelabelSegment> rows = CurrentRows();
  ApplyRelabel(rows);
  return rows;
}

void OnlineSpeakerClusterer::RenameSpeaker(const std::string& id, const std::string& name) {
  book_.SetName(id, name);
}

std::string OnlineSpeakerClusterer::DisplayName(const std::string& id) const {
  return book_.Name(id);
}

std::string OnlineSpeakerClusterer::SpeakersJson() const {
  struct Row {
    std::string id;
    double sec = 0.0, first = 1e300, last = -1e300;
    int32_t pieces = 0;
  };
  std::vector<Row> rows;
  for (const auto& h : history_) {
    const std::string id = Resolve(h.current);
    auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.id == id; });
    if (it == rows.end()) {
      rows.push_back(Row{id});
      it = rows.end() - 1;
    }
    it->sec += h.t1 - h.t0;
    it->pieces += 1;
    it->first = std::min(it->first, h.t0);
    it->last = std::max(it->last, h.t1);
  }
  std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.sec > b.sec; });
  std::string js = "[";
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = rows[i];
    js += (i ? "," : "") + std::string("{\"id\":") + JsonQuote(r.id) + ",\"name\":" + JsonQuote(DisplayName(r.id)) +
          ",\"seconds\":" + FormatFixed(r.sec, 2) + ",\"pieces\":" + std::to_string(r.pieces) +
          ",\"first\":" + FormatFixed(r.first, 2) + ",\"last\":" + FormatFixed(r.last, 2) + "}";
  }
  return js + "]";
}

}  // namespace sherpa_embed_asr
