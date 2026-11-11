/**
 * @file term_graph.cpp
 * @brief Session keywords by TextRank over term co-occurrence (term_graph.hpp).
 */
#include "sherpa_embed_asr/term_graph.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace sherpa_embed_asr {

void TermGraph::AddFinal(const std::vector<std::string>& terms) {
  const int64_t now = finals_++;
  std::vector<std::string> uniq;
  for (const std::string& t : terms)
    if (!t.empty() && std::find(uniq.begin(), uniq.end(), t) == uniq.end()) uniq.push_back(t);
  for (const std::string& t : uniq) {
    Node& n = nodes_[t];
    ++n.count;
    n.last = now;
  }
  auto link = [this](const std::string& a, const std::string& b, double w) {
    if (a == b) return;
    edges_[a < b ? std::make_pair(a, b) : std::make_pair(b, a)] += w;
  };
  /* the same final: weight 1; a final d steps back: 1 / (d + 1) */
  for (size_t i = 0; i < uniq.size(); ++i)
    for (size_t j = i + 1; j < uniq.size(); ++j) link(uniq[i], uniq[j], 1.0);
  int32_t d = 1;
  for (auto it = recent_.rbegin(); it != recent_.rend(); ++it, ++d)
    for (const std::string& a : uniq)
      for (const std::string& b : *it) link(a, b, 1.0 / (d + 1));
  recent_.push_back(uniq);
  while (recent_.size() > static_cast<size_t>(std::max<int32_t>(0, window_ - 1))) recent_.pop_front();
  Evict();
}

void TermGraph::Evict() {
  /* the rarest and oldest go first; their edges with them */
  while (nodes_.size() > max_nodes_) {
    auto worst = nodes_.begin();
    for (auto it = nodes_.begin(); it != nodes_.end(); ++it)
      if (it->second.count < worst->second.count ||
          (it->second.count == worst->second.count && it->second.last < worst->second.last))
        worst = it;
    const std::string gone = worst->first;
    nodes_.erase(worst);
    for (auto it = edges_.begin(); it != edges_.end();)
      it = (it->first.first == gone || it->first.second == gone) ? edges_.erase(it) : std::next(it);
    for (auto& r : recent_) r.erase(std::remove(r.begin(), r.end(), gone), r.end());
  }
}

std::vector<std::pair<std::string, double>> TermGraph::Ranks() const {
  std::vector<std::pair<std::string, double>> out;
  if (nodes_.empty()) return out;
  std::map<std::string, size_t> id;
  std::vector<std::string> name;
  for (const auto& kv : nodes_) {
    id[kv.first] = name.size();
    name.push_back(kv.first);
  }
  const size_t n = name.size();
  std::vector<std::vector<std::pair<size_t, double>>> adj(n);
  std::vector<double> deg(n, 0.0), seed(n, 0.0);
  for (const auto& e : edges_) {
    const size_t a = id.at(e.first.first), b = id.at(e.first.second);
    adj[a].emplace_back(b, e.second);
    adj[b].emplace_back(a, e.second);
    deg[a] += e.second;
    deg[b] += e.second;
  }
  /* personalized by the counts: a recurring term is a likelier topic word */
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) total += seed[i] = static_cast<double>(nodes_.at(name[i]).count);
  for (double& s : seed) s /= total;
  const double damping = 0.85;
  std::vector<double> r = seed, nr(n);
  for (int32_t it = 0; it < 30; ++it) {
    double dangling = 0.0;
    for (size_t i = 0; i < n; ++i)
      if (deg[i] <= 0.0) dangling += r[i];
    for (size_t i = 0; i < n; ++i) nr[i] = (1.0 - damping + damping * dangling) * seed[i];
    for (size_t i = 0; i < n; ++i)
      if (deg[i] > 0.0)
        for (const auto& [j, w] : adj[i]) nr[j] += damping * r[i] * w / deg[i];
    r.swap(nr);
  }
  for (size_t i = 0; i < n; ++i) out.emplace_back(name[i], r[i]);
  std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return out;
}

std::vector<std::string> TermGraph::Top(size_t k, int32_t min_count) const {
  std::vector<std::string> out;
  for (const auto& [t, r] : Ranks()) {
    if (out.size() >= k) break;
    if (nodes_.at(t).count >= min_count) out.push_back(t);
  }
  return out;
}

void TermGraph::Clear() {
  nodes_.clear();
  edges_.clear();
  recent_.clear();
  finals_ = 0;
}

}  // namespace sherpa_embed_asr
