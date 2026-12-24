"""Session re-labeling (Phase 17 / 19): re-cluster the session's long pieces
(micro-clusters + average-linkage AHC, optional session mean removal) and
rebuild the live prototypes from the corrected clusters.

Mixin of :class:`~sherpa_embed_asr.diarization.OnlineSpeakerClusterer`
(state lives there).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .options import _Prototype
from .audio import _l2_normalize


# relabel(num_speakers=k): a cluster counts as a speaker with at least this
# much speech (seconds, share of the session); smaller ones follow.
RELABEL_K_MIN_SEC = 3.0
RELABEL_K_SHARE = 0.02


class _RelabelMixin:
    """Methods only; mixed into OnlineSpeakerClusterer."""

    def relabel(self, num_speakers: int = 0, *, live: bool = False) -> list[tuple[float, float, str, str]]:
        """Re-cluster the whole session offline → (t0, t1, old, new) per piece.

        ``num_speakers`` > 0: the host knows the speaker count — the groups
        are merged to exactly that many clusters (fewer only when the session
        has fewer voice groups), see :meth:`_relabel_merge_k`.
        ``live``: the periodic in-session pass (no small-cluster absorption:
        folding then rebuilds the live prototypes too early).

        Live labels come from single-pass online clustering, which merges
        similar voices (same-gender, emotional speech) once a centroid has
        drifted. Here the long pieces are grouped (streaming micro-clusters,
        or rebuilt on centred vectors), the groups merged (average-linkage
        AHC or spectral), and short pieces follow their live id. Cluster ids
        keep the online id with the most shared speech (one-to-one), new
        clusters get fresh ids. Does not change the live prototypes.
        """
        hist = self._history
        if not hist:
            return []
        vec = self._relabel_vectors(hist)
        groups, sums = self._relabel_groups(hist, vec)
        if not groups:
            return [(h[0], h[1], h[3], h[5]) for h in hist]
        gid = [-1] * len(hist)
        for g, members_ in enumerate(groups):
            for i in members_:
                gid[i] = g
        X = np.stack([hist[i][2] for g in groups for i in g])
        k = max(0, int(num_speakers or 0))
        assign, n_cl = self._relabel_assign(hist, vec, groups, sums, gid, X, 0, live)
        if k > 0:
            labels = self._relabel_names(hist, assign, n_cl, 0, commit=False)
            if len(set(labels)) == k:
                k = 0  # the automatic result already has k speakers: keep it
            else:
                assign, n_cl = self._relabel_assign(hist, vec, groups, sums, gid, X, k, live)
        labels = self._relabel_names(hist, assign, n_cl, k, commit=True)
        return [(h[0], h[1], h[3], lab) for h, lab in zip(hist, labels)]

    def _relabel_names(
        self, hist: list, assign: list[int], n_cl: int, k: int, *, commit: bool
    ) -> list[str]:
        """Label per history item. ``commit`` False: count only (new clusters
        get placeholders, no id is used up)."""
        cfg = self.config
        # cluster -> id: keep the online id sharing the most speech
        share: dict[tuple[int, str], float] = {}
        for h, c in zip(hist, assign):
            share[c, h[5]] = share.get((c, h[5]), 0.0) + (h[1] - h[0])
        names: dict[int, str] = {}
        used: set[str] = set()
        for (c, spk), _dur in sorted(share.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
            if c in names or spk in used:
                continue
            names[c] = spk
            used.add(spk)
        # A cluster may only introduce a new speaker with enough speech;
        # smaller unmatched clusters keep their live labels.
        total: dict[int, float] = {}
        for h, c in zip(hist, assign):
            total[c] = total.get(c, 0.0) + (h[1] - h[0])
        distinct = self._relabel_distinct(hist, assign, n_cl, total, names) if k == 0 else set()
        for c in range(n_cl):
            if c not in names and (k > 0 or c in distinct or total.get(c, 0.0) >= cfg.relabel_min_cluster_sec):
                if commit:
                    names[c] = f"spk_{self._next_id}"
                    self._next_id += 1
                else:
                    names[c] = f"\x00new{c}"
        return [names.get(c, h[5]) for h, c in zip(hist, assign)]

    @staticmethod
    def _cluster_voices(hist: list, assign: list[int]) -> dict[int, np.ndarray]:
        """Unit centroid of each cluster's long pieces, as recorded (not centred)."""
        sums: dict[int, np.ndarray] = {}
        for h, c in zip(hist, assign):
            if h[4] >= 0:
                sums[c] = sums.get(c, 0.0) + h[2]
        return {c: v / (np.linalg.norm(v) + 1e-12) for c, v in sums.items()}

    def _relabel_distinct(
        self, hist: list, assign: list[int], n_cl: int, total: dict[int, float], names: dict[int, str]
    ) -> set[int]:
        """Unnamed clusters below ``relabel_min_cluster_sec`` that are speakers
        all the same: RELABEL_K_MIN_SEC of speech and a voice (as
        recorded, not centred) unlike every named cluster's. Without it a
        short meeting could never get a speaker the live labels had merged."""
        cfg = self.config
        if cfg.relabel_new_similarity <= 0:
            return set()
        voice = self._cluster_voices(hist, assign)
        known = [c for c in range(n_cl) if c in voice and (c in names or total[c] >= cfg.relabel_min_cluster_sec)]
        out: set[int] = set()
        for c in range(n_cl):
            if c in known or c not in voice or total[c] < RELABEL_K_MIN_SEC:
                continue
            if all(voice[c].size == voice[o].size and float(voice[c] @ voice[o]) < cfg.relabel_new_similarity
                   for o in known):
                known.append(c)
                out.add(c)
        return out

    def _relabel_assign(
        self, hist: list, vec: list, groups: list[list[int]], sums: np.ndarray, gid: list[int],
        X: np.ndarray, k: int, live: bool,
    ) -> tuple[list[int], int]:
        """Cluster per history item (automatic, or ``k`` speakers) → (assign, n)."""
        cfg = self.config
        if k > 0:
            cluster_of_group, n_cl = self._relabel_merge_k(groups, sums, hist, k)
        else:
            cluster_of_group, n_cl = self._relabel_merge(groups, sums, hist)
        cent = np.zeros((n_cl, X.shape[1]))
        for gi, g in enumerate(groups):
            for i in g:
                cent[cluster_of_group[gi]] += vec[i]
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12
        # Short pieces (aizuchi, fragments) keep the live rules' decision:
        # they follow where their live id went (by long-piece duration);
        # only ids without long pieces fall back to the nearest cluster.
        follow: dict[str, dict[int, float]] = {}
        for i, h in enumerate(hist):
            if gid[i] >= 0:
                c = cluster_of_group[gid[i]]
                follow.setdefault(h[5], {})
                follow[h[5]][c] = follow[h[5]].get(c, 0.0) + (h[1] - h[0])
        target = {
            spk: min(d.items(), key=lambda kv: (-kv[1], kv[0]))[0] for spk, d in follow.items()
        }
        assign = []
        for i, h in enumerate(hist):
            if gid[i] >= 0:
                assign.append(cluster_of_group[gid[i]])
            elif cfg.relabel_short_follow and h[5] in target:
                assign.append(target[h[5]])
            else:
                assign.append(int(np.argmax(cent @ vec[i])))
        # Small clusters (less than relabel_absorb_share of the speech) are not
        # speakers of their own once larger ones exist: their pieces go to
        # the nearest large cluster (spurious voices from short / noisy
        # pieces; docs/DIAR_OVERCOUNT.md).
        if cfg.relabel_absorb_share > 0 and k == 0 and not live:
            size: dict[int, float] = {}
            for h, c in zip(hist, assign):
                size[c] = size.get(c, 0.0) + (h[1] - h[0])
            speech = sum(size.values())
            major = [c for c in range(n_cl) if size.get(c, 0.0) >= cfg.relabel_absorb_share * speech]
            if cfg.relabel_alike_share > cfg.relabel_absorb_share:
                large = [c for c in major if size[c] >= cfg.relabel_alike_share * speech]
                voice = self._cluster_voices(hist, assign)
                major = [c for c in major if c in large or c not in voice or all(
                    o not in voice or voice[c].size != voice[o].size
                    or float(voice[c] @ voice[o]) < cfg.relabel_alike_similarity for o in large)]
            if major:
                into = {c: c if c in major else max(major, key=lambda m: (float(cent[c] @ cent[m]), -m))
                        for c in range(n_cl)}
                assign = [into[c] for c in assign]
        return assign, n_cl

    def _relabel_groups(self, hist: list, vec: list) -> tuple[list[list[int]], np.ndarray]:
        """Long pieces grouped by streaming micro-cluster → (members, sums).

        (Rebuilding the groups on centred vectors was tried and was worse:
        centred cosines between pieces of one voice are too low to group,
        docs/DIAR_SAME_GENDER.md.)
        """
        centred = self._relabel_centred(hist)
        by_micro: list[list[int]] = [[] for _ in self._micro]
        for i, h in enumerate(hist):
            if h[4] >= 0:
                by_micro[h[4]].append(i)
        used = [k for k, g in enumerate(by_micro) if g]
        groups = [by_micro[k] for k in used]
        if not groups:
            return [], np.zeros((0, 0))
        if centred:
            M = np.stack([np.sum([vec[i] for i in g], axis=0) for g in groups])
        else:
            # Streaming sums (bit-identical to the native engine).
            M = np.stack([np.asarray(self._micro[k], dtype=np.float64) for k in used])
        return groups, M

    def _relabel_merge(self, groups: list[list[int]], M: np.ndarray, hist: list) -> tuple[list[int], int]:
        """Average-linkage AHC of the groups → (cluster per group, count).

        (Spectral clustering with an eigengap speaker count was tried and was
        worse on Japanese meetings, docs/DIAR_SAME_GENDER.md.)
        """
        cfg = self.config
        sizes = np.array([len(g) for g in groups], dtype=np.float64)
        # Average linkage from the group sums: mean member dot product =
        # dot(sum_a, sum_b) / (n_a n_b) → O(m^2 d), not O(n^2 d).
        B = M @ M.T
        merge_thr = cfg.relabel_center_threshold if self._relabel_centred(hist) else cfg.relabel_threshold
        m = len(groups)
        alive = list(range(m))
        members = {a: [a] for a in range(m)}
        while len(alive) > 1:
            best, ba, bb = -9.0, -1, -1
            for x in range(len(alive)):
                a = alive[x]
                for y in range(x + 1, len(alive)):
                    b = alive[y]
                    v = B[a, b] / (sizes[a] * sizes[b])
                    if v > best:
                        best, ba, bb = v, a, b
            if best < merge_thr:
                break
            B[ba, :] += B[bb, :]
            B[:, ba] += B[:, bb]
            sizes[ba] += sizes[bb]
            members[ba] += members.pop(bb)
            alive.remove(bb)
        if cfg.relabel_raw_merge > 0 and self._relabel_centred(hist):
            self._merge_same_voice(groups, hist, alive, members)
        cluster_of_group = [0] * m
        for c, a in enumerate(alive):
            for g in members[a]:
                cluster_of_group[g] = c
        return cluster_of_group, len(alive)

    def _merge_same_voice(self, groups: list[list[int]], hist: list, alive: list[int], members: dict) -> None:
        """Merge clusters whose voices as recorded are plainly the same
        (centroid cosine >= ``relabel_raw_merge``), closest first.

        Centring compares voices with the session's mean voice. With one
        speaker that mean is the speaker, and what is left (mood, distance)
        would split them (docs/DIAR_OVERCOUNT.md)."""
        voice = {a: np.sum([hist[i][2] for g in members[a] for i in groups[g]], axis=0) for a in alive}
        while len(alive) > 1:
            unit = {a: voice[a] / np.linalg.norm(voice[a]) for a in alive}
            best, ba, bb = -9.0, -1, -1
            for x, a in enumerate(alive):
                for b in alive[x + 1:]:
                    v = float(unit[a] @ unit[b])
                    if v > best:
                        best, ba, bb = v, a, b
            if best < self.config.relabel_raw_merge:
                break
            voice[ba] = voice[ba] + voice.pop(bb)
            members[ba] += members.pop(bb)
            alive.remove(bb)

    def _relabel_merge_k(
        self, groups: list[list[int]], M: np.ndarray, hist: list, k: int
    ) -> tuple[list[int], int]:
        """Average-linkage AHC of all groups until ``k`` clusters are "big".

        A cluster is big with at least max(RELABEL_K_MIN_SEC, RELABEL_K_SHARE
        of the speech). Merging goes on (no threshold) until no more than
        ``k`` clusters are big; the small ones then join the big cluster with
        the highest average similarity. Small outlier groups thus cannot take
        a speaker slot, and the result for k = the automatic count stays
        close to the automatic one. Fewer than ``k`` clusters only when the
        session has fewer groups.
        """
        m = len(groups)
        dur = [sum(hist[i][1] - hist[i][0] for i in g) for g in groups]
        total = 0.0
        for d in dur:  # sequential sum (same as C++)
            total += d
        big_sec = max(RELABEL_K_MIN_SEC, RELABEL_K_SHARE * total)
        sizes = np.array([len(g) for g in groups], dtype=np.float64)
        B = M @ M.T
        alive = list(range(m))
        members = {a: [a] for a in range(m)}
        cdur = {a: float(dur[a]) for a in range(m)}

        def n_big() -> int:
            return sum(1 for a in alive if cdur[a] >= big_sec)

        while len(alive) > k and n_big() > k:
            best, ba, bb = -9.0, -1, -1
            for x in range(len(alive)):
                a = alive[x]
                for y in range(x + 1, len(alive)):
                    b = alive[y]
                    v = B[a, b] / (sizes[a] * sizes[b])
                    if v > best:
                        best, ba, bb = v, a, b
            B[ba, :] += B[bb, :]
            B[:, ba] += B[:, bb]
            sizes[ba] += sizes[bb]
            cdur[ba] += cdur.pop(bb)
            members[ba] += members.pop(bb)
            alive.remove(bb)
        # the k largest clusters keep a slot (big ones first), the rest follow
        keep = sorted(alive, key=lambda a: (-cdur[a], a))[: max(1, k)]
        keep.sort()
        cluster_of_group = [0] * m
        for c, a in enumerate(keep):
            for g in members[a]:
                cluster_of_group[g] = c
        for a in alive:
            if a in keep:
                continue
            best_c, best_v = 0, -9.0
            for c, kk in enumerate(keep):
                v = float(B[a, kk]) / (sizes[a] * sizes[kk])
                if v > best_v:
                    best_c, best_v = c, v
            for g in members[a]:
                cluster_of_group[g] = best_c
        return cluster_of_group, len(keep)

    def _relabel_centred(self, hist: list) -> bool:
        """Centring applies (on, and one embedding dimension: C++ the same)."""
        if not self.config.relabel_center or not hist:
            return False
        dim = hist[0][2].size
        return all(h[2].size == dim for h in hist) and any(h[4] >= 0 for h in hist)

    def _relabel_vectors(self, hist: list) -> list:
        """Per-piece vectors for relabel(): as recorded, or session-centred."""
        if not self._relabel_centred(hist):
            return [h[2] for h in hist]
        long = [h for h in hist if h[4] >= 0]
        w = np.array([max(1e-3, h[1] - h[0]) for h in long])
        mu = (np.stack([h[2] for h in long]) * w[:, None]).sum(axis=0) / w.sum()
        out = []
        for h in hist:
            v = h[2] - mu
            out.append(v / (np.linalg.norm(v) + 1e-12))
        return out

    def maybe_live_relabel(self, t_now: float) -> Optional[list[tuple[float, float, str, str]]]:
        """Periodic session re-clustering fed back into the live prototypes.

        Every ``live_relabel_sec`` of stream time (once enough long pieces
        exist): :meth:`relabel`, then each corrected speaker's prototype is
        rebuilt from its long pieces (normalized mean, duration weight) and
        the history's current ids follow the correction, so later live
        labels use clean per-speaker centroids instead of drifted merges.
        Returns the relabel segments (emitted id → corrected id), else None.
        """
        cfg = self.config
        if cfg.live_relabel_sec <= 0 or t_now - self._last_live_relabel < cfg.live_relabel_sec:
            return None
        if sum(1 for h in self._history if h[4] >= 0) < cfg.live_relabel_min_pieces:
            return None
        self._last_live_relabel = t_now
        segs = self.relabel(live=True)
        self._apply_relabel(segs)
        return segs

    def _apply_relabel(self, segs: list[tuple[float, float, str, str]]) -> None:
        """Rebuild prototypes of corrected ids; other prototypes stay."""
        sums: dict[str, np.ndarray] = {}
        dur: dict[str, float] = {}
        last: dict[str, float] = {}
        order: list[str] = []
        for h, (_t0, _t1, _old, new) in zip(self._history, segs):
            h[5] = new
            if new not in last:
                order.append(new)
            last[new] = max(last.get(new, -1e9), h[1])
            if h[4] >= 0:
                sums[new] = sums.get(new, 0.0) + h[2]
                dur[new] = dur.get(new, 0.0) + (h[1] - h[0])
        mem = float(max(1, self.config.speaker_memory))
        by_id = {p.spk_id: p for p in self._prototypes}
        for spk in order:
            if spk not in sums:
                continue
            cent = _l2_normalize(np.asarray(sums[spk], dtype=np.float32))
            p = by_id.get(spk)
            if p is None:
                self._touch += 1
                p = _Prototype(spk_id=spk, centroid=cent, weight=1.0, last_end=last[spk], touch=self._touch)
                self._prototypes.append(p)
                by_id[spk] = p
            p.centroid = cent
            p.weight = min(dur[spk], mem)
            p.last_end = max(p.last_end, last[spk])
        if self._history:
            self._last_spk = self._history[-1][5]
        for p in self._prototypes:
            p.retractable = False  # ids / centroids rebuilt from clusters
        self._enforce_soft_cap()
