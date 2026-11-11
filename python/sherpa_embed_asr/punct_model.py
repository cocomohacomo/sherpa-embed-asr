"""Pause-aware lexical punctuation for JA Zipformer output (no deps).

Zipformer (ReazonSpeech) emits no punctuation. ``textpost.punctuate_rule``
only adds the utterance-final 。/？. This model also restores the
*inner* 「、」 and sentence-internal 「。」 from two cheap signals:

* **lexical**: backed-off character n-gram counts
  P(label | 2 left chars, 1 right char) → (1 left, 1 right) → (2 left) →
  (1 left), label ∈ {none, 、, 。}, trained on punctuated text;
* **acoustic**: the pause between the tokens around the boundary
  (sherpa token start times), added as a log-odds bonus.

The model is a small TSV count table (``order\\tkey\\tn_none\\tn_comma\\tn_period``)
so the native C ABI reads the same file. The shipped table is trained on
Common Voice ja sentences (CC0), excluding evaluation rows.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

PUNCT_LABELS = ("", "、", "。")
_STRIP = set("、。，,．.！!？?「」『』・…　 ")
_ORDERS = ("L2R1", "L1R1", "L2", "L1")
# Sentence-end model: left context → [inner occurrences, 0, sentence ends].
_END_ORDERS = ("E3", "E2", "E1")


def _end_contexts(left: str) -> list[tuple[str, str]]:
    return [("E3", left[-3:]), ("E2", left[-2:]), ("E1", left[-1:])]


def _contexts(left: str, right: str) -> list[tuple[str, str]]:
    l2 = left[-2:] if len(left) >= 2 else "^" + left[-1:]
    l1 = left[-1:]
    r1 = right[:1] or "$"
    return [("L2R1", f"{l2}|{r1}"), ("L1R1", f"{l1}|{r1}"), ("L2", l2), ("L1", l1)]


def _boundaries(text: str) -> tuple[str, list[int]]:
    """Strip punctuation; label[i] = punct after plain char i (0/1/2)."""
    chars: list[str] = []
    labels: list[int] = []
    for ch in text:
        if ch in _STRIP:
            if chars:
                if ch in "、，,":
                    labels[-1] = max(labels[-1], 1)
                elif ch in "。．.！!？?":
                    labels[-1] = 2
            continue
        chars.append(ch)
        labels.append(0)
    return "".join(chars), labels


@dataclass
class PunctModel:
    tables: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    prior: list[float] = field(default_factory=lambda: [0.9, 0.08, 0.02])
    min_count: int = 2
    alpha: float = 2.0
    # Decision parameters tuned on a dev split (JSUT 150 + CV 100 + Reazon
    # 100 utterances; inner 。 on 2-sentence pairs). See docs/PHASE14.
    comma_threshold: float = -2.0  # log-odds (prior ≈ 2.6 % commas)
    pause_weight: float = 3.0  # log-odds per second of pause beyond pause_floor
    pause_floor: float = 0.15
    # Inner sentence end: P(end | left) log-odds + pause bonus > threshold.
    period_threshold: float = 2.0
    period_pause_weight: float = 10.0
    period_pause_floor: float = 0.25
    end_prior: float = 0.05
    # Utterance-final mark: VAD often cuts mid-sentence (0.25 s pause), so
    # a piece ending in a non-final form gets 「、」 instead of 「。」.
    final_period_threshold: float = -4.0  # log-odds of P(end)
    # ... and only with this much evidence (occurrences of the context).
    final_min_evidence: int = 30
    final_comma: bool = True
    # At a commit cut: end mark only if log P(end)/P(cont) > this.
    cut_end_threshold: float = -4.0

    # -- training / io ------------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], *, prune: int = 2, **kw) -> "PunctModel":
        tables: dict[str, dict[str, list[int]]] = {
            o: defaultdict(lambda: [0, 0, 0]) for o in (*_ORDERS, *_END_ORDERS)
        }
        totals = [0, 0, 0]
        for text in texts:
            plain, labels = _boundaries(text)
            # Inner boundaries only (utterance end is the rule's job).
            for i in range(len(plain) - 1):
                lab = labels[i]
                totals[lab] += 1
                for order, key in _contexts(plain[: i + 1], plain[i + 1 :]):
                    tables[order][key][lab] += 1
                for order, key in _end_contexts(plain[: i + 1]):
                    tables[order][key][2 if lab == 2 else 0] += 1
            # Every training sentence end is a sentence end.
            if plain:
                for order, key in _end_contexts(plain):
                    tables[order][key][2] += 1
        pruned = {
            o: {k: v for k, v in t.items() if sum(v) >= prune or v[1] or v[2]}
            for o, t in tables.items()
        }
        n = float(sum(totals)) or 1.0
        return cls(tables=pruned, prior=[t / n for t in totals], **kw)

    def save(self, path: str | Path) -> None:
        lines = [f"#prior\t{self.prior[0]:.6f}\t{self.prior[1]:.6f}\t{self.prior[2]:.6f}"]
        for order in (*_ORDERS, *_END_ORDERS):
            for key in sorted(self.tables.get(order, {})):
                c = self.tables[order][key]
                lines.append(f"{order}\t{key}\t{c[0]}\t{c[1]}\t{c[2]}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, **kw) -> "PunctModel":
        tables: dict[str, dict[str, list[int]]] = {o: {} for o in (*_ORDERS, *_END_ORDERS)}
        prior = [0.9, 0.08, 0.02]
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            parts = line.split("\t")
            if parts[0] == "#prior":
                prior = [float(x) for x in parts[1:4]]
            elif parts[0] in tables and len(parts) == 5:
                tables[parts[0]][parts[1]] = [int(parts[2]), int(parts[3]), int(parts[4])]
        return cls(tables=tables, prior=prior, **kw)

    # -- inference ----------------------------------------------------------
    def probs(self, left: str, right: str) -> list[float]:
        """Backed-off, prior-smoothed label distribution at one boundary."""
        p = list(self.prior)
        # Lowest order first; each higher order refines the estimate.
        for order, key in reversed(_contexts(left, right)):
            c = self.tables.get(order, {}).get(key)
            if not c or sum(c) < self.min_count:
                continue
            n = float(sum(c))
            p = [(c[k] + self.alpha * p[k]) / (n + self.alpha) for k in range(3)]
        return p

    def end_prob(self, left: str) -> float:
        """P(sentence ends after ``left``), backed off E1 → E2 → E3."""
        return self._end_prob(left)[0]

    def _end_prob(self, left: str) -> tuple[float, int]:
        """(probability, occurrences of the most specific context used)."""
        p = self.end_prior
        evidence = 0
        for order, key in reversed(_end_contexts(left)):
            c = self.tables.get(order, {}).get(key)
            if not c or sum(c) < self.min_count:
                continue
            n = float(c[0] + c[2])
            p = (c[2] + self.alpha * p) / (n + self.alpha)
            evidence = int(n)
        return p, evidence

    def punctuate(
        self,
        text: str,
        char_times: Optional[Sequence[float]] = None,
        *,
        final: bool = True,
        cut: bool = False,
    ) -> str:
        """Insert 、/。 inside ``text``; ``char_times`` = start time per char.

        ``cut``: the text stops at a commit cut, not a pause — add the end
        mark only when the end model favours a sentence end.
        """
        from .textpost import punctuate_rule

        plain = "".join(ch for ch in text if ch not in _STRIP)
        if not plain:
            return text.strip()
        out: list[str] = []
        last_mark = -10
        for i, ch in enumerate(plain):
            out.append(ch)
            if i >= len(plain) - 1:
                break
            # No mark right after the start / right before the end / twice.
            if i < 1 or len(plain) - 1 - i < 2 or i - last_mark < 2:
                continue
            p = self.probs(plain[: i + 1], plain[i + 1 :])
            gap = 0.0
            if char_times is not None and i + 1 < len(char_times):
                gap = float(char_times[i + 1]) - float(char_times[i])
            lo_c = math.log(max(p[1], 1e-6) / max(p[0], 1e-6))
            lo_c += self.pause_weight * max(0.0, gap - self.pause_floor)
            pe = self.end_prob(plain[: i + 1])
            lo_p = math.log(max(pe, 1e-6) / max(1.0 - pe, 1e-6))
            lo_p += self.period_pause_weight * max(0.0, gap - self.period_pause_floor)
            if lo_p > self.period_threshold:
                out.append("。")
                last_mark = i
            elif lo_c > self.comma_threshold:
                out.append("、")
                last_mark = i
        result = "".join(out)
        if not final:
            return result
        if cut:
            pe, _ = self._end_prob(plain)
            lo = math.log(max(pe, 1e-6) / max(1.0 - pe, 1e-6))
            return punctuate_rule(result) if lo > self.cut_end_threshold else result
        ruled = punctuate_rule(result)
        if not self.final_comma or ruled.endswith("？"):
            return ruled
        pe, evidence = self._end_prob(plain)
        lo = math.log(max(pe, 1e-6) / max(1.0 - pe, 1e-6))
        if evidence >= self.final_min_evidence and lo <= self.final_period_threshold:
            return result + "、"  # clearly mid-sentence (VAD cut at a pause)
        return ruled


def char_start_times(tokens: Sequence[str], timestamps: Sequence[float]) -> list[float]:
    """Per-character start time from sherpa token starts (chars share a token)."""
    times: list[float] = []
    for tok, t in zip(tokens, timestamps):
        for ch in tok:
            if ch not in _STRIP and not ch.isspace():
                times.append(float(t))
    return times


# ---------------------------------------------------------------------------
# Phase 18: hashed-feature log-linear model (conversation / meetings)
# ---------------------------------------------------------------------------
_LL_DROP = set("、。，,．.！!？?「」『』・…　 \t\r\n")


def _fnv(feature: str, buckets: int) -> int:
    h = 2166136261
    for b in feature.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h & (buckets - 1)


def _cls(c: str) -> str:
    o = ord(c)
    if c in "^$":
        return c
    if 0x3041 <= o <= 0x3096:
        return "H"
    if 0x30A1 <= o <= 0x30FA or o == 0x30FC:
        return "K"
    if 0x4E00 <= o <= 0x9FFF or c in "々〆ヶ":
        return "C"
    if "a" <= c <= "z" or "A" <= c <= "Z" or 0xFF21 <= o <= 0xFF3A or 0xFF41 <= o <= 0xFF5A:
        return "A"
    if "0" <= c <= "9" or 0xFF10 <= o <= 0xFF19:
        return "D"
    return "O"


def _left(s: str, end: int, k: int) -> str:
    return "^" * max(0, k - end) + s[max(0, end - k) : end]


def _right(s: str, start: int, k: int) -> str:
    r = s[start : start + k]
    return r + "$" * (k - len(r))


def ll_boundaries(text: str) -> tuple[str, list[int]]:
    """Plain chars + labels (0 none, 1 、, 2 。/！, 3 ？) after each char."""
    plain: list[str] = []
    labels: list[int] = []
    for c in text:
        if c in _LL_DROP:
            if labels:
                if c in "？?":
                    labels[-1] = 3
                elif c in "。．.！!":
                    labels[-1] = 3 if labels[-1] == 3 else max(2, labels[-1])
                elif c in "、，,":
                    labels[-1] = max(labels[-1], 1)
            continue
        plain.append(c)
        labels.append(0)
    return "".join(plain), labels


def ll_inner_features(s: str, i: int, buckets: int) -> list[int]:
    e = i + 1
    l1, l2, l3, l4 = (_left(s, e, k) for k in (1, 2, 3, 4))
    r1, r2, r3 = (_right(s, e, k) for k in (1, 2, 3))
    feats = [
        "b",
        "l1=" + l1, "l2=" + l2, "l3=" + l3, "l4=" + l4,
        "r1=" + r1, "r2=" + r2, "r3=" + r3,
        f"l1r1={l1}|{r1}", f"l2r1={l2}|{r1}", f"l1r2={l1}|{r2}",
        f"l2r2={l2}|{r2}", f"l3r1={l3}|{r1}",
        "t=" + "".join(map(_cls, l3)) + "|" + "".join(map(_cls, r2)),
        f"p={min(e, 8)}",
        f"q={min(len(s) - e, 8)}",
    ]
    return [_fnv(f, buckets) for f in feats]


def ll_end_features(s: str, buckets: int) -> list[int]:
    n = len(s)
    feats = ["Eb"] + [f"e{k}=" + _left(s, n, k) for k in range(1, 6)]
    feats += ["et=" + "".join(map(_cls, _left(s, n, 4))), f"en={min(n, 12)}"]
    return [_fnv(f, buckets) for f in feats]


def _log_softmax(z: list[float]) -> list[float]:
    m = max(z)
    ls = m + math.log(sum(math.exp(x - m) for x in z))
    return [x - ls for x in z]


@dataclass
class LogLinearPunct:
    """Python reference of src/punct_loglinear.cpp (identical decisions).

    Inner boundary classes {none, 、, 。, ？}; end classes {。, ？, cont}.
    Same ``punctuate`` / ``_end_prob`` API as :class:`PunctModel`.
    """

    inner: object = None  # float32 [buckets, 4]
    end: object = None  # float32 [buckets, 3]
    buckets: int = 1 << 18
    # Tuned on the dev splits (dialogue / Wikipedia / CV text + JSUT / CV /
    # Reazon ASR output with token times); docs/PHASE18.
    comma_threshold: float = -1.5
    # ReazonSpeech sessions (docs/REAZON_EVAL.md): 1.0 / 16 put 「。」 at
    # mid-sentence pauses (precision 55 %); 5.0 / 8 → 77 %, recall kept.
    period_threshold: float = 5.0
    pause_weight: float = 9.0
    pause_floor: float = 0.15
    period_pause_weight: float = 8.0
    period_pause_floor: float = 0.25
    question_bias: float = 1.5
    final_question_threshold: float = 0.5
    final_cont_threshold: float = 18.0
    final_comma: bool = True
    min_gap: int = 2
    # At a commit cut: end mark only if log P(end)/P(cont) > this.
    cut_end_threshold: float = -4.0
    # A sentence end inside a final needs this much model evidence before the
    # pause bonus (log-odds of 。/？ vs none); -inf = off. The BiGRU ensemble
    # sets -3: a long pause alone must not end a sentence after は / が (docs/PUNCT_NN.md).
    period_min_logodds: float = float("-inf")

    @classmethod
    def load(cls, path: str | Path, **kw) -> "LogLinearPunct":
        """Dense float16 file: b"PUNCTLL1", uint32 buckets, inner, end."""
        import numpy as np

        raw = Path(path).read_bytes()
        if raw[:8] != b"PUNCTLL1":
            raise ValueError(f"not a loglinear punctuation model: {path}")
        b = int(np.frombuffer(raw, "<u4", 1, 8)[0])
        if b == 0 or b & (b - 1):
            raise ValueError(f"bad bucket count in {path}")
        inner = np.frombuffer(raw, "<f2", b * 4, 12).astype(np.float32).reshape(b, 4)
        end = np.frombuffer(raw, "<f2", b * 3, 12 + b * 8).astype(np.float32).reshape(b, 3)
        return cls(inner=inner, end=end, buckets=b, **kw)

    def _scores(self, table, feats: list[int], k: int) -> list[float]:  # noqa: ANN001
        import numpy as np

        z = np.zeros(k, dtype=np.float32)
        for h in feats:  # same accumulation order as the C++ (float32)
            z += table[h]
        return _log_softmax([float(x) for x in z])

    def inner_logprobs(self, s: str, i: int) -> list[float]:
        return self._scores(self.inner, ll_inner_features(s, i, self.buckets), 4)

    def end_logprobs(self, s: str) -> list[float]:
        return self._scores(self.end, ll_end_features(s, self.buckets), 3)

    def _end_prob(self, left: str) -> tuple[float, int]:
        """(P(sentence end), evidence) — evidence is not tracked: 1 << 30."""
        le = self.end_logprobs(left)
        return math.exp(le[0]) + math.exp(le[1]), 1 << 30

    def end_prob(self, left: str) -> float:
        return self._end_prob(left)[0]

    def punctuate(
        self,
        text: str,
        char_times: Optional[Sequence[float]] = None,
        *,
        final: bool = True,
        cut: bool = False,
    ) -> str:
        plain, _ = ll_boundaries(text)
        n = len(plain)
        if n == 0:
            return text.strip(" \t\r\n")  # C++ TrimAscii
        out: list[str] = []
        last = -10
        for i, ch in enumerate(plain):
            out.append(ch)
            if i >= n - 1:
                break
            if i < 1 or n - 1 - i < self.min_gap or i - last < self.min_gap:
                continue
            lp = self.inner_logprobs(plain, i)
            gap = 0.0
            if char_times is not None and i + 1 < len(char_times):
                gap = float(_f32(char_times[i + 1])) - float(_f32(char_times[i]))
            lo_c = lp[1] - lp[0] + self.pause_weight * max(0.0, gap - self.pause_floor)
            bonus = self.period_pause_weight * max(0.0, gap - self.period_pause_floor)
            lo_p = lp[2] - lp[0] + bonus
            lo_q = lp[3] - lp[0] + bonus + self.question_bias
            if max(lo_p, lo_q) - bonus > self.period_min_logodds and max(lo_p, lo_q) > self.period_threshold:
                out.append("？" if lo_q > lo_p else "。")
                last = i
            elif lo_c > self.comma_threshold:
                out.append("、")
                last = i
        if not final or n == 0:
            return "".join(out)
        le = self.end_logprobs(plain)
        m = max(le[0], le[1])
        lend = m + math.log(math.exp(le[0] - m) + math.exp(le[1] - m))
        from .textpost import _QUESTION_TAIL

        if cut and lend - le[2] <= self.cut_end_threshold:
            return "".join(out)  # mid-sentence cut: the next final continues
        if not cut and self.final_comma and le[2] - lend > self.final_cont_threshold:
            out.append("、")
        elif le[1] - le[0] > self.final_question_threshold or _QUESTION_TAIL.search(plain):
            out.append("？")  # model, or the suite question-tail rule
        else:
            out.append("。")
        return "".join(out)


# ---------------------------------------------------------------------------
# BiGRU model ("PUNCTGR1", scripts/train_punct_nn.py + export_punct_gru.py)
# and the ensemble with the log-linear model (docs/PUNCT_NN.md)
# ---------------------------------------------------------------------------
GRU_MAGIC = b"PUNCTGR1"
GRU_PARAM_KEYS = ("comma_threshold", "period_threshold", "pause_weight", "period_pause_weight",
                  "question_bias", "final_cont_threshold", "final_question_threshold")


class GruScores:
    """numpy reference of the C++ BiGRU (src/punct_loglinear.cpp GruRun / Scores)."""

    def __init__(self, path: str | Path) -> None:
        import numpy as np

        raw = Path(path).read_bytes()
        if raw[:8] != GRU_MAGIC:
            raise ValueError(f"not a BiGRU punctuation model: {path}")
        V, E, H = (int(x) for x in np.frombuffer(raw, "<u4", 3, 8))
        off = 20
        cps = np.frombuffer(raw, "<u4", V, off)
        off += 4 * V
        self.params = dict(zip(GRU_PARAM_KEYS, (float(x) for x in np.frombuffer(raw, "<f8", 7, off))))
        off += 56
        self.stoi = {int(c): i for i, c in enumerate(cps) if c}

        def take(*shape):
            nonlocal off
            n = int(np.prod(shape))
            a = np.frombuffer(raw, "<f2", n, off).astype(np.float32).reshape(shape)
            off += 2 * n
            return a

        self.emb, self.W, self.R, self.B = take(V, E), take(2, 3 * H, E), take(2, 3 * H, H), take(2, 6 * H)
        self.iw, self.ib, self.ew, self.eb = take(2 * H, 4), take(4), take(H, 3), take(3)
        self.H = H

    def _dir(self, x, d: int):  # noqa: ANN001, ANN202
        import numpy as np

        H = self.H
        W, R, Wb, Rb = self.W[d], self.R[d], self.B[d, : 3 * H], self.B[d, 3 * H :]
        h = np.zeros(H, np.float32)
        out = np.zeros((len(x), H), np.float32)
        for t in (range(len(x)) if d == 0 else range(len(x) - 1, -1, -1)):
            gx = W @ x[t] + Wb
            gh = R @ h + Rb
            z = np.float32(1) / (np.float32(1) + np.exp(-(gx[:H] + gh[:H])))
            r = np.float32(1) / (np.float32(1) + np.exp(-(gx[H : 2 * H] + gh[H : 2 * H])))
            n = np.tanh(gx[2 * H :] + r * gh[2 * H :])
            h = ((np.float32(1) - z) * n + z * h).astype(np.float32)
            out[t] = h
        return out

    def run(self, s: str, backward: bool = True):  # noqa: ANN201
        """(inner [n, 4], end [n, 3]) log-probs (float64)."""
        import numpy as np

        x = self.emb[[self.stoi.get(ord(c), 1) for c in s]]
        fw = self._dir(x, 0)
        end = fw @ self.ew + self.eb
        inner = None
        if backward:
            bw = self._dir(x, 1)
            bw_next = np.vstack([bw[1:], np.zeros((1, self.H), np.float32)])
            inner = np.hstack([fw, bw_next]) @ self.iw + self.ib

        def lsm(z):  # noqa: ANN001, ANN202
            z = z.astype(np.float64)
            m = z.max(-1, keepdims=True)
            return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))

        return (lsm(inner) if inner is not None else None), lsm(end)


@dataclass
class GruPunct(LogLinearPunct):
    """BiGRU alone, or mixed with a log-linear model (``base``): the mean of
    the two log-probabilities, renormalized (C++ PunctModelNative)."""

    gru: object = None
    base: Optional[LogLinearPunct] = None
    weight: float = 0.5  # of the log-linear model
    period_min_logodds: float = -3.0
    _cache: tuple = (None, None, None)

    def _mix(self, a: list[float], b: list[float]) -> list[float]:
        if self.base is None:
            return list(a)
        z = [self.weight * x + (1.0 - self.weight) * y for x, y in zip(b, a)]
        m = max(z)
        ls = m + math.log(sum(math.exp(v - m) for v in z))
        return [v - ls for v in z]

    def _gru_scores(self, s: str):  # noqa: ANN202
        c = self._cache
        if c[0] != s:
            inner, end = self.gru.run(s)
            c = (s, inner, end)
            self._cache = c
        return c

    def inner_logprobs(self, s: str, i: int) -> list[float]:
        g = [float(x) for x in self._gru_scores(s)[1][i]]
        return self._mix(g, LogLinearPunct.inner_logprobs(self.base, s, i) if self.base else g)

    def end_logprobs(self, s: str) -> list[float]:
        _, end = self.gru.run(s, backward=False)
        g = [float(x) for x in end[len(s) - 1]]
        return self._mix(g, LogLinearPunct.end_logprobs(self.base, s) if self.base else g)

    def _end_prob(self, left: str) -> tuple[float, int]:
        """sentence_commit keeps the log-linear model alone (C++ PunctModelNative::EndProb)."""
        if self.base is not None:
            return self.base._end_prob(left)
        return super()._end_prob(left)


def load_punct_model(path: str | Path, nn_path: str | Path | None = None, **kw):  # noqa: ANN201
    """Count table (Phase 14), log-linear (Phase 18) or BiGRU model, by magic.

    ``nn_path``: a BiGRU model mixed with the log-linear one (its decision
    parameters are the ensemble's; docs/PUNCT_NN.md). Ignored when missing.
    """
    with open(path, "rb") as fh:
        magic = fh.read(8)
    if magic == GRU_MAGIC:
        g = GruScores(path)
        return GruPunct(gru=g, **{**g.params, **kw})
    if magic == b"PUNCTLL1":
        base = LogLinearPunct.load(path, **kw)
        if nn_path and Path(nn_path).is_file():
            g = GruScores(nn_path)
            return GruPunct(gru=g, base=base, **{**g.params, **kw})
        return base
    return PunctModel.load(path, **kw)


def _f32(x: float) -> float:
    import numpy as np

    return float(np.float32(x))
