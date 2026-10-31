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
    ) -> str:
        """Insert 、/。 inside ``text``; ``char_times`` = start time per char."""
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
