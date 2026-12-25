"""Text post-processing: dictionary, hotwords, punctuation, numerals."""

from __future__ import annotations

import time
from typing import Optional


def load_token_chars(tokens_path: str) -> set[str]:
    """Single-character symbols of a cjkchar tokens.txt (hotword filter)."""
    chars: set[str] = set()
    try:
        with open(tokens_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").rsplit(None, 1)
                sym = parts[0] if len(parts) == 2 else ""
                if len(sym) == 1:
                    chars.add(sym)
    except OSError:
        pass
    return chars


def hotword_phrase(term: str) -> str:
    """Hotword line text sherpa's cjkchar encoder can map to tokens.

    sherpa splits CJK characters itself but keeps a run of Latin letters /
    digits as one word ("Kubernetes"), which is not a token of the JA
    model (only single letters are) — and one unknown word made sherpa
    skip the **whole** hotword list. Terms with ASCII letters / digits are
    therefore written letter by letter ("K u b e r n e t e s").
    """
    if any(c.isascii() and c.isalnum() for c in term):
        return " ".join(c for c in term if not c.isspace())
    return "".join(" " if c.isspace() else c for c in term)  # one phrase per line


def _new_transcript():  # noqa: ANN202
    from ..transcript import TranscriptStore

    return TranscriptStore()


def _char_stamps(raw_text: str, char_times, t0: float) -> list[dict]:  # noqa: ANN001
    """[{"c": char, "t": absolute start}] for raw_text minus punctuation."""
    if not char_times:
        return []
    from ..punct_model import _STRIP

    chars = [c for c in raw_text if c not in _STRIP and not c.isspace()]
    if len(chars) != len(char_times):
        return []
    return [{"c": c, "t": t0 + float(t)} for c, t in zip(chars, char_times)]



class TextMixin:
    """Dictionary / hotword / punctuation helpers of the streaming engine."""

    def _load_dictionary(self) -> None:
        path = self.config.dictionary_path
        if not path:
            return
        try:
            from ..textpost import TermDictionary

            self._dictionary = TermDictionary.load(path)
        except Exception as exc:  # noqa: BLE001 — keep raw text
            self._emit(
                {"type": "metrics", "text": "dictionary_failed", "warning": str(exc)}
            )

    def _build_hotwords(self) -> str:
        """Dictionary terms the recognizer can spell → ``term :score`` lines.

        The score is the entry's ``boost`` or ``hotwords_score`` scaled by
        term length (short terms collide with everyday words).
        """
        d = self._dictionary
        base = float(self.config.hotwords_score)
        if d is None or base <= 0:
            return ""
        vocab = load_token_chars(self.config.tokens)
        lines = []
        for term in d.terms:  # type: ignore[attr-defined]
            upper = "".join(chr(ord(c) - 32) if "a" <= c <= "z" else c for c in term)
            for t in (term, upper):
                if vocab and all(c in vocab for c in t if not c.isspace()):
                    score = d.hotword_score(term, base)  # type: ignore[attr-defined]
                    lines.append(f"{hotword_phrase(t)} :{score:.3g}")
                    break
        return "\n".join(lines)

    def _load_punct_model(self) -> None:
        mode = (self.config.punctuation or "off").lower()
        if mode != "model":
            return
        try:
            from ..punct_model import load_punct_model

            self._punct_model = load_punct_model(self.config.punct_model_path,
                                                 getattr(self.config, "punct_nn_model_path", "") or None)
            self._punct_model.cut_end_threshold = float(  # type: ignore[attr-defined]
                self.config.punct_cut_end_threshold
            )
        except Exception as exc:  # noqa: BLE001 — fall back to the rule
            self._punct_model = None
            self._emit(
                {"type": "metrics", "text": "punct_model_missing", "warning": str(exc)}
            )

    def _apply_dictionary(self, text: str, edits: Optional[list]) -> str:
        if self._dictionary is None:
            return text
        if edits is None:
            return self._dictionary.apply(text)  # type: ignore[attr-defined]
        text, made = self._dictionary.apply_traced(text)  # type: ignore[attr-defined]
        edits.extend(made)
        return text

    def _postprocess_text(
        self,
        text: str,
        char_times: Optional[list[float]] = None,
        *,
        cut_end: bool = False,
        edits: Optional[list] = None,
    ) -> str:
        """Punctuation → term dictionary → numerals (finals).

        ``edits``: when given, the dictionary replacements are appended
        (``TermDictionary.apply_traced``; LLM interface).

        ``cut_end``: the final stops at a commit cut / speaker change, not at
        a pause, so the sentence-end mark is only added when the model says
        the sentence ended (``punct_cut_end_threshold``); otherwise every
        cut showed up as 「ありが。とう。」 once finals were concatenated.
        """
        from ..textpost import convert_numerals, punctuate_rule

        mode = (self.config.punctuation or "off").lower()
        t0 = time.perf_counter()
        try:
            if mode == "model" and self._punct_model is not None:
                # Punctuate the raw ASR text (char times align with it), then
                # apply the dictionary.
                text = self._punct_model.punctuate(  # type: ignore[attr-defined]
                    text, char_times, cut=cut_end
                )
                text = self._apply_dictionary(text, edits)
            else:
                text = self._apply_dictionary(text, edits)
                if mode in ("rule", "model") and not cut_end:
                    text = punctuate_rule(text)
            return convert_numerals(text, self.config.numerals)
        finally:
            self.metrics.add_punctuation_wall(time.perf_counter() - t0)
