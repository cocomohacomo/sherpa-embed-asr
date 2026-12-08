"""ASR decode helpers (one OfflineRecognizer stream per call)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..metrics import WallTimer


class DecodeMixin:
    """Recognizer calls of the streaming engine (thread-safe, stateless)."""

    # Zipformer's conv front-end rejects < ~7 fbank frames
    # ("Invalid input shape {1,80}"); pad tiny pieces with silence.
    MIN_ASR_SEC = 0.3

    def _run_asr(self, audio: np.ndarray) -> tuple[str, float]:
        text, wall, _ = self._run_asr_full(audio)
        return text, wall

    def _run_asr_tokens(
        self, audio: np.ndarray
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """Decode → (text, wall, [(char, start time)]) for sentence commit."""
        text, wall, times = self._run_asr_full(audio)
        toks: list[tuple[str, float]] = []
        if times:
            from ..punct_model import _STRIP

            chars = [c for c in text if c not in _STRIP and not c.isspace()]
            if len(chars) == len(times):
                toks = list(zip(chars, times))
        return text, wall, toks

    def _run_asr_full(
        self, audio: np.ndarray
    ) -> tuple[str, float, Optional[list[float]]]:
        """Decode → (text, wall, per-character start times or None)."""
        return self._run_asr_detail(audio)[:3]

    def _run_asr_detail(
        self, audio: np.ndarray
    ) -> tuple[str, float, Optional[list[float]], Optional[list[tuple[str, float, Optional[float]]]]]:
        """Decode → (text, wall, char start times, [(token, start, logprob)]).

        Token starts are on the caller's audio clock (lead pad removed);
        ``None`` when the text was dropped or the model gives no tokens.
        """
        min_len = int(self.MIN_ASR_SEC * self.config.sample_rate)
        sr = float(self.config.sample_rate)
        lead_n = int(round(max(0.0, float(self.config.asr_lead_pad_sec)) * sr))
        lead = lead_n / sr
        tail_n = int(round(max(0.0, float(getattr(self.config, "asr_tail_pad_sec", 0.0))) * sr))
        body_n = max(audio.size, min_len)
        if lead_n > 0 or tail_n > 0 or body_n != audio.size:
            # One allocation for min-length, lead and tail padding (was up to three copies).
            padded = np.zeros(lead_n + body_n + tail_n, dtype=np.result_type(audio, np.float32))
            padded[lead_n:lead_n + audio.size] = audio
            audio = padded
        times: Optional[list[float]] = None
        tokens: Optional[list[tuple[str, float, Optional[float]]]] = None
        with WallTimer() as timer:
            try:
                stream = (
                    self._recognizer.create_stream(self._hotwords)
                    if self._hotwords
                    else self._recognizer.create_stream()
                )
                stream.accept_waveform(self.config.sample_rate, audio)
                self._recognizer.decode_stream(stream)
                result = stream.result
                text = result.text
                if self._is_unsure_short(text, result):
                    text = ""  # noise heard as a short word: drop it
                    result = None
                try:
                    if result is None:
                        raise ValueError("dropped")
                    from ..punct_model import char_start_times

                    toks, stamps = list(result.tokens), list(result.timestamps)
                    times = char_start_times(toks, stamps)
                    if times is not None and lead > 0.0:
                        # Back to the caller's audio clock (pad removed).
                        times = [max(0.0, t - lead) for t in times]
                    lps = list(getattr(result, "ys_log_probs", None) or [])
                    if len(stamps) == len(toks):
                        tokens = [
                            (tok, max(0.0, float(t) - lead), float(lps[i]) if i < len(lps) else None)
                            for i, (tok, t) in enumerate(zip(toks, stamps))
                        ]
                except Exception:  # noqa: BLE001 — model without timestamps
                    times = None
            except Exception as exc:  # noqa: BLE001 — never kill streaming
                text = ""
                self._emit(
                    {
                        "type": "metrics",
                        "text": "asr_decode_failed",
                        "warning": f"{type(exc).__name__}: {exc}",
                    }
                )
        return text, timer.elapsed, times, tokens

    def _is_unsure_short(self, text: str, result) -> bool:  # noqa: ANN001
        """Short output with a low mean token log-prob (noise, not speech)."""
        thr = self.config.short_text_min_logprob
        if thr is None or not text:
            return False
        from ..cer import normalize_for_cer

        if len(normalize_for_cer(text)) > int(self.config.short_text_max_chars):
            return False
        probs = list(getattr(result, "ys_log_probs", None) or [])
        if not probs:
            return False
        return float(np.mean(probs)) < float(thr)
