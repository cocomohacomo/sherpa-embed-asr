"""Light adaptive input conditioning before VAD + Zipformer (docs/AUDIO_CONDITIONING.md).

Python reference of src/audio_conditioning.cpp (same formulas, same order of
operations; tests compare the two). Analysis is separate from correction:
the signal is only changed where the analysis finds a reason.

Per sample, with no added latency:

* high-pass: 2nd-order Butterworth at ``hpf_hz`` (RBJ biquad, direct form
  I in double) — removes DC, rumble and most mains hum;
* notch (off by default: it did not help, docs §3): 50 / 60 Hz and two
  harmonics, Q 30, engaged only while hum is measured;
* gain: the current gain, clipped to full scale.

Per 10 ms block (decisions apply from the next sample on):

* level analysis on the high-passed block: noise floor (fast down, 0.5 dB/s
  up), peak envelope (instant up, 2 dB/s down), active speech = frames 12 dB
  over the floor and within 25 dB of the peak, its level a power average;
* gain only for clearly quiet speech: on below ``gain_below_dbfs`` (clean
  speech is about -27 dBFS), off above ``gain_release_dbfs``, toward
  ``target_dbfs``, at most ``max_gain_db``, 0.1 dB per block at most,
  updated on speech frames only, never below 0 dB;
* hum on non-speech frames (512-sample window, Goertzel at f, 2f, 3f
  against the window power) — reported, and drives the notch when on;
* clipping: samples at full scale counted (a quality flag), not repaired.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SR = 16000
BLOCK = 160  # 10 ms
HUM_WIN = 512


@dataclass
class ConditioningParams:
    hpf_hz: float = 60.0              # 0 = off
    gain: bool = True
    gain_below_dbfs: float = -35.0    # raise only speech quieter than this
    gain_release_dbfs: float = -32.0  # ... until it is louder than this
    target_dbfs: float = -28.0        # active speech level to raise toward
    max_gain_db: float = 20.0
    notch: bool = False
    notch_q: float = 30.0
    hum_ratio: float = 0.5            # hum power / window power on non-speech frames
    hum_min_dbfs: float = -60.0       # and the hum itself at least this
    hum_on_sec: float = 1.0           # non-speech time with hum before it counts
    hum_off_sec: float = 3.0          # ... and without it before it stops counting


def _biquad_hp(fc: float, q: float = 1 / math.sqrt(2)) -> tuple[tuple, tuple]:
    w0 = 2 * math.pi * fc / SR
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2 * q)
    a0 = 1 + alpha
    return ((1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0), (-2 * c / a0, (1 - alpha) / a0)


def _biquad_notch(f0: float, q: float) -> tuple[tuple, tuple]:
    w0 = 2 * math.pi * f0 / SR
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2 * q)
    a0 = 1 + alpha
    return (1 / a0, -2 * c / a0, 1 / a0), (-2 * c / a0, (1 - alpha) / a0)


class _Biquad:
    """Direct form I, double precision, state carried across calls."""

    def __init__(self, coefs) -> None:
        from scipy.signal import lfilter_zi  # noqa: F401  (scipy present)

        (self.b0, self.b1, self.b2), (self.a1, self.a2) = coefs
        self.zi = np.zeros(2)

    def run(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        y, self.zi = lfilter([self.b0, self.b1, self.b2], [1.0, self.a1, self.a2], x, zi=self.zi)
        return y


def goertzel_power(x: np.ndarray, f: float) -> float:
    """Mean-square amplitude of the f component (a sine of amplitude A -> A^2 / 2)."""
    n = np.arange(x.size)
    z = np.dot(x, np.exp(-2j * math.pi * f / SR * n))
    return float(2 * abs(z) ** 2 / (x.size ** 2))


class AudioConditioner:
    """Streaming: process() returns as many samples as it gets (no latency)."""

    def __init__(self, p: ConditioningParams | None = None) -> None:
        self.p = p or ConditioningParams()
        self.hpf = _Biquad(_biquad_hp(self.p.hpf_hz)) if self.p.hpf_hz > 0 else None
        self.notches: list[_Biquad] = []
        self.gain_db = 0.0
        self.gain_on = False
        self.noise_db = -90.0
        self.peak_db = -90.0
        self.speech_e = 1e-9
        self.speech_db = -90.0
        self.hum_hz = 0.0          # measured hum (0 = none)
        self.hum_seen = {50.0: 0.0, 60.0: 0.0}
        self.hum_gone = 0.0
        self.clipped = 0
        self.frames = 0
        self.speech_frames = 0
        self._raw = np.zeros(0)
        self._hp = np.zeros(0)
        self._win = np.zeros(0)

    # ------------------------------------------------------------- analysis
    def _analyse(self, raw: np.ndarray, hp: np.ndarray) -> None:
        p = self.p
        self.frames += 1
        self.clipped += int(np.count_nonzero(np.abs(raw) >= 0.999))
        e = float(np.mean(hp * hp)) + 1e-12
        db = 10 * math.log10(e)
        self.noise_db = db if self.frames == 1 or db < self.noise_db else self.noise_db + 0.005
        self.peak_db = db if db > self.peak_db else self.peak_db - 0.02
        speech = db > self.noise_db + 12.0 and db > self.peak_db - 25.0 and db > -75.0
        if speech:
            self.speech_frames += 1
            self.speech_e = e if self.speech_frames == 1 else 0.98 * self.speech_e + 0.02 * e
            self.speech_db = 10 * math.log10(self.speech_e)
        self._win = np.concatenate([self._win, hp])[-HUM_WIN:]
        if not speech and self._win.size == HUM_WIN:
            self._hum(self._win)
        if p.gain and speech and self.speech_frames >= 100:
            if self.speech_db < p.gain_below_dbfs:
                self.gain_on = True
            elif self.speech_db > p.gain_release_dbfs:
                self.gain_on = False
            want = min(p.max_gain_db, max(0.0, p.target_dbfs - self.speech_db)) if self.gain_on else 0.0
            self.gain_db += max(-0.1, min(0.1, want - self.gain_db))

    def _hum(self, w: np.ndarray) -> None:
        p = self.p
        total = float(np.mean(w * w)) + 1e-12
        best_f, best_h = 0.0, 0.0
        for f in (50.0, 60.0):
            h = sum(goertzel_power(w, f * k) for k in (1, 2, 3))
            if h > best_h:
                best_f, best_h = f, h
        hum = best_h / total >= p.hum_ratio and 10 * math.log10(best_h + 1e-12) >= p.hum_min_dbfs
        for f in self.hum_seen:
            self.hum_seen[f] = self.hum_seen[f] + 0.01 if (hum and f == best_f) else max(0.0, self.hum_seen[f] - 0.01)
        if self.hum_hz == 0.0:
            for f in (50.0, 60.0):
                if self.hum_seen[f] >= p.hum_on_sec:
                    self.hum_hz, self.hum_gone = f, 0.0
                    if p.notch:
                        self.notches = [_Biquad(_biquad_notch(f * k, p.notch_q)) for k in (1, 2, 3)]
                    break
        else:
            self.hum_gone = 0.0 if (hum and best_f == self.hum_hz) else self.hum_gone + 0.01
            if self.hum_gone >= p.hum_off_sec:
                self.hum_hz, self.hum_gone, self.notches = 0.0, 0.0, []

    # -------------------------------------------------------------- signal
    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(x.size, dtype=np.float32)
        i = 0
        while i < x.size:
            # up to the next block boundary: the decisions stay fixed inside
            n = min(x.size - i, BLOCK - self._raw.size)
            raw = x[i: i + n]
            hp = self.hpf.run(raw) if self.hpf else raw.copy()
            y = hp
            for nb in self.notches:
                y = nb.run(y)
            g = 10 ** (self.gain_db / 20)
            out[i: i + n] = np.clip(y * g, -1.0, 1.0)
            self._raw = np.concatenate([self._raw, raw])
            self._hp = np.concatenate([self._hp, hp])
            if self._raw.size == BLOCK:
                self._analyse(self._raw, self._hp)
                self._raw, self._hp = np.zeros(0), np.zeros(0)
            i += n
        return out

    def flush(self) -> np.ndarray:  # nothing held back
        return np.zeros(0, dtype=np.float32)


def condition(audio: np.ndarray, p: ConditioningParams | None = None) -> np.ndarray:
    return AudioConditioner(p).process(audio)
