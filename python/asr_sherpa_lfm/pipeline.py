"""Silero VAD + JA Zipformer simulate-streaming (Python measurement path)."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .community1 import Community1OnlineLabeler, models_ready
from .diarization import DiarizationConfig, OnlineSpeakerClusterer
from .errors import (
    DIAGNOSTIC_CODES,
    Diagnostic,
    ModelLoadError,
    ModelNotReadyError,
)
from .events import SpeakerTurnMerger, TranscriptSegment, TurnOptions
from .metrics import RtfAccumulator, WallTimer, rss_bytes
from .polish import (
    STAGE_SUMMARIZE,
    Lfm3PolishWorker,
    PolishConfig,
    build_polish_worker,
    polish_wants_worker,
    resolve_stages,
)

EventCallback = Callable[[dict], None]


class PcmRing:
    """Bounded absolute-index float32 PCM ring (amortised O(1) append).

    Replaces the former ``list[float]`` ring whose ``ring[drop:]`` trim
    copied ~20 s of Python floats on every pushed chunk.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._buf = np.zeros(2 * self.capacity, dtype=np.float32)
        self._len = 0
        self.start = 0  # absolute sample index of _buf[0]

    @property
    def end(self) -> int:
        return self.start + self._len

    def __len__(self) -> int:
        return self._len

    def clear(self) -> None:
        self._len = 0
        self.start = 0

    def append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = int(chunk.size)
        if n >= self.capacity:
            self.start += self._len + n - self.capacity
            self._buf[: self.capacity] = chunk[-self.capacity :]
            self._len = self.capacity
            return
        if self._len + n > self._buf.size:
            keep = self.capacity - n
            drop = self._len - keep
            self._buf[:keep] = self._buf[drop : self._len]
            self.start += drop
            self._len = keep
        self._buf[self._len : self._len + n] = chunk
        self._len += n

    def slice(self, abs_start: int, abs_end: int) -> np.ndarray:
        """Copy of an absolute range, clipped to what is still retained."""
        lo = max(int(abs_start), self.start) - self.start
        hi = min(int(abs_end), self.end) - self.start
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self._buf[lo:hi].copy()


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


def _new_transcript():  # noqa: ANN202
    from .transcript import TranscriptStore

    return TranscriptStore()


def _char_stamps(raw_text: str, char_times, t0: float) -> list[dict]:  # noqa: ANN001
    """[{"c": char, "t": absolute start}] for raw_text minus punctuation."""
    if not char_times:
        return []
    from .punct_model import _STRIP

    chars = [c for c in raw_text if c not in _STRIP and not c.isspace()]
    if len(chars) != len(char_times):
        return []
    return [{"c": c, "t": t0 + float(t)} for c, t in zip(chars, char_times)]


def provider_base(provider: str) -> str:
    """Return the EP name before an optional ``:config`` suffix."""
    return provider.split(":", 1)[0].strip().lower()


def resolve_provider_string(provider: str, root: Path) -> str:
    """Keep ``openvino:config`` intact; make the config path absolute.

    sherpa-onnx parses ``provider:config-file`` itself (see session.cc
    ``SplitProviderAndConfig``). Callers must **not** strip the suffix.
    """
    base, sep, rest = provider.partition(":")
    if not sep or base.strip().lower() != "openvino":
        return provider
    cfg_path = Path(rest.strip().strip("\"'"))
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    return f"openvino:{cfg_path}"


@dataclass
class AsrHarnessConfig:
    """Mirrors native AsrConfig defaults (CPU default; OpenVINO opt-in)."""

    model_dir: str = (
        "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    )
    vad_model_path: str = "models/silero_vad.int8.onnx"
    vad_threshold: float = 0.35
    # Phase 15: 0.5 s (was 0.25): fewer mid-sentence VAD cuts → lower CER
    # (ReazonSpeech del+sub 0.055→0.046); early commit bounds latency.
    vad_min_silence_duration: float = 0.5
    vad_min_speech_duration: float = 0.1
    # Extra audio around each VAD segment (onset/offset clip guard).
    vad_speech_pad_sec: float = 0.35
    encoder: str = "encoder-epoch-99-avg-1.int8.onnx"
    decoder: str = "decoder-epoch-99-avg-1.onnx"
    joiner: str = "joiner-epoch-99-avg-1.int8.onnx"
    tokens: str = "tokens.txt"
    provider: str = "cpu"
    sample_rate: int = 16000
    num_threads_asr: int = 2
    max_speech_sec: float = 20.0
    rtf_warn_threshold: float = 1.2
    enable_diarization: bool = False
    # Product default: Phase8 embedding. community1 is opt-in
    # (config / --backend / ASR_DIARIZATION_BACKEND); see PHASE10.
    diarization_backend: str = "embedding"
    community1_model_dir: str = "models/diarization"
    # encoder_mean matches suite batch DER; community1 = masked pooling.
    community1_speaker_embedding: str = "encoder_mean"
    # 0 = unbounded for embedding backend; community1 hard-caps at 3.
    max_speakers: int = 0
    diarization_soft_cap: int = 32
    # Phase8 embedding default (0.35). community1 opt-in uses 0.2.
    # Calibrated for CAM++ (cosine scale differs from ERes2Net: 0.35/0.20).
    diarization_similarity: float = 0.45
    diarization_sticky_similarity: float = 0.30
    diarization_speaker_memory: int = 50
    diarization_gap_seconds: float = 2.5
    diarization_sticky_max_sec: float = 2.0
    diarization_relabel_threshold: float = 0.55
    diarization_relabel_micro_threshold: float = 0.7
    diarization_live_relabel_sec: float = 30.0
    # Phase 11: split VAD segments at speaker changes (embedding backend).
    diarization_change_detection: bool = True
    diarization_change_threshold: float = 0.35
    diarization_change_window_sec: float = 1.5
    diarization_change_hop_sec: float = 0.75
    diarization_min_piece_sec: float = 1.0
    # Phase 12: second simultaneous voice (overlap / overlapped aizuchi).
    diarization_overlap_detection: bool = True
    diarization_overlap_min_sim: float = 0.18
    diarization_overlap_margin: float = 0.30
    # Turn merging: keep the speaker's turn open across aizuchi.
    turn_absorb_backchannel: bool = True
    turn_backchannel_seconds: float = 1.0
    # Phase 14: 3D-Speaker CAM++ (Apache-2.0): EER 0.5 % vs 2.1 % and
    # 2.3x faster than ERes2Net-base on the real-voice eval (docs/PHASE14).
    embedding_model: str = (
        "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    )
    # Phase 12: pyannote segmentation-3.0 (NumPy; MIT) → overlap + aizuchi.
    # Missing file → feature off (no crash, reported on engine_ready).
    segmentation_model: str = (
        "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    )
    diarization_seg_overlap: bool = True
    diarization_seg_aizuchi: bool = True
    polish_level: str = "off"
    polish_residency: str = "lazy_unload"
    polish: PolishConfig = field(default_factory=PolishConfig)
    # Intermediate partial Offline decodes (UI); disable for CER RTF gate.
    emit_partials: bool = True
    # Phase 14: finalize the head of long utterances at pauses (latency).
    # 0 disables; Silero still hard-splits at max_speech_sec.
    early_commit_sec: float = 8.0
    early_commit_guard_sec: float = 1.0
    # A cut needs a 0.12 s stretch this many dB below the loud level (p90).
    early_commit_quiet_db: float = 35.0
    # Noise-adaptive pause test: required depth is also capped at this
    # fraction of the window's dynamic range (p90 - p5). In noise no
    # stretch is 35 dB down, so cuts were forced mid-sentence at 1.5x and
    # the multi-sentence final dropped words (docs/EARLY_COMMIT_NOISE.md).
    # Clean audio keeps the 35 dB rule. 0 = fixed dB only (<= this change).
    early_commit_quiet_rel: float = 0.5
    # Kanji numerals in finals / partials: "digits" (十八歳 → 18歳, keeps
    # idioms such as 十分・一方・万一) or "kanji" (raw ASR output).
    numerals: str = "digits"
    # Sentence-end mark at a commit cut only when log P(end)/P(continue)
    # exceeds this (python/C++ punctuation model).
    punct_cut_end_threshold: float = -4.0
    # Force a cut at the quietest point once the utterance reaches
    # factor x early_commit_sec even without a real pause (0 = never).
    early_commit_force_factor: float = 1.5
    # Phase 16: partial refresh cadence; "wall" (live) or "stream" (eval).
    partial_interval_sec: float = 0.2
    partial_clock: str = "wall"
    # Each partial re-decodes the whole open utterance, so a fixed cadence
    # costs O(length^2). > 0: the next partial also waits until the open
    # utterance is (1 + growth) x as long as at the previous partial, which
    # bounds partial work to ~(1 + 1/growth) x the final decode. 0 = off.
    partial_growth: float = 0.0
    # Wall clock (live): keep partial decodes to at most this share of wall
    # time — after a partial that took w seconds, wait w * (1/duty - 1).
    # Each partial re-decodes the whole open utterance (up to ~12 s), so on
    # a slow PC a fixed 0.2 s cadence ran back to back and starved capture /
    # finals. Fast PCs keep the 0.2 s cadence. 0 or >= 1 = off.
    partial_max_duty: float = 0.3
    # Noise heard as a word (「うん」「あっ」 in a pause): an ASR result of at
    # most ``short_text_max_chars`` characters whose mean token log-prob is
    # below this is dropped (real short speech is ~ -0.1; noise ~ -1).
    # None = off. docs/REAZON_EVAL.md (ReazonSpeech: fragments 39 → 19).
    short_text_min_logprob: Optional[float] = -0.5
    short_text_max_chars: int = 3
    # Zeros prepended to every ASR input (seconds). The JA Zipformer often
    # drops the first phrase of a VAD segment that starts right at speech;
    # 0.2-1.0 s cut deletions ~5x on JSUT (docs/ASR_LEAD_PAD.md). Character
    # times are shifted back, so diarization / punctuation are unaffected.
    asr_lead_pad_sec: float = 0.3
    # Phase 16: commit the open utterance at a short pause (>= 0.15 s,
    # below VAD min_silence) when the voice changes across it (needs the
    # embedding model; language independent). Meeting turns separated by
    # < 0.5 s otherwise wait for early_commit_sec.
    turn_commit: bool = True
    turn_commit_window_sec: float = 1.5
    turn_commit_threshold: float = 0.35
    turn_commit_pause_sec: float = 0.15
    turn_commit_guard_sec: float = 0.25
    # "piece" = decode every speaker piece separately (default again);
    # "segment" (Phase 17) = decode the utterance once and split the text by
    # character time. Sentence-final characters are time-stamped late, so
    # segment mode handed 「ます」 to the next speaker and, decoding across
    # speakers, dropped words in noise (docs/SPEAKER_SPLIT_PUNCT.md).
    asr_unit: str = "piece"
    # Phase 17: emit a speaker_relabel event (offline re-clustering of the
    # whole session) when the stream is flushed.
    relabel_on_flush: bool = True
    # Character start times lead the audio slightly; shift before assigning.
    asr_split_shift_sec: float = 0.0
    # Phase 16 (off: no gain measured, docs/PHASE16): commit at completed
    # sentences (needs partials + punct model).
    sentence_commit: bool = False
    sentence_commit_min_sec: float = 2.0
    sentence_commit_gap_sec: float = 0.40
    sentence_commit_guard_sec: float = 0.6
    sentence_commit_logodds: float = 2.0
    sentence_commit_min_evidence: int = 30
    # Phase 13: utterances decoded on a thread pool sharing one recognizer
    # (sherpa releases the GIL). 1 = serial; 0 = auto (cores-1, max 4).
    parallel_workers: int = 1
    # Text post-processing: "model" (pause-aware lexical 、/。, Phase 14),
    # "rule" (。/？ at utterance end only) or "off".
    punctuation: str = "model"
    # Phase 18 conversational model (CC BY-SA 4.0); punct_ja_cv.tsv = CC0 alt.
    punct_model_path: str = "configs/punct_ja_conv.bin"
    # Suite-format term dictionary JSON ([{term, aliases[]}]); "" = none.
    dictionary_path: str = ""
    # Phase 16: dictionary terms bias the decoder (hotwords; switches to
    # modified_beam_search). 0 = off (alias / fuzzy correction only).
    # Per-term score = boost, else this x length factor (0.3 / 0.6 / 1.0 for
    # 1 / 2 / >= 3 chars); beam 8 (16: +1 term hit, +17% ASR time).
    # docs/DICTIONARY.md. 1.5 / 4 before: 8 of 27 JSUT term hits.
    hotwords_score: float = 4.0
    max_active_paths: int = 8
    debug: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> "AsrHarnessConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        asr = data.get("asr", {})
        vad = data.get("vad", {})
        dia = data.get("diarization", {})
        polish_obj = data.get("polish", {})
        residency = str(
            data.get(
                "polish_residency",
                polish_obj.get("residency", cls.polish_residency)
                if isinstance(polish_obj, dict)
                else cls.polish_residency,
            )
        )
        model_dir = asr.get(
            "model_dir",
            cls.model_dir,
        )
        return cls(
            model_dir=model_dir,
            vad_model_path=vad.get("model", cls.vad_model_path),
            vad_threshold=float(
                vad.get("threshold", cls.vad_threshold)
            ),
            vad_min_silence_duration=float(
                vad.get(
                    "min_silence_duration",
                    cls.vad_min_silence_duration,
                )
            ),
            vad_min_speech_duration=float(
                vad.get(
                    "min_speech_duration",
                    cls.vad_min_speech_duration,
                )
            ),
            vad_speech_pad_sec=float(
                vad.get("speech_pad_sec", cls.vad_speech_pad_sec)
            ),
            encoder=asr.get("encoder", cls.encoder),
            decoder=asr.get("decoder", cls.decoder),
            joiner=asr.get("joiner", cls.joiner),
            tokens=asr.get("tokens", cls.tokens),
            provider=data.get("provider", cls.provider),
            sample_rate=int(data.get("sample_rate", 16000)),
            num_threads_asr=int(data.get("num_threads_asr", 2)),
            max_speech_sec=float(data.get("max_speech_sec", 20)),
            rtf_warn_threshold=float(data.get("rtf_warn_threshold", 1.2)),
            enable_diarization=bool(
                data.get(
                    "enable_diarization",
                    dia.get("enabled", False),
                )
            ),
            diarization_backend=str(
                dia.get("backend", cls.diarization_backend)
            ).strip().lower()
            or cls.diarization_backend,
            community1_model_dir=str(
                dia.get("community1_model_dir", cls.community1_model_dir)
            ),
            community1_speaker_embedding=str(
                dia.get(
                    "speaker_embedding",
                    cls.community1_speaker_embedding,
                )
            ),
            max_speakers=int(
                data.get("max_speakers", dia.get("max_speakers", 0))
            ),
            diarization_soft_cap=int(dia.get("soft_cap", 32)),
            diarization_similarity=float(
                dia.get("similarity_threshold", cls.diarization_similarity)
            ),
            diarization_sticky_similarity=float(
                dia.get("sticky_similarity", 0.20)
            ),
            diarization_speaker_memory=int(dia.get("speaker_memory", 50)),
            diarization_gap_seconds=float(
                dia.get("speaker_gap_seconds", 2.5)
            ),
            diarization_sticky_max_sec=float(
                dia.get("sticky_max_sec", cls.diarization_sticky_max_sec)
            ),
            diarization_relabel_threshold=float(
                dia.get("relabel_threshold", cls.diarization_relabel_threshold)
            ),
            diarization_relabel_micro_threshold=float(
                dia.get("relabel_micro_threshold", cls.diarization_relabel_micro_threshold)
            ),
            diarization_live_relabel_sec=float(
                dia.get("live_relabel_sec", cls.diarization_live_relabel_sec)
            ),
            diarization_change_detection=bool(
                dia.get("change_detection", cls.diarization_change_detection)
            ),
            diarization_change_threshold=float(
                dia.get("change_threshold", cls.diarization_change_threshold)
            ),
            diarization_change_window_sec=float(
                dia.get(
                    "change_window_sec", cls.diarization_change_window_sec
                )
            ),
            diarization_change_hop_sec=float(
                dia.get("change_hop_sec", cls.diarization_change_hop_sec)
            ),
            diarization_min_piece_sec=float(
                dia.get("min_piece_sec", cls.diarization_min_piece_sec)
            ),
            diarization_overlap_detection=bool(
                dia.get(
                    "overlap_detection", cls.diarization_overlap_detection
                )
            ),
            diarization_overlap_min_sim=float(
                dia.get("overlap_min_sim", cls.diarization_overlap_min_sim)
            ),
            diarization_overlap_margin=float(
                dia.get("overlap_margin", cls.diarization_overlap_margin)
            ),
            turn_absorb_backchannel=bool(
                data.get("turns", {}).get(
                    "absorb_backchannel", cls.turn_absorb_backchannel
                )
            ),
            turn_backchannel_seconds=float(
                data.get("turns", {}).get(
                    "backchannel_seconds", cls.turn_backchannel_seconds
                )
            ),
            embedding_model=str(
                dia.get("embedding_model", cls.embedding_model)
            ),
            segmentation_model=str(
                dia.get("segmentation_model", cls.segmentation_model)
            ),
            diarization_seg_overlap=bool(
                dia.get("seg_overlap", cls.diarization_seg_overlap)
            ),
            diarization_seg_aizuchi=bool(
                dia.get("seg_aizuchi", cls.diarization_seg_aizuchi)
            ),
            polish_level=str(data.get("polish_level", "off")),
            polish_residency=residency,
            polish=PolishConfig.from_json_obj(
                polish_obj if isinstance(polish_obj, dict) else {},
                residency=residency,
            ),
            emit_partials=bool(data.get("emit_partials", True)),
            parallel_workers=int(data.get("parallel_workers", cls.parallel_workers)),
            partial_interval_sec=float(data.get("partial_interval_sec", cls.partial_interval_sec)),
            partial_clock=str(data.get("partial_clock", cls.partial_clock)),
            partial_growth=float(data.get("partial_growth", cls.partial_growth)),
            partial_max_duty=float(data.get("partial_max_duty", cls.partial_max_duty)),
            short_text_min_logprob=(
                None
                if data.get("short_text_min_logprob", cls.short_text_min_logprob) is None
                else float(data.get("short_text_min_logprob", cls.short_text_min_logprob))
            ),
            short_text_max_chars=int(data.get("short_text_max_chars", cls.short_text_max_chars)),
            asr_lead_pad_sec=float(data.get("asr_lead_pad_sec", cls.asr_lead_pad_sec)),
            sentence_commit=bool(data.get("sentence_commit", cls.sentence_commit)),
            turn_commit=bool(data.get("turn_commit", cls.turn_commit)),
            asr_unit=str(data.get("asr_unit", cls.asr_unit)),
            relabel_on_flush=bool(data.get("relabel_on_flush", cls.relabel_on_flush)),
            asr_split_shift_sec=float(data.get("asr_split_shift_sec", cls.asr_split_shift_sec)),
            turn_commit_window_sec=float(data.get("turn_commit_window_sec", cls.turn_commit_window_sec)),
            turn_commit_threshold=float(data.get("turn_commit_threshold", cls.turn_commit_threshold)),
            turn_commit_pause_sec=float(data.get("turn_commit_pause_sec", cls.turn_commit_pause_sec)),
            turn_commit_guard_sec=float(data.get("turn_commit_guard_sec", cls.turn_commit_guard_sec)),
            sentence_commit_min_sec=float(data.get("sentence_commit_min_sec", cls.sentence_commit_min_sec)),
            sentence_commit_gap_sec=float(data.get("sentence_commit_gap_sec", cls.sentence_commit_gap_sec)),
            sentence_commit_guard_sec=float(data.get("sentence_commit_guard_sec", cls.sentence_commit_guard_sec)),
            sentence_commit_logodds=float(data.get("sentence_commit_logodds", cls.sentence_commit_logodds)),
            sentence_commit_min_evidence=int(
                data.get("sentence_commit_min_evidence", cls.sentence_commit_min_evidence)
            ),
            early_commit_sec=float(data.get("early_commit_sec", cls.early_commit_sec)),
            early_commit_guard_sec=float(
                data.get("early_commit_guard_sec", cls.early_commit_guard_sec)
            ),
            early_commit_quiet_db=float(
                data.get("early_commit_quiet_db", cls.early_commit_quiet_db)
            ),
            early_commit_quiet_rel=float(
                data.get("early_commit_quiet_rel", cls.early_commit_quiet_rel)
            ),
            numerals=str(data.get("numerals", cls.numerals)),
            punct_cut_end_threshold=float(
                data.get("punct_cut_end_threshold", cls.punct_cut_end_threshold)
            ),
            early_commit_force_factor=float(
                data.get("early_commit_force_factor", cls.early_commit_force_factor)
            ),
            punctuation=str(data.get("punctuation", cls.punctuation)),
            punct_model_path=str(data.get("punct_model_path", cls.punct_model_path)),
            dictionary_path=str(data.get("dictionary_path", cls.dictionary_path)),
            hotwords_score=float(data.get("hotwords_score", cls.hotwords_score)),
            max_active_paths=int(data.get("max_active_paths", cls.max_active_paths)),
            debug=bool(data.get("debug", False)),
        )

    def resolve(self, root: Path | None = None) -> "AsrHarnessConfig":
        """Absolute paths + env opt-ins; every other field is copied.

        ``root`` defaults to the install root (``install_root``), not the
        current directory, so embedded hosts can run from anywhere.
        """
        from .install_root import discover_install_root

        root = Path(root) if root else discover_install_root()

        def _p(p: str) -> str:
            if not p:
                return ""
            path = Path(p)
            if path.is_absolute():
                return str(path)
            return str((root / path).resolve())

        model_dir = _p(self.model_dir)

        def _model_file(name: str) -> str:
            # Bare file names live in model_dir; paths are root-relative.
            bare = not Path(name).is_absolute() and "/" not in name.replace(
                "\\", "/"
            )
            return str(Path(model_dir) / name) if bare else _p(name)

        # Opt-in override (product default remains embedding).
        env_backend = os.environ.get(
            "ASR_DIARIZATION_BACKEND", ""
        ).strip().lower()
        return replace(
            self,
            model_dir=model_dir,
            vad_model_path=_p(self.vad_model_path),
            encoder=_model_file(self.encoder),
            decoder=_model_file(self.decoder),
            joiner=_model_file(self.joiner),
            tokens=_model_file(self.tokens),
            provider=resolve_provider_string(self.provider, root),
            diarization_backend=env_backend or self.diarization_backend,
            community1_model_dir=_p(self.community1_model_dir),
            embedding_model=_p(self.embedding_model),
            segmentation_model=_p(self.segmentation_model),
            dictionary_path=_p(self.dictionary_path),
            punct_model_path=_p(self.punct_model_path),
            polish=self.polish.resolve(root),
        )

    def diarization_config(self) -> DiarizationConfig:
        """Clusterer knobs derived from this harness config."""
        return DiarizationConfig(
            enabled=True,
            max_speakers=self.max_speakers,
            soft_cap=self.diarization_soft_cap,
            similarity_threshold=self.diarization_similarity,
            sticky_similarity=self.diarization_sticky_similarity,
            speaker_memory=self.diarization_speaker_memory,
            speaker_gap_seconds=self.diarization_gap_seconds,
            sticky_max_sec=self.diarization_sticky_max_sec,
            relabel_threshold=self.diarization_relabel_threshold,
            relabel_micro_threshold=self.diarization_relabel_micro_threshold,
            live_relabel_sec=self.diarization_live_relabel_sec,
            embedding_model=self.embedding_model,
            sample_rate=self.sample_rate,
            change_detection=self.diarization_change_detection,
            change_threshold=self.diarization_change_threshold,
            change_window_sec=self.diarization_change_window_sec,
            change_hop_sec=self.diarization_change_hop_sec,
            min_piece_sec=self.diarization_min_piece_sec,
            overlap_detection=self.diarization_overlap_detection,
            overlap_min_sim=self.diarization_overlap_min_sim,
            overlap_margin=self.diarization_overlap_margin,
            backchannel_seconds=self.turn_backchannel_seconds,
            segmentation_model=self.segmentation_model,
            seg_overlap=self.diarization_seg_overlap,
            seg_aizuchi=self.diarization_seg_aizuchi,
        )

    def turn_options(self) -> TurnOptions:
        return TurnOptions(
            absorb_backchannel=self.turn_absorb_backchannel,
            backchannel_seconds=self.turn_backchannel_seconds,
        )


def build_diarizer(
    config: AsrHarnessConfig,
    warnings: Optional[list[str]] = None,
) -> Optional[OnlineSpeakerClusterer | Community1OnlineLabeler]:
    """Select the diarization backend for ``config`` (None when off).

    ``embedding`` (default) → :class:`OnlineSpeakerClusterer` — sherpa-onnx
    only, no second native runtime. ``community1`` (opt-in) →
    :class:`Community1OnlineLabeler` when its ONNX files exist **and** pip
    ``onnxruntime`` can coexist with sherpa's bundled ORT; otherwise the
    embedding backend with a warning (never a DLL crash).
    """
    if not config.enable_diarization:
        return None
    emb_cfg = config.diarization_config()
    backend = (config.diarization_backend or "embedding").lower()
    use_c1 = backend in ("community1", "suite_port", "pyannote")
    c1_dir = config.community1_model_dir
    need_proj = config.community1_speaker_embedding == "community1"
    if use_c1:
        from .native_runtime import ort_coexistence

        compat = ort_coexistence()
        if not compat["ok"]:
            if warnings is not None:
                warnings.append(f"community1_disabled: {compat['reason']}")
            use_c1 = False
            emb_cfg.similarity_threshold = max(
                emb_cfg.similarity_threshold, 0.35
            )
    if use_c1 and models_ready(c1_dir, need_projection=need_proj):
        # Opt-in only: ASR-segment E2E DER not better than embedding.
        c1_sim = config.diarization_similarity
        if c1_sim >= 0.3:
            c1_sim = 0.2  # suite community-1 default
        return Community1OnlineLabeler(
            model_dir=c1_dir,
            similarity_threshold=c1_sim,
            max_speakers=config.max_speakers or 3,
            speaker_memory=config.diarization_speaker_memory,
            speaker_embedding=config.community1_speaker_embedding,
            num_threads=config.num_threads_asr,
            sample_rate=config.sample_rate,
            fallback_cfg=emb_cfg,
        )
    if use_c1:
        # Requested community1 but models missing → embedding.
        if warnings is not None:
            warnings.append(f"community1_models_missing: {c1_dir}")
        emb_cfg.similarity_threshold = max(emb_cfg.similarity_threshold, 0.35)
    return OnlineSpeakerClusterer(emb_cfg)


@dataclass
class _JobPiece:
    """One speaker piece of an utterance (sample offsets into job.audio)."""

    lo: int
    hi: int
    s_lo: int
    s_hi: int
    speaker: Optional[str]
    overlaps: tuple
    speaker_count: int
    text: Optional[str] = None
    wall: float = 0.0
    times: Optional[list] = None


@dataclass
class _UtteranceJob:
    """A finalized VAD utterance travelling through the job stages."""

    seq: int
    audio: np.ndarray
    audio_t0: float
    c0: int
    c1: int
    analysis: object = None
    segment_future: object = None
    relabel: object = None
    pieces: list = field(default_factory=list)
    dia_wall: float = 0.0
    warning: Optional[str] = None
    # The utterance ends at a commit cut (speech continues right after),
    # not at a VAD-closed pause: no forced sentence-end mark.
    cut_end: bool = False


_SENTINEL = object()


class _ParallelFinalizer:
    """Zero-loss parallel back-end for :class:`SimulateStreamingAsr`.

    Stage B (pool, stateless): ``_analyze_job`` and per-piece ``_run_asr``.
    Stage C (1 thread, stream order): ``_label_job`` — online clustering.
    Stage E (1 thread, stream order): ``_emit_job`` — events / metrics.

    sherpa-onnx releases the GIL inside ``decode_stream`` and the speaker
    extractor, and ORT sessions are safe for concurrent ``Run``; output is
    therefore identical to the serial path (verified in tests), only the
    wall clock shrinks. ``max_pending`` bounds RAM: ``submit`` blocks
    (back-pressure → the session spills input to disk; nothing is dropped).
    """

    def __init__(self, engine: "SimulateStreamingAsr", workers: int, max_pending: int = 32) -> None:
        import queue
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self.engine = engine
        self.workers = int(workers)
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix="asr-pool")
        self._label_q: "queue.Queue[object]" = queue.Queue()
        self._emit_q: "queue.Queue[object]" = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._pending_audio = 0
        self._partial_inflight = False
        self.max_pending = int(max_pending)
        self.error: Optional[BaseException] = None
        self._threads = [
            threading.Thread(target=self._label_loop, name="asr-label", daemon=True),
            threading.Thread(target=self._emit_loop, name="asr-emit", daemon=True),
        ]
        for t in self._threads:
            t.start()

    # -- producer side (engine / session thread) -------------------------
    @property
    def pending_jobs(self) -> int:
        with self._cond:
            return self._pending

    @property
    def pending_seconds(self) -> float:
        with self._cond:
            return self._pending_audio / float(self.engine.config.sample_rate)

    def _raise_if_failed(self) -> None:
        if self.error is not None:
            err, self.error = self.error, None
            raise err

    def submit(self, job: _UtteranceJob) -> None:
        self._raise_if_failed()
        with self._cond:
            while self._pending >= self.max_pending and self.error is None:
                self._cond.wait(0.1)
            self._pending += 1
            self._pending_audio += job.audio.size
        job.analysis_future = self.pool.submit(self.engine._analyze_job, job)  # type: ignore[attr-defined]
        # Segment decode does not depend on the speaker pieces: overlap it
        # with the analysis stage.
        job.segment_future = (  # type: ignore[attr-defined]
            self.pool.submit(self.engine._run_asr_full, job.audio)
            if self.engine.config.asr_unit == "segment"
            else None
        )
        self._label_q.put(job)

    def submit_partial(
        self, audio: np.ndarray, t0: float, t1: float, start: int = -1
    ) -> bool:
        """Best-effort partial: only when no final work is waiting."""
        with self._cond:
            if self._pending or self._partial_inflight:
                return False
            self._partial_inflight = True
        fut = self.pool.submit(self.engine._run_asr_tokens, audio)
        self._emit_q.put(("partial", fut, audio.size, t0, t1, start))
        return True

    def drain(self) -> None:
        """Block until every submitted job has been emitted."""
        with self._cond:
            while (self._pending or self._partial_inflight) and self.error is None:
                self._cond.wait(0.05)
        self._raise_if_failed()

    def close(self) -> None:
        self._label_q.put(_SENTINEL)
        for t in self._threads:
            t.join(timeout=30)
        self.pool.shutdown(wait=True)

    # -- ordered stages -------------------------------------------------
    def _fail(self, exc: BaseException) -> None:
        with self._cond:
            self.error = exc
            self._cond.notify_all()

    def _label_loop(self) -> None:
        eng = self.engine
        while True:
            job = self._label_q.get()
            if job is _SENTINEL:
                self._emit_q.put(_SENTINEL)
                return
            try:
                job.analysis_future.result()  # type: ignore[attr-defined]
                eng._label_job(job)  # type: ignore[arg-type]
                seg = job.segment_future  # type: ignore[attr-defined]
                if seg is not None and (eng._segment_decode(job) or len(job.pieces) == 1):  # type: ignore[arg-type]
                    futs = [seg]  # one piece spans the whole job audio
                else:
                    futs = [
                        self.pool.submit(eng._run_asr_full, job.audio[p.lo : p.hi])  # type: ignore[attr-defined]
                        for p in job.pieces  # type: ignore[attr-defined]
                    ]
                self._emit_q.put(("final", job, futs))
            except BaseException as exc:  # noqa: BLE001
                self._fail(exc)

    def _emit_loop(self) -> None:
        eng = self.engine
        while True:
            item = self._emit_q.get()
            if item is _SENTINEL:
                return
            try:
                if item[0] == "partial":
                    _, fut, n, t0, t1, start = item
                    text, wall, toks = fut.result()
                    eng._set_partial_tokens(start, toks)
                    eng._emit_partial(text, wall, n, t0, t1)
                    with self._cond:
                        self._partial_inflight = False
                        self._cond.notify_all()
                    continue
                _, job, futs = item
                if job.segment_future is not None and futs[0] is job.segment_future:
                    if eng._segment_decode(job):
                        eng._split_segment(job, *futs[0].result())
                    else:
                        p0 = job.pieces[0]
                        p0.text, p0.wall, p0.times = futs[0].result()
                else:
                    for piece, fut in zip(job.pieces, futs):
                        piece.text, piece.wall, piece.times = fut.result()
                eng._emit_job(job)
                with self._cond:
                    self._pending -= 1
                    self._pending_audio -= job.audio.size
                    self._cond.notify_all()
            except BaseException as exc:  # noqa: BLE001
                self._fail(exc)


@dataclass
class SimulateStreamingAsr:
    """VAD-gated OfflineRecognizer with partial/final events + RTF."""

    config: AsrHarnessConfig
    on_event: Optional[EventCallback] = None
    metrics: RtfAccumulator = field(init=False)
    provider_used: str = field(default="", init=False)
    fell_back_to_cpu: bool = field(default=False, init=False)
    diarizer: Optional[OnlineSpeakerClusterer | Community1OnlineLabeler] = (
        field(default=None, init=False, repr=False)
    )
    polish_worker: Optional[Lfm3PolishWorker] = field(
        default=None, init=False, repr=False
    )
    # Set by StreamingSession under backlog: 1 = no segmentation pass,
    # 2 = no speaker assignment (suite load-shedding semantics).
    shedding_level: int = field(default=0, init=False)
    _job_seq: int = field(default=0, init=False, repr=False)
    diagnostics: list = field(default_factory=list, init=False, repr=False)
    on_diagnostic: Optional[Callable[["Diagnostic"], None]] = field(
        default=None, init=False, repr=False
    )
    _diag_lock: object = field(default_factory=threading.Lock, init=False, repr=False)
    _finalizer: Optional[_ParallelFinalizer] = field(default=None, init=False, repr=False)
    _dictionary: object = field(default=None, init=False, repr=False)
    _hotwords: str = field(default="", init=False, repr=False)
    # Phase 19: session transcript (finals + latest relabel) for export.
    transcript: "TranscriptStore" = field(default_factory=lambda: _new_transcript(), init=False, repr=False)
    _punct_model: object = field(default=None, init=False, repr=False)
    # Backend fallbacks decided at construction (reported on engine_ready).
    diarization_warnings: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    turn_merger: SpeakerTurnMerger = field(
        default_factory=SpeakerTurnMerger, init=False, repr=False
    )
    # Window for async LFM summarize (does not affect realtime ASR text).
    _polish_finals: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    _polish_final_count: int = field(default=0, init=False, repr=False)

    _vad: object = field(default=None, init=False, repr=False)
    _recognizer: object = field(default=None, init=False, repr=False)
    # Absolute-time PCM ring (numpy; survives VAD segment pops). The
    # utterance buffer is the ring range [_buffer_start, ring.end).
    _ring: "PcmRing" = field(init=False, repr=False)
    _buffer_start: int = field(default=0, init=False)
    _vad_fed: int = field(default=0, init=False)
    _speech_started: bool = field(default=False, init=False)
    _partial_t0: float = field(default=0.0, init=False)
    _last_partial_wall: float = field(default=0.0, init=False, repr=False)
    # Early commit (Phase 14): samples before this were already finalized.
    _committed: int = field(default=0, init=False, repr=False)
    _last_commit_try: int = field(default=0, init=False, repr=False)
    _early_commits: int = field(default=0, init=False, repr=False)
    _sentence_commits: int = field(default=0, init=False, repr=False)
    _turn_commits: int = field(default=0, init=False, repr=False)
    _last_turn_try: int = field(default=0, init=False, repr=False)
    _turn_checked: int = field(default=0, init=False, repr=False)
    _preroll_from: int = field(default=-1, init=False, repr=False)
    _last_partial: object = field(default=None, init=False, repr=False)
    _last_partial_sample: int = field(default=0, init=False, repr=False)
    _last_partial_start: int = field(default=-1, init=False, repr=False)
    _last_partial_cost: float = field(default=0.0, init=False, repr=False)
    _last_partial_len: int = field(default=0, init=False, repr=False)

    WINDOW = 512

    def __post_init__(self) -> None:
        self._ring = PcmRing(self._ring_capacity())
        self.metrics = RtfAccumulator(
            warn_threshold=self.config.rtf_warn_threshold
        )
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())
        self.diarizer = build_diarizer(self.config, self.diarization_warnings)
        for w in self.diarization_warnings:
            code, _, msg = w.partition(": ")
            self._record_diagnostic(Diagnostic(code, msg, "diarization"))

    def _emit(self, event: dict) -> None:
        if event.get("type") == "metrics" and (
            "warning" in event or event.get("text") in DIAGNOSTIC_CODES
        ):
            code = str(event.get("text") or "warning")
            if code not in ("rtf_ok", "rtf_warn", "engine_ready"):
                self._record_diagnostic(
                    Diagnostic(code, str(event.get("warning", "")), "engine")
                )
        if event.get("type") in ("final", "speaker_relabel"):
            self.transcript.add_event(event)
        if self.on_event:
            self.on_event(event)

    def _record_diagnostic(self, diag: "Diagnostic") -> None:
        with self._diag_lock:
            self.diagnostics.append(diag)
            if len(self.diagnostics) > 1000:
                del self.diagnostics[:-1000]
        if self.on_diagnostic is not None:
            try:
                self.on_diagnostic(diag)
            except Exception:  # noqa: BLE001 — never stop transcription
                pass

    def init(self) -> None:
        try:
            from .dll_guard import ensure_native_isolation

            ensure_native_isolation()
        except Exception:  # noqa: BLE001 — never block ASR init
            pass
        try:
            from .sherpa_openvino import ensure_sherpa_openvino

            # Opt-in only (SHERPA_ONNX_OPENVINO=1); CPU is default.
            ensure_sherpa_openvino()
        except Exception:  # noqa: BLE001 — optional until OV rebuild
            pass
        import sherpa_onnx

        cfg = self.config
        for path in (
            cfg.vad_model_path,
            cfg.encoder,
            cfg.decoder,
            cfg.joiner,
            cfg.tokens,
        ):
            if not Path(path).is_file():
                raise ModelNotReadyError(
                    f"Missing model file: {path}. "
                    "Run scripts/fetch_models.sh (or windows/fetch_models.ps1)."
                )

        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = cfg.vad_model_path
        vad_config.silero_vad.threshold = float(cfg.vad_threshold)
        vad_config.silero_vad.min_silence_duration = float(
            cfg.vad_min_silence_duration
        )
        vad_config.silero_vad.min_speech_duration = float(
            cfg.vad_min_speech_duration
        )
        vad_config.silero_vad.max_speech_duration = cfg.max_speech_sec
        vad_config.sample_rate = cfg.sample_rate
        vad_config.num_threads = 1
        vad_config.provider = "cpu"
        self._vad = sherpa_onnx.VoiceActivityDetector(
            vad_config,
            buffer_size_in_seconds=max(30, int(cfg.max_speech_sec) + 10),
        )

        self._load_dictionary()
        self._hotwords = self._build_hotwords()

        def _make_recognizer(provider: str):
            # Pass the full ``openvino:config`` string — sherpa splits it.
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                joiner=cfg.joiner,
                tokens=cfg.tokens,
                # Parallel: concurrent Runs on 1 intra-op thread each scale
                # better than one Run on N threads (measured 1.7x @ 2).
                num_threads=1 if self._workers() > 1 else cfg.num_threads_asr,
                sample_rate=cfg.sample_rate,
                feature_dim=80,
                decoding_method=(
                    "modified_beam_search" if self._hotwords else "greedy_search"
                ),
                max_active_paths=max(1, int(cfg.max_active_paths)),
                hotwords_score=float(cfg.hotwords_score),
                provider=provider,
                debug=cfg.debug,
            )

        providers_to_try = [cfg.provider]
        base = provider_base(cfg.provider)
        if base == "openvino":
            providers_to_try.append("cpu")

        last_err: Optional[Exception] = None
        for idx, provider in enumerate(providers_to_try):
            try:
                # OpenVINO may be unavailable in pip wheels; fall back to cpu.
                use = provider
                self._recognizer = _make_recognizer(use)
                self.provider_used = use
                used_base = provider_base(use)
                self.fell_back_to_cpu = idx > 0 or (
                    used_base == "cpu" and base == "openvino"
                )
                # pip sherpa-onnx wheels ship CPU-only ORT; OpenVINO requests
                # still construct a session that silently runs on CPU.
                if base == "openvino" and used_base == "openvino":
                    import os

                    if os.environ.get("SHERPA_ONNX_OPENVINO", "") != "1":
                        self.fell_back_to_cpu = True
                if base == "openvino" and used_base == "cpu":
                    self.fell_back_to_cpu = True
                break
            except Exception as exc:  # noqa: BLE001 — harness must keep trying
                last_err = exc
                self._recognizer = None
                continue
        if self._recognizer is None:
            raise ModelLoadError(
                f"Failed to create OfflineRecognizer: {last_err}"
            )

        self.metrics.provider_used = self.provider_used
        self.metrics.fell_back_to_cpu = self.fell_back_to_cpu
        self._load_punct_model()
        workers = self._workers()
        if workers > 1 and self._finalizer is None:
            self._finalizer = _ParallelFinalizer(self, workers)

        emb_loaded = False
        seg_loaded = False
        dia_backend = "off"
        if self.diarizer is not None:
            if isinstance(self.diarizer, Community1OnlineLabeler):
                dia_backend = self.diarizer.backend_name
                emb_loaded = bool(self.diarizer._ready)
                if self.config.embedding_model:
                    self.diarizer.try_load_embedding_model(
                        self.config.embedding_model
                    )
            else:
                dia_backend = "embedding"
                if self.config.embedding_model:
                    emb_loaded = self.diarizer.try_load_embedding_model(
                        self.config.embedding_model
                    )
                cfg_d = self.diarizer.config
                if (
                    self.config.segmentation_model
                    and (cfg_d.seg_overlap or cfg_d.seg_aizuchi)
                ):
                    seg_loaded = self.diarizer.try_load_segmentation_model(
                        self.config.segmentation_model
                    )
                    if not seg_loaded:
                        msg = (
                            "overlap/aizuchi off "
                            f"({self.config.segmentation_model})"
                        )
                        self.diarization_warnings.append(
                            f"segmentation_missing: {msg}"
                        )
                        self._record_diagnostic(
                            Diagnostic("segmentation_missing", msg, "diarization")
                        )

        polish_ready = False
        polish_stages = resolve_stages(
            self.config.polish_level, self.config.polish.stages
        )
        if polish_wants_worker(self.config.polish_level, self.config.polish):
            self.polish_worker = build_polish_worker(self.config.polish)
            polish_ready = self.polish_worker is not None
            if polish_ready:
                assert self.polish_worker is not None
                self.polish_worker.start()

        self._emit(
            {
                "type": "metrics",
                "text": "engine_ready",
                "provider_used": self.provider_used,
                "fell_back_to_cpu": self.fell_back_to_cpu,
                "diarization": self.diarizer is not None,
                "diarization_backend": dia_backend,
                "diarization_warnings": list(self.diarization_warnings),
                "diarization_segmentation_loaded": seg_loaded,
                "diarization_embedding_loaded": emb_loaded,
                "max_speakers": self.config.max_speakers,
                "diarization_soft_cap": self.config.diarization_soft_cap,
                "polish_level": self.config.polish_level,
                "polish_stages": polish_stages,
                "polish_available": polish_ready,
                "polish_async": True,
                "asr_realtime": True,
                "rss_bytes": rss_bytes(),
            }
        )

    def _workers(self) -> int:
        """Effective pool size (community-1 labeler is not thread-safe)."""
        import os as _os

        n = int(self.config.parallel_workers)
        if n <= 0:
            n = max(1, min(4, (_os.cpu_count() or 2) - 1))
        if isinstance(self.diarizer, Community1OnlineLabeler):
            return 1
        return n

    @property
    def pending_seconds(self) -> float:
        """Audio finalized by VAD but not yet emitted (parallel back-end)."""
        return self._finalizer.pending_seconds if self._finalizer else 0.0

    def drain(self) -> None:
        """Wait until every finalized utterance has been emitted."""
        if self._finalizer is not None:
            self._finalizer.drain()

    def _load_dictionary(self) -> None:
        path = self.config.dictionary_path
        if not path:
            return
        try:
            from .textpost import TermDictionary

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
                    lines.append(f"{t} :{score:.3g}")
                    break
        return "\n".join(lines)

    def _load_punct_model(self) -> None:
        mode = (self.config.punctuation or "off").lower()
        if mode != "model":
            return
        try:
            from .punct_model import load_punct_model

            self._punct_model = load_punct_model(self.config.punct_model_path)
            self._punct_model.cut_end_threshold = float(  # type: ignore[attr-defined]
                self.config.punct_cut_end_threshold
            )
        except Exception as exc:  # noqa: BLE001 — fall back to the rule
            self._punct_model = None
            self._emit(
                {"type": "metrics", "text": "punct_model_missing", "warning": str(exc)}
            )

    def _postprocess_text(
        self,
        text: str,
        char_times: Optional[list[float]] = None,
        *,
        cut_end: bool = False,
    ) -> str:
        """Punctuation → term dictionary → numerals (finals).

        ``cut_end``: the final stops at a commit cut / speaker change, not at
        a pause, so the sentence-end mark is only added when the model says
        the sentence ended (``punct_cut_end_threshold``); otherwise every
        cut showed up as 「ありが。とう。」 once finals were concatenated.
        """
        from .textpost import convert_numerals, punctuate_rule

        mode = (self.config.punctuation or "off").lower()
        t0 = time.perf_counter()
        try:
            if mode == "model" and self._punct_model is not None:
                # Punctuate the raw ASR text (char times align with it), then
                # apply the dictionary.
                text = self._punct_model.punctuate(  # type: ignore[attr-defined]
                    text, char_times, cut=cut_end
                )
                if self._dictionary is not None:
                    text = self._dictionary.apply(text)  # type: ignore[attr-defined]
            else:
                if self._dictionary is not None:
                    text = self._dictionary.apply(text)  # type: ignore[attr-defined]
                if mode in ("rule", "model") and not cut_end:
                    text = punctuate_rule(text)
            return convert_numerals(text, self.config.numerals)
        finally:
            self.metrics.add_punctuation_wall(time.perf_counter() - t0)

    @property
    def _stream_time(self) -> float:
        return self._ring.end / float(self.config.sample_rate)

    @property
    def _samples_seen(self) -> int:
        return self._ring.end

    def _ring_capacity(self) -> int:
        """Max utterance + both pads + pre-roll (bounded RSS)."""
        pad = float(self.config.vad_speech_pad_sec)
        sec = float(self.config.max_speech_sec) + 2.0 * pad + 2.0
        return int(sec * float(self.config.sample_rate))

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
            from .punct_model import _STRIP

            chars = [c for c in text if c not in _STRIP and not c.isspace()]
            if len(chars) == len(times):
                toks = list(zip(chars, times))
        return text, wall, toks

    def _run_asr_full(
        self, audio: np.ndarray
    ) -> tuple[str, float, Optional[list[float]]]:
        """Decode → (text, wall, per-character start times or None)."""
        min_len = int(self.MIN_ASR_SEC * self.config.sample_rate)
        if audio.size < min_len:
            audio = np.pad(audio, (0, min_len - audio.size))
        sr = float(self.config.sample_rate)
        lead_n = int(round(max(0.0, float(self.config.asr_lead_pad_sec)) * sr))
        lead = lead_n / sr
        if lead_n > 0:
            audio = np.concatenate([np.zeros(lead_n, dtype=np.float32), audio])
        times: Optional[list[float]] = None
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
                    from .punct_model import char_start_times

                    times = char_start_times(list(result.tokens), list(result.timestamps))
                    if times is not None and lead > 0.0:
                        # Back to the caller's audio clock (pad removed).
                        times = [max(0.0, t - lead) for t in times]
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
        return text, timer.elapsed, times

    def _is_unsure_short(self, text: str, result) -> bool:  # noqa: ANN001
        """Short output with a low mean token log-prob (noise, not speech)."""
        thr = self.config.short_text_min_logprob
        if thr is None or not text:
            return False
        from .cer import normalize_for_cer

        if len(normalize_for_cer(text)) > int(self.config.short_text_max_chars):
            return False
        probs = list(getattr(result, "ys_log_probs", None) or [])
        if not probs:
            return False
        return float(np.mean(probs)) < float(thr)

    def _decode(
        self,
        samples,
        t0: float,
        t1: float,
        is_final: bool,
    ) -> None:
        """Partial decode; finals route through :meth:`_finalize_audio`."""
        if samples is None or len(samples) == 0:
            return
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if is_final:
            # Back-compat entry: the whole range is treated as speech.
            self._finalize_audio(audio, t0, t0, t1)
            return
        if self._finalizer is not None:
            # Partials are disposable: skipped while finals are queued.
            self._finalizer.submit_partial(audio, t0, t1)
            return
        text, wall = self._run_asr(audio)
        self._emit_partial(text, wall, audio.size, t0, t1)

    def _emit_partial(
        self, text: str, wall: float, n: int, t0: float, t1: float
    ) -> None:
        from .textpost import convert_numerals

        audio_sec = n / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=False
        )
        self._last_partial_cost = float(wall)
        text = convert_numerals(text, self.config.numerals)
        self._emit(
            {
                "type": "partial",
                "text": text,
                "t0": t0,
                "t1": t1,
                "rtf": sample.rtf,
                "audio_sec": audio_sec,
                "wall_sec": wall,
                "provider_used": self.provider_used,
            }
        )

    def _finalize_span(
        self,
        core_start: int,
        core_end: int,
        pad_start: int,
        pad_end: int,
        fallback: Optional[np.ndarray] = None,
        *,
        cut_end: bool = False,
    ) -> None:
        """Finalize one utterance given absolute sample bounds.

        ``core_*`` is the VAD speech span (diarization / speaker turns);
        ``pad_*`` widens it by ``vad_speech_pad_sec`` for ASR only.
        """
        sr = float(self.config.sample_rate)
        audio = self._ring.slice(pad_start, pad_end)
        if (
            self._ring.start > core_start or audio.size == 0
        ) and fallback is not None:
            # Ring lost the head (should not happen within capacity).
            audio = np.asarray(fallback, dtype=np.float32).reshape(-1)
            pad_start = core_start
            core_end = core_start + audio.size
        else:
            # pad_end may lie in the future (not yet pushed) → clip.
            pad_start = max(pad_start, self._ring.start)
        self._finalize_audio(
            audio,
            pad_start / sr,
            core_start / sr,
            min(core_end, pad_start + audio.size) / sr,
            cut_end=cut_end,
        )

    def _finalize_audio(
        self,
        audio: np.ndarray,
        audio_t0: float,
        speech_t0: float,
        speech_t1: float,
        *,
        cut_end: bool = False,
    ) -> None:
        """Diarize (split at speaker changes when supported), then ASR.

        Serial path runs the stages inline; with ``parallel_workers > 1``
        the job goes to :class:`_ParallelFinalizer` (stateless stages on a
        pool, ordered stages on dedicated threads → identical output).
        """
        if audio.size == 0:
            return
        sr = float(self.config.sample_rate)
        c0 = min(audio.size, max(0, int(round((speech_t0 - audio_t0) * sr))))
        c1 = min(audio.size, max(c0, int(round((speech_t1 - audio_t0) * sr))))
        if c1 <= c0:
            c0, c1 = 0, audio.size
        self._job_seq += 1
        job = _UtteranceJob(self._job_seq, audio, audio_t0, c0, c1, cut_end=cut_end)
        if self._finalizer is not None:
            self._finalizer.submit(job)
            return
        self._analyze_job(job)
        self._label_job(job)
        if self._segment_decode(job):
            self._split_segment(job, *self._run_asr_full(job.audio))
        else:
            for piece in job.pieces:
                piece.text, piece.wall, piece.times = self._run_asr_full(audio[piece.lo : piece.hi])
        self._emit_job(job)

    # --- job stages ---------------------------------------------------
    def _segment_decode(self, job: "_UtteranceJob") -> bool:
        """Whole-utterance decode applies (segment mode, several pieces)."""
        return self.config.asr_unit == "segment" and len(job.pieces) > 1

    def _split_segment(
        self,
        job: "_UtteranceJob",
        text: str,
        wall: float,
        times: Optional[list[float]],
    ) -> None:
        """Distribute one utterance decode over the speaker pieces.

        Each character goes to the piece containing its start time (+
        ``asr_split_shift_sec``; snapping boundaries to token gaps or
        shifting gave no gain, docs/PHASE17). Punctuation / spaces follow the previous
        character. Without timestamps the text falls back to piece decoding.
        """
        from .punct_model import _STRIP

        pieces = job.pieces
        if times is None:
            for p in pieces:
                p.text, p.wall, p.times = self._run_asr_full(job.audio[p.lo : p.hi])
            return
        sr = float(self.config.sample_rate)
        shift = float(self.config.asr_split_shift_sec)
        bounds = [p.hi / sr for p in pieces[:-1]]
        texts = [""] * len(pieces)
        ptimes: list[list[float]] = [[] for _ in pieces]
        k = 0
        ti = 0
        for ch in text:
            if ch in _STRIP or ch.isspace():
                texts[k] += ch
                continue
            t = float(times[ti]) if ti < len(times) else (pieces[-1].hi / sr)
            ti += 1
            while k < len(bounds) and t + shift >= bounds[k]:
                k += 1
            texts[k] += ch
            # float32 like the native split (identical exported times)
            ptimes[k].append(float(np.float32(t - pieces[k].lo / sr)))
        total = sum(max(1, p.hi - p.lo) for p in pieces)
        for p, tx, tm in zip(pieces, texts, ptimes):
            p.text = tx.strip()
            p.times = tm
            p.wall = wall * max(1, p.hi - p.lo) / total

    def _analyze_job(self, job: "_UtteranceJob") -> None:
        """Stateless: embeddings / change points / segmentation frames."""
        dia = self.diarizer
        if dia is None or not hasattr(dia, "analyze"):
            return
        try:
            with WallTimer() as timer:
                job.analysis = dia.analyze(
                    job.audio[job.c0 : job.c1], int(self.config.sample_rate)
                )
            job.dia_wall += timer.elapsed
        except Exception as exc:  # noqa: BLE001 — fail-open like suite
            job.warning = f"diarization_failed: {exc}"

    def _label_job(self, job: "_UtteranceJob") -> None:
        """Ordered: clustering (stateful) → pieces with speaker ids."""
        sr = float(self.config.sample_rate)
        audio, c0, c1 = job.audio, job.c0, job.c1
        dia = self.diarizer
        pieces: list[_JobPiece] = []
        if dia is not None and job.warning is None:
            core = audio[c0:c1]
            t_core = job.audio_t0 + c0 / sr
            try:
                with WallTimer() as timer:
                    if job.analysis is not None:
                        labeled = dia.label_analyzed(job.analysis, t_core)
                    elif hasattr(dia, "label_segment"):
                        labeled = dia.label_segment(core, t_core, int(sr))
                    else:
                        spk = dia.assign(core, t_core, t_core + core.size / sr)
                        labeled = [(0, core.size, spk)]
                job.dia_wall += timer.elapsed
                last = len(labeled) - 1
                count = dia.speaker_count
                for k, piece in enumerate(labeled):
                    a, b, spk = piece[0], piece[1], piece[2]
                    sa = getattr(piece, "speech_start", -1)
                    sb = getattr(piece, "speech_end", -1)
                    if sa < 0 or sb <= sa:
                        sa, sb = a, b
                    # Outer pieces keep the ASR pad; inner cuts are exact.
                    pieces.append(
                        _JobPiece(
                            lo=0 if k == 0 else c0 + a,
                            hi=audio.size if k == last else c0 + b,
                            s_lo=c0 + sa,
                            s_hi=c0 + sb,
                            speaker=spk,
                            overlaps=tuple(
                                (c0 + o0, c0 + o1, o_spk)
                                for o0, o1, o_spk in getattr(piece, "overlaps", ())
                            ),
                            speaker_count=count,
                        )
                    )
            except Exception as exc:  # noqa: BLE001 — fail-open like suite
                pieces = []
                job.warning = f"diarization_failed: {exc}"
        if not pieces:
            pieces = [_JobPiece(0, audio.size, c0, c1, None, (), 0)]
        job.pieces = pieces
        # Phase 19: periodic session re-clustering → live prototypes.
        if isinstance(dia, OnlineSpeakerClusterer) and job.warning is None:
            try:
                segs = dia.maybe_live_relabel(job.audio_t0 + c1 / sr)
            except Exception as exc:  # noqa: BLE001 — keep live labels
                segs = None
                job.warning = f"relabel_failed: {exc}"
            job.relabel = segs

    def _emit_job(self, job: "_UtteranceJob") -> None:
        """Ordered: metrics + events for every piece of one utterance."""
        if job.warning is not None:
            code, _, msg = job.warning.partition(": ")
            self._emit({"type": "metrics", "text": code, "warning": msg})
        if job.dia_wall > 0:
            self.metrics.add_diarization_wall(job.dia_wall)
        sr = float(self.config.sample_rate)
        t0 = job.audio_t0
        last = len(job.pieces) - 1
        for k, p in enumerate(job.pieces):
            s_t0, s_t1 = t0 + p.s_lo / sr, t0 + p.s_hi / sr
            self._emit_final(
                job.audio[p.lo : p.hi],
                t0 + p.lo / sr,
                t0 + p.hi / sr,
                s_t0,
                s_t1,
                p.speaker,
                overlaps=[
                    (max(t0 + o0 / sr, s_t0), min(t0 + o1 / sr, s_t1), o_spk)
                    for o0, o1, o_spk in p.overlaps
                ],
                text=p.text,
                wall=p.wall,
                speaker_count=p.speaker_count,
                char_times=p.times,
                cut_end=job.cut_end or k < last,
            )
        if job.relabel:
            self._emit_relabel(job.relabel, final=False)

    def _emit_relabel(self, segs: list, *, final: bool) -> list[dict]:
        rows = [{"t0": t0, "t1": t1, "from": old, "to": new} for t0, t1, old, new in segs]
        if rows:
            self._emit(
                {
                    "type": "speaker_relabel",
                    "segments": rows,
                    "changed": sum(1 for x in rows if x["from"] != x["to"]),
                    "final": final,
                }
            )
        return rows

    def _emit_final(
        self,
        audio: np.ndarray,
        t0: float,
        t1: float,
        speech_t0: float,
        speech_t1: float,
        spk_id: Optional[str],
        overlaps: Optional[list[tuple[float, float, Optional[str]]]] = None,
        *,
        text: Optional[str] = None,
        wall: float = 0.0,
        speaker_count: Optional[int] = None,
        char_times: Optional[list] = None,
        cut_end: bool = False,
    ) -> None:
        overlaps = [o for o in (overlaps or []) if o[1] > o[0]]
        if text is None:
            text, wall, char_times = self._run_asr_full(audio)
        raw_text = text
        text = self._postprocess_text(text, char_times, cut_end=cut_end)
        audio_sec = audio.size / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=True
        )
        if not (raw_text or "").strip():
            return  # nothing heard (or noise dropped): no empty final / turn
        final_ev: dict = {
            "type": "final",
            "text": text,
            "raw_text": raw_text,
            "t0": t0,
            "t1": t1,
            # Unpadded VAD speech span (speaker-turn timing).
            "speech_t0": speech_t0,
            "speech_t1": speech_t1,
            "rtf": sample.rtf,
            "audio_sec": audio_sec,
            "wall_sec": wall,
            "provider_used": self.provider_used,
            # Phase 19: absolute start time of every non-punctuation char
            # of raw_text (empty when the decoder gave no timestamps).
            "chars": _char_stamps(raw_text, char_times, t0),
        }
        if self.diarizer is not None:
            final_ev["speaker"] = spk_id
            final_ev["spk_id"] = spk_id
            # Suite-compatible overlap fields + the partner voice (Suite
            # only had times; one speaker per ASR segment).
            final_ev["overlapped"] = bool(overlaps)
            final_ev["overlap_ranges"] = [[a, b] for a, b, _ in overlaps]
            final_ev["overlap_speakers"] = [o for _, _, o in overlaps]
            final_ev["backchannel"] = self._is_backchannel(
                text, speech_t1 - speech_t0
            )
        self._emit(final_ev)

        if self.diarizer is not None:
            self._emit(
                {
                    "type": "speaker",
                    "spk_id": spk_id,
                    "speaker": spk_id,
                    "text": text,
                    "t0": speech_t0,
                    "t1": speech_t1,
                    "speaker_count": (
                        speaker_count
                        if speaker_count is not None
                        else self.diarizer.speaker_count
                    ),
                    "overlapped": bool(overlaps),
                    "backchannel": final_ev["backchannel"],
                }
            )
            for o_t0, o_t1, o_spk in overlaps:
                # Second simultaneous voice (overlapped aizuchi / cross-talk).
                self._emit(
                    {
                        "type": "overlap",
                        "spk_id": o_spk,
                        "speaker": o_spk,
                        "primary": spk_id,
                        "t0": o_t0,
                        "t1": o_t1,
                        "backchannel": (o_t1 - o_t0)
                        <= self._backchannel_seconds(),
                    }
                )
            seg = TranscriptSegment(
                start=speech_t0,
                end=speech_t1,
                text=text,
                speaker=spk_id,
                overlapped=bool(overlaps),
                backchannel=final_ev["backchannel"],
            )
            for turn_ev in self.turn_merger.add(seg):
                self._emit(turn_ev.to_dict())
        # LFM post-process is async; finals already emitted above.
        self._request_polish(text, t0, t1)
        self._emit(
            {
                "type": "metrics",
                "text": "rtf_warn"
                if self.metrics.rtf > self.config.rtf_warn_threshold
                else "rtf_ok",
                **self.metrics.summary(),
            }
        )

    def _backchannel_seconds(self) -> float:
        return float(self.turn_merger.options.backchannel_seconds)

    def _is_backchannel(self, text: str, speech_sec: float) -> bool:
        """Short aizuchi: pure backchannel text, or very short speech."""
        from .cer import is_pure_backchannel_text

        if speech_sec > 2.0 * self._backchannel_seconds():
            return False
        stripped = (text or "").strip()
        if stripped and is_pure_backchannel_text(stripped):
            return True
        return speech_sec <= self._backchannel_seconds() and len(stripped) <= 4

    def push_pcm(self, samples) -> None:
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return
        sr = float(self.config.sample_rate)
        abs_t0 = self._ring.end / sr
        self._ring.append(chunk)
        # Feed community-1 streaming diarizer with absolute-time PCM.
        if isinstance(self.diarizer, Community1OnlineLabeler):
            try:
                self.diarizer.accept_pcm(chunk, absolute_t0=abs_t0)
            except Exception:  # noqa: BLE001 — fail-open like assign()
                pass
        window = self.WINDOW
        end = self._ring.end

        while self._vad_fed + window <= end:
            self._vad.accept_waveform(
                self._ring.slice(self._vad_fed, self._vad_fed + window)
            )
            if (not self._speech_started) and self._vad.is_speech_detected():
                self._speech_started = True
                self._partial_t0 = self._vad_fed / sr
                self._last_partial_wall = 0.0
            self._vad_fed += window

        if not self._speech_started:
            # Keep enough pre-roll for onset; old 10*window (~0.2s) clipped JA.
            keep = max(
                10 * window,
                int((float(self.config.vad_speech_pad_sec) + 0.5) * sr),
            )
            self._buffer_start = max(self._buffer_start, end - keep)
        else:
            self._maybe_early_commit(end)
            self._maybe_turn_commit(end)
        if self._speech_started and self.config.emit_partials:
            # Partial refresh of the open utterance (simulate-streaming).
            # "stream" clock = every partial_interval_sec of audio
            # (deterministic, used by evaluation); "wall" = real time.
            interval = float(self.config.partial_interval_sec)
            now = time.perf_counter()
            if self.config.partial_clock == "stream":
                due = end - self._last_partial_sample >= int(interval * sr)
            else:
                duty = float(self.config.partial_max_duty)
                wait = interval
                if 0.0 < duty < 1.0:
                    wait = max(interval, self._last_partial_cost * (1.0 / duty - 1.0))
                due = now - self._last_partial_wall > wait
            growth = float(self.config.partial_growth)
            if due and growth > 0.0 and self._last_partial_start == self._buffer_start:
                # Same open utterance: wait for geometric growth.
                due = end - self._buffer_start >= (1.0 + growth) * self._last_partial_len
            if due:
                self._partial_decode(self._buffer_start, end)
                # Measured from the end of the decode (duty cycle above).
                self._last_partial_wall = time.perf_counter()
                self._last_partial_sample = end
                self._last_partial_start = self._buffer_start
                self._last_partial_len = end - self._buffer_start
            self._maybe_sentence_commit(end)

        pad = int(float(self.config.vad_speech_pad_sec) * sr)
        while not self._vad.empty():
            seg = self._vad.front
            raw = np.asarray(seg.samples, dtype=np.float32).reshape(-1)
            core_start = int(getattr(seg, "start", 0))
            core_end = core_start + raw.size
            self._vad.pop()
            pad_start = max(0, core_start - pad)
            if self._committed > core_start:
                # Head already finalized by early commit: only the rest.
                raw = raw[min(raw.size, self._committed - core_start) :]
                core_start = self._committed
                pad_start = self._take_preroll(core_start)
            self._preroll_from = -1
            if core_end > core_start:
                self._finalize_span(
                    core_start,
                    core_end,
                    pad_start,
                    core_end + pad,
                    fallback=raw,
                )
            self._buffer_start = self._ring.end
            self._speech_started = False

    def _partial_decode(self, start: int, end: int) -> None:
        """Decode the open utterance; keep its tokens for sentence commit."""
        sr = float(self.config.sample_rate)
        audio = self._ring.slice(start, end)
        if audio.size == 0:
            return
        if self._finalizer is not None:
            self._finalizer.submit_partial(audio, self._partial_t0, end / sr, start)
            return
        text, wall, toks = self._run_asr_tokens(audio)
        self._set_partial_tokens(start, toks)
        self._emit_partial(text, wall, audio.size, self._partial_t0, end / sr)

    def _set_partial_tokens(self, start: int, toks) -> None:  # noqa: ANN001
        with self._diag_lock:
            self._last_partial = (start, toks) if toks else None

    def _maybe_sentence_commit(self, end: int) -> None:
        """Finalize the open utterance at a completed sentence (latency).

        Uses the latest partial decode (no extra ASR): a pause between two
        tokens (start-time gap >= sentence_commit_gap_sec) after text that
        the punctuation model's sentence-end table calls a strong sentence
        end. The cut snaps to the quietest frame inside that pause, at least
        sentence_commit_guard_sec behind the live edge. Sentence boundaries
        carry little acoustic context, so CER is unaffected while the
        median latency drops (docs/PHASE16).
        """
        cfg = self.config
        model = self._punct_model
        if not cfg.sentence_commit or model is None:
            return
        with self._diag_lock:
            lp = self._last_partial
        if lp is None or lp[0] != self._buffer_start:
            return  # stale (utterance already committed / finalized)
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        if end - start < int(float(cfg.sentence_commit_min_sec) * sr):
            return
        origin, toks = lp
        guard = int(float(cfg.sentence_commit_guard_sec) * sr)
        text = ""
        best = None
        for i in range(len(toks) - 1):
            text += toks[i][0]
            t_i, t_n = toks[i][1], toks[i + 1][1]
            if t_n - t_i < float(cfg.sentence_commit_gap_sec) or len(text) < 4:
                continue
            lo = origin + int((t_i + 0.10) * sr)
            hi = origin + int(t_n * sr)
            if hi > end - guard or lo <= start:
                continue
            pe, evidence = model._end_prob(text)  # noqa: SLF001
            lo_p = np.log(max(pe, 1e-6) / max(1.0 - pe, 1e-6))
            if evidence >= cfg.sentence_commit_min_evidence and lo_p > cfg.sentence_commit_logodds:
                best = (lo, hi)
        if best is None:
            return
        lo, hi = best
        seg = self._ring.slice(lo, hi)
        frame = int(0.02 * sr)
        if seg.size >= frame:
            nf = seg.size // frame
            e = np.mean(seg[: nf * frame].reshape(nf, frame) ** 2, axis=1)
            cut = lo + int(np.argmin(e)) * frame + frame // 2
        else:
            cut = (lo + hi) // 2
        self._finalize_span(start, cut, self._take_preroll(start), cut)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._set_partial_tokens(cut, None)
        self._sentence_commits += 1

    def _maybe_turn_commit(self, end: int) -> None:
        """Finalize the head of the open utterance at a speaker change.

        Every 0.25 s of stream: pauses (>= turn_commit_pause_sec, 30 dB
        under the open audio's p90) whose surrounding windows embed as
        different voices; the earliest such pause becomes the cut. Turn
        boundaries are sentence boundaries, so ASR context is not split
        mid-sentence (docs/PHASE16).
        """
        cfg = self.config
        dia = self.diarizer
        if not cfg.turn_commit or not isinstance(dia, OnlineSpeakerClusterer):
            return
        if dia._embedder is None:  # noqa: SLF001 — fingerprint is too weak
            return
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        win = int(float(cfg.turn_commit_window_sec) * sr)
        guard = int(float(cfg.turn_commit_guard_sec) * sr)
        if end - start < 2 * win + guard:
            return
        if end - self._last_turn_try < int(0.25 * sr):
            return
        self._last_turn_try = end
        audio = self._ring.slice(start, end)
        cut, checked, p_lo, p_hi = dia.find_turn_cut(
            audio,
            int(sr),
            win,
            audio.size - win - guard,
            win,
            float(cfg.turn_commit_threshold),
            float(cfg.turn_commit_pause_sec),
            float(dia.config.pause_db),
            self._turn_checked - start,
        )
        self._turn_checked = start + checked
        if cut < 0:
            return
        cut += start
        # Head pads into the pause; the rest gets the pause as pre-roll
        # (silence only: no word is decoded twice, no onset is clipped).
        self._finalize_span(
            start, cut, self._take_preroll(start), max(cut, start + p_hi), cut_end=True
        )
        self._preroll_from = min(cut, start + p_lo)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._set_partial_tokens(cut, None)
        self._turn_commits += 1

    def _take_preroll(self, start: int) -> int:
        """ASR pad start for a span beginning at the last commit cut."""
        p, self._preroll_from = self._preroll_from, -1
        return p if 0 <= p <= start and start == self._committed else start

    def _maybe_early_commit(self, end: int) -> None:
        """Finalize the head of a long ongoing utterance at a pause.

        Silero only closes a segment after ``min_silence_duration``;
        meetings with short pauses produce 10–20 s segments whose pieces
        would wait for the segment end. Once the open utterance exceeds
        ``early_commit_sec``, cut at the quietest 0.12 s stretch that is
        at least ``early_commit_guard_sec`` behind the live edge (a real
        pause, or forced beyond 1.5x), and finalize everything before it.
        """
        cfg = self.config
        limit = float(cfg.early_commit_sec)
        if limit <= 0:
            return
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        if end - start < int(limit * sr):
            return
        # Throttle by stream position (deterministic for file / live).
        if end - self._last_commit_try < int(0.25 * sr):
            return
        self._last_commit_try = end
        guard = int(float(cfg.early_commit_guard_sec) * sr)
        lo = start + int(2.0 * sr)
        hi = end - guard
        if hi - lo < int(0.2 * sr):
            return
        audio = self._ring.slice(lo, hi)
        frame = int(0.02 * sr)
        nf = audio.size // frame
        if nf < 8:
            return
        db = 10.0 * np.log10(
            np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-10
        )
        win = max(1, int(round(0.12 / 0.02)))
        smooth = np.convolve(db, np.ones(win) / win, mode="same")
        k = int(np.argmin(smooth))
        p90 = float(np.percentile(db, 90))
        depth = float(cfg.early_commit_quiet_db)
        rel = float(cfg.early_commit_quiet_rel)
        if rel > 0:
            depth = min(depth, rel * (p90 - float(np.percentile(db, 5))))
        quiet = smooth[k] < p90 - depth
        factor = float(cfg.early_commit_force_factor)
        forced = factor > 0 and end - start >= int(factor * limit * sr)
        if not (quiet or forced):
            return
        cut = lo + k * frame + frame // 2
        self._finalize_span(start, cut, self._take_preroll(start), cut, cut_end=True)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._early_commits += 1

    def _request_polish(self, text: str, t0: float, t1: float) -> None:
        """Enqueue LFM stages without blocking realtime ASR emission."""
        text = (text or "").strip()
        if not text or self.polish_worker is None:
            return
        stages = resolve_stages(
            self.config.polish_level, self.config.polish.stages
        )
        if stages:
            self.polish_worker.request(
                text,
                self.config.polish_level,
                stages=stages,
                t0=t0,
                t1=t1,
                on_done=self._emit,
            )
        every = int(self.config.polish.summarize_every_finals)
        level = (self.config.polish_level or "").lower()
        want_sum = (
            every > 0
            or self.config.polish.summarize_on_flush
            or level in ("summarize", "summary")
        )
        if not want_sum:
            return
        self._polish_finals.append(text)
        self._polish_final_count += 1
        if every > 0 and self._polish_final_count % every == 0:
            self._request_summarize(t0=t0, t1=t1)

    def _request_summarize(
        self,
        *,
        t0: float = 0.0,
        t1: float = 0.0,
        clear: bool = False,
    ) -> None:
        if self.polish_worker is None or not self._polish_finals:
            return
        blob = "\n".join(self._polish_finals).strip()
        if not blob:
            return
        self.polish_worker.request(
            blob,
            STAGE_SUMMARIZE,
            stages=[STAGE_SUMMARIZE],
            t0=t0,
            t1=t1,
            on_done=self._emit,
            emit_each_stage=True,
        )
        if clear:
            self._polish_finals.clear()

    def flush(self) -> None:
        self._flush_tail()
        self.drain()
        self._flush_finish()

    def _flush_tail(self) -> None:
        end = self._ring.end
        if self._speech_started and end > self._buffer_start:
            sr = float(self.config.sample_rate)
            pad = int(float(self.config.vad_speech_pad_sec) * sr)
            start = self._buffer_start
            pad_start = (
                start if self._committed >= start else max(0, start - pad)
            )
            # Absolute ring slice so onset before speech_started is kept.
            self._finalize_span(start, end, max(pad_start, self._committed), end)

    def _flush_finish(self) -> None:
        if self.diarizer is not None:
            if isinstance(self.diarizer, Community1OnlineLabeler):
                try:
                    self.diarizer.finalize()
                except Exception:  # noqa: BLE001 — fail-open
                    pass
            for turn_ev in self.turn_merger.close_open():
                self._emit(turn_ev.to_dict())
            if self.config.relabel_on_flush:
                self.relabel_speakers()
        if self.config.polish.summarize_on_flush or (
            (self.config.polish_level or "").lower()
            in ("summarize", "summary")
        ):
            self._request_summarize(
                t0=0.0,
                t1=self._stream_time,
                clear=True,
            )
        self.reset()

    def reset(self) -> None:
        if self._finalizer is not None:
            self._finalizer.drain()
        self._ring.clear()
        self._buffer_start = 0
        self._committed = 0
        self._last_commit_try = 0
        self._last_turn_try = 0
        self._turn_checked = 0
        self._preroll_from = -1
        self._last_partial = None
        self._last_partial_sample = 0
        self._last_partial_start = -1
        self._last_partial_len = 0
        self._vad_fed = 0
        self._speech_started = False
        self._partial_t0 = 0.0
        self._last_partial_wall = 0.0
        self._last_partial_cost = 0.0
        if self._vad is not None:
            self._vad.reset()
        # Keep diarization prototypes across flush of one utterance buffer;
        # call reset_diarization() for a fresh speaker space.
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def relabel_speakers(self) -> list[dict]:
        """Session-level speaker re-clustering (Phase 17).

        Emits one ``speaker_relabel`` event listing every labeled piece of
        the session (since the last :meth:`reset_diarization`) with its live
        and corrected speaker id; hosts rewrite the stored transcript with
        it. Live labels and prototypes are unchanged.
        """
        dia = self.diarizer
        if not isinstance(dia, OnlineSpeakerClusterer):
            return []
        try:
            segs = dia.relabel()
        except Exception as exc:  # noqa: BLE001 — fail-open: keep live labels
            self._emit({"type": "metrics", "text": "relabel_failed", "warning": str(exc)})
            return []
        return self._emit_relabel(segs, final=True)

    def reset_diarization(self) -> None:
        """Clear online speaker prototypes and the transcript (new meeting)."""
        self.transcript.clear()
        if self.diarizer is not None:
            self.diarizer.reset()
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def close(self) -> None:
        """Release polish worker / session resources (idempotent)."""
        if self._finalizer is not None:
            self._finalizer.close()
            self._finalizer = None
        if self.polish_worker is not None:
            self.polish_worker.close()
            self.polish_worker = None
