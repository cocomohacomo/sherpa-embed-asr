"""Harness configuration (``configs/*.json``) and diarizer selection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from ..community1 import Community1OnlineLabeler, models_ready
from ..diarization import DiarizationConfig, OnlineSpeakerClusterer
from ..events import TurnOptions
from ..polish import PolishConfig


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
    # Session mean removal before re-clustering (docs/DIAR_SAME_GENDER.md):
    # JA meeting DER relabeled 0.351 -> 0.254, per-speaker CER 0.510 -> 0.292.
    diarization_relabel_center: bool = True
    diarization_relabel_center_threshold: float = 0.2
    # Live assignment: centred cosines may only split (docs/DIAR_SAME_GENDER.md):
    # JA meeting DER live 0.448 -> 0.415, per-speaker CER live 0.735 -> 0.590.
    diarization_live_center: bool = True
    diarization_live_center_threshold: float = 0.2
    diarization_live_center_sticky: float = 0.1
    diarization_live_center_min_pieces: int = 6
    diarization_relabel_micro_threshold: float = 0.7
    diarization_live_relabel_sec: float = 30.0
    # Phase 11: split VAD segments at speaker changes (embedding backend).
    diarization_change_detection: bool = True
    diarization_change_threshold: float = 0.35
    diarization_change_window_sec: float = 1.5
    diarization_change_hop_sec: float = 0.75
    diarization_min_piece_sec: float = 1.0
    # Cut only inside a pause (>= 0.1 s, 20 dB below p90) near the change
    # point (docs/DIAR_CHANGE_SPLIT.md). "quietest" (before) snapped to the
    # quietest 20 ms, often inside a word, and both sides then wrote the split
    # word: ReazonSpeech CER with diarization 15.0 -> 12.7 %, real-voice
    # meetings unchanged (short turns still split).
    diarization_change_cut: str = "pause_only"
    diarization_change_snap_pause_sec: float = 0.1
    diarization_change_snap_db: float = 20.0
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
    # LLM accuracy interface (docs/LLM_INTERFACE.md): emit an llm_session
    # event and one llm_context event per final (with a final "id"), and
    # accept guarded corrections (apply_llm_correction). Python only for now.
    llm_context: bool = False
    # Tokens below this mean log-prob are listed as low-confidence ranges.
    llm_context_low_logprob: float = -1.0
    # Kana reading of raw_text: "auto" (pykakasi when installed) or "off".
    llm_context_reading: str = "auto"
    debug: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> "AsrHarnessConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict) -> "AsrHarnessConfig":
        """Build from a ``configs/*.json`` object via ``config_schema.json``.

        Missing keys keep the dataclass default (the C++ engine reads the
        same file through the same schema; see ``config_schema``).
        """
        import typing

        from ..config_schema import MISSING, lookup, python_entries

        hints = typing.get_type_hints(cls)
        kw: dict = {}
        for entry in python_entries():
            key = entry["key"]
            value = lookup(data, entry["json"])
            if value is MISSING:
                continue
            kw[key] = _coerce(value, hints[key], key)
        if "diarization_backend" in kw:
            kw["diarization_backend"] = (
                str(kw["diarization_backend"]).strip().lower() or cls.diarization_backend
            )
        residency = kw.get("polish_residency", cls.polish_residency)
        polish_obj = data.get("polish", {})
        kw["polish"] = PolishConfig.from_json_obj(
            polish_obj if isinstance(polish_obj, dict) else {}, residency=residency
        )
        return cls(**kw)

    def resolve(self, root: Path | None = None) -> "AsrHarnessConfig":
        """Absolute paths + env opt-ins; every other field is copied.

        ``root`` defaults to the install root (``install_root``), not the
        current directory, so embedded hosts can run from anywhere.
        """
        from ..install_root import discover_install_root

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
            relabel_center=self.diarization_relabel_center,
            relabel_center_threshold=self.diarization_relabel_center_threshold,
            live_center=self.diarization_live_center,
            live_center_threshold=self.diarization_live_center_threshold,
            live_center_sticky=self.diarization_live_center_sticky,
            live_center_min_pieces=self.diarization_live_center_min_pieces,
            relabel_micro_threshold=self.diarization_relabel_micro_threshold,
            live_relabel_sec=self.diarization_live_relabel_sec,
            embedding_model=self.embedding_model,
            sample_rate=self.sample_rate,
            change_detection=self.diarization_change_detection,
            change_threshold=self.diarization_change_threshold,
            change_window_sec=self.diarization_change_window_sec,
            change_hop_sec=self.diarization_change_hop_sec,
            min_piece_sec=self.diarization_min_piece_sec,
            change_cut=self.diarization_change_cut,
            change_snap_pause_sec=self.diarization_change_snap_pause_sec,
            change_snap_db=self.diarization_change_snap_db,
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


def _coerce(value, hint, key: str):  # noqa: ANN001, ANN202
    """JSON value → the dataclass field type (Optional[X] keeps None)."""
    import typing

    args = typing.get_args(hint)
    if args and type(None) in args:
        if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "null", "off")):
            return None
        hint = next(a for a in args if a is not type(None))
    try:
        if hint is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if hint is int:
            return int(value)
        if hint is float:
            return float(value)
        if hint is str:
            return str(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"config {key!r}: cannot read {value!r} as {getattr(hint, '__name__', hint)}") from exc
    return value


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
        from ..native_runtime import ort_coexistence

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
