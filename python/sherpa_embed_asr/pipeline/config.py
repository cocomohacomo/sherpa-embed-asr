"""Harness configuration (``configs/*.json``) and diarizer selection."""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from ..config_schema import coerce as _coerce, schema_defaults
from ..diarization import DiarizationConfig, OnlineSpeakerClusterer
from ..events import TurnOptions


def provider_base(provider: str) -> str:
    """Return the EP name before an optional ``:config`` suffix."""
    return provider.split(":", 1)[0].strip().lower()


def find_model_part(model_dir: str, wanted: str, part: str) -> str:
    """A transducer file: ``wanted`` when it exists, else the folder's own
    ``<part>*.onnx`` (int8 / q8 first) — the same rule as the C++ engine
    (src/asr_model.cpp), so another sherpa-onnx model drops in by model_dir."""
    if wanted and Path(wanted).is_file():
        return wanted
    found = sorted(Path(model_dir).glob(f"{part}*.onnx"), key=lambda f: (not any(q in f.name for q in (".int8.", ".q8.")), f.name))
    return str(found[0]) if found else wanted


def resolve_provider_string(provider: str, root: Path) -> str:
    """The provider as given: ``cpu`` is the only product provider (any other
    value fails engine init, OpenVINO is not on the product path)."""
    del root
    return provider


@dataclass
@schema_defaults
class AsrHarnessConfig:
    """Engine settings. Defaults come from ``config_schema.json`` (the one
    place shared with the C++ engine; docs/CONFIG.md); fields here carry
    only the type and the reasoning behind the value."""

    model_dir: str
    vad_model_path: str
    vad_threshold: float
    # With diarization on, the VAD threshold is this instead (0 = vad_threshold):
    # 0.25 with the raw input to the speaker embeddings made the end-of-meeting
    # relabel worse (confusion +0.033 over 25 JA meetings); 0.35 keeps it and
    # most of the CER gain (docs/VAD_TUNING.md §5).
    vad_threshold_diarization: float
    # Phase 15: 0.5 s (was 0.25): fewer mid-sentence VAD cuts → lower CER
    # (ReazonSpeech del+sub 0.055→0.046); early commit bounds latency.
    vad_min_silence_duration: float
    vad_min_speech_duration: float
    # Extra audio around each VAD segment (onset/offset clip guard).
    vad_speech_pad_sec: float
    encoder: str
    decoder: str
    joiner: str
    tokens: str
    provider: str
    sample_rate: int
    num_threads_asr: int
    # Longest VAD segment: the engine cuts the VAD here (sherpa-onnx 2.x does
    # not split long speech itself; its buffer grew without bound). With
    # early commits the cut does not end the utterance (same finals); with
    # early_commit_sec=0 it is a hard split. 0 = no cut.
    max_speech_sec: float
    rtf_warn_threshold: float
    enable_diarization: bool
    # 0 = unbounded.
    max_speakers: int
    diarization_soft_cap: int
    # Phase8 embedding default (0.35).
    # Calibrated for CAM++ (cosine scale differs from ERes2Net: 0.35/0.20).
    diarization_similarity: float
    diarization_sticky_similarity: float
    diarization_speaker_memory: int
    diarization_gap_seconds: float
    diarization_sticky_max_sec: float
    diarization_relabel_threshold: float
    # Session mean removal before re-clustering (docs/DIAR_SAME_GENDER.md):
    # JA meeting DER relabeled 0.351 -> 0.254, per-speaker CER 0.510 -> 0.292.
    diarization_relabel_center: bool
    diarization_relabel_center_threshold: float
    # Live assignment: centred cosines may only split (docs/DIAR_SAME_GENDER.md):
    # JA meeting DER live 0.448 -> 0.415, per-speaker CER live 0.735 -> 0.590.
    diarization_live_center: bool
    diarization_live_center_threshold: float
    diarization_live_center_sticky: float
    diarization_live_center_min_pieces: int
    diarization_warmup_similarity: float
    diarization_live_raw_join: float
    diarization_relabel_raw_merge: float
    diarization_relabel_new_similarity: float
    diarization_relabel_alike_share: float
    diarization_relabel_alike_similarity: float
    diarization_relabel_micro_threshold: float
    diarization_live_relabel_sec: float
    # Over-count guards (docs/DIAR_OVERCOUNT.md): pieces shorter than
    # min_new_speaker_sec never open a speaker; past expected_speakers (a
    # prior, not a cap) a new one needs extra_speaker_min_sec; re-labeling
    # folds clusters with less than relabel_absorb_share of the session's
    # speech into the nearest larger one.
    diarization_min_new_speaker_sec: float
    diarization_unsettled_similarity: float
    diarization_expected_speakers: int
    diarization_extra_speaker_min_sec: float
    diarization_relabel_absorb_share: float
    # Phase 11: split VAD segments at speaker changes (embedding backend).
    diarization_change_detection: bool
    diarization_change_threshold: float
    diarization_change_window_sec: float
    diarization_change_hop_sec: float
    diarization_min_piece_sec: float
    # Cut only inside a pause (>= 0.1 s, 20 dB below p90) near the change
    # point (docs/DIAR_CHANGE_SPLIT.md). "quietest" (before) snapped to the
    # quietest 20 ms, often inside a word, and both sides then wrote the split
    # word: ReazonSpeech CER with diarization 15.0 -> 12.7 %, real-voice
    # meetings unchanged (short turns still split).
    diarization_change_cut: str
    diarization_change_snap_pause_sec: float
    diarization_change_snap_db: float
    # Phase 21: native session window-embedding cache (C++ FindTurnCut/Plan).
    diarization_embed_cache: bool
    diarization_embed_cache_max: int
    # Phase 21 P2: host = sherpa extractor; trunk = knf+ORT split CAM++.
    diarization_embed_backend: str
    diarization_trunk_model: str
    diarization_head_model: str
    diarization_embed_trunk_share: bool
    # Phase 21 P3: native overlaps whole-utterance ASR with LabelSegment.
    diarization_asr_parallel: bool
    # Turn merging: keep the speaker's turn open across aizuchi.
    turn_absorb_backchannel: bool
    turn_backchannel_seconds: float
    # Phase 14: 3D-Speaker CAM++ (Apache-2.0): EER 0.5 % vs 2.1 % and
    # 2.3x faster than ERes2Net-base on the real-voice eval (docs/PHASE14).
    embedding_model: str
    # Phase 12: pyannote segmentation-3.0 (NumPy; MIT) → overlap + aizuchi.
    # Missing file → feature off (no crash, reported on engine_ready).
    segmentation_model: str
    diarization_seg_overlap: bool
    diarization_seg_aizuchi: bool
    # Phase 21 P4: skip pyannote seg when Plan has a single span.
    diarization_seg_skip_no_change: bool
    # Python eval only. Host clusterer never loads a second ORT.
    diarization_frame_refine: bool
    diarization_pause_split_sec: float
    diarization_seg_change_split: bool
    diarization_seg_change_min_sec: float
    diarization_embedder: str
    # host = anonymous spk_N; native = C++ identification; oed = alias.
    diarization_backend: str
    voiceprint_bundle: str
    voiceprint_store: str
    voiceprint_calibration: str
    voiceprint_policy: str
    voiceprint_pin_identified: bool
    voiceprint_link_unverified: bool
    voiceprint_promote_min_sec: float
    voiceprint_promote_every_sec: float
    voiceprint_create_store: bool
    # retired (the in-process LLM polish): accepted and ignored, the engine warns
    # polish_retired; an external LLM reads llm_context (docs/LLM_INTERFACE.md)
    polish_level: str
    # Intermediate partial Offline decodes (UI); disable for CER RTF gate.
    emit_partials: bool
    # Phase 14: finalize the head of long utterances at pauses (latency).
    # 0 disables (then max_speech_sec hard-splits long speech).
    early_commit_sec: float
    early_commit_guard_sec: float
    # A cut needs a 0.12 s stretch this many dB below the loud level (p90).
    early_commit_quiet_db: float
    # Noise-adaptive pause test: required depth is also capped at this
    # fraction of the window's dynamic range (p90 - p5). In noise no
    # stretch is 35 dB down, so cuts were forced mid-sentence at 1.5x and
    # the multi-sentence final dropped words (docs/EARLY_COMMIT_NOISE.md).
    # Clean audio keeps the 35 dB rule. 0 = fixed dB only (<= this change).
    early_commit_quiet_rel: float
    # Kanji numerals in finals / partials: "digits" (十八歳 → 18歳, keeps
    # idioms such as 十分・一方・万一) or "kanji" (raw ASR output).
    numerals: str
    # Sentence-end mark at a commit cut only when log P(end)/P(continue)
    # exceeds this (python/C++ punctuation model).
    punct_cut_end_threshold: float
    # Force a cut at the quietest point once the utterance reaches
    # factor x early_commit_sec even without a real pause (0 = never).
    early_commit_force_factor: float
    # Phase 16: partial refresh cadence; "wall" (live) or "stream" (eval).
    partial_interval_sec: float
    partial_clock: str
    # Each partial re-decodes the whole open utterance, so a fixed cadence
    # costs O(length^2). > 0: the next partial also waits until the open
    # utterance is (1 + growth) x as long as at the previous partial, which
    # bounds partial work to ~(1 + 1/growth) x the final decode. 0 = off.
    partial_growth: float
    # Wall clock (live): keep partial decodes to at most this share of wall
    # time — after a partial that took w seconds, wait w * (1/duty - 1).
    # Each partial re-decodes the whole open utterance (up to ~12 s), so on
    # a slow PC a fixed 0.2 s cadence ran back to back and starved capture /
    # finals. Fast PCs keep the 0.2 s cadence. 0 or >= 1 = off.
    partial_max_duty: float
    # Noise heard as a word (「うん」「あっ」 in a pause): an ASR result of at
    # most ``short_text_max_chars`` characters whose mean token log-prob is
    # below this is dropped (real short speech is ~ -0.1; noise ~ -1).
    # None = off. docs/REAZON_EVAL.md (ReazonSpeech: fragments 39 → 19).
    short_text_min_logprob: Optional[float]
    short_text_max_chars: int
    # Zeros prepended to every ASR input (seconds). The JA Zipformer often
    # drops the first phrase of a VAD segment that starts right at speech;
    # 0.2-1.0 s cut deletions ~5x on JSUT (docs/ASR_LEAD_PAD.md). Character
    # times are shifted back, so diarization / punctuation are unaffected.
    asr_lead_pad_sec: float
    # Zeros appended to every ASR input (seconds). A segment cut right after
    # speech (commit cuts) can lose most of its text without trailing
    # frames (docs/CER_TARGET.md).
    asr_tail_pad_sec: float
    # Phase 16: commit the open utterance at a short pause (>= 0.15 s,
    # below VAD min_silence) when the voice changes across it (needs the
    # embedding model; language independent). Meeting turns separated by
    # < 0.5 s otherwise wait for early_commit_sec.
    turn_commit: bool
    turn_commit_window_sec: float
    turn_commit_threshold: float
    turn_commit_pause_sec: float
    turn_commit_guard_sec: float
    # How often turn-commit may run (Phase 24; was hard-coded 0.25 s).
    turn_commit_interval_sec: float
    # "piece" = decode every speaker piece separately;
    # "segment" (Phase 17/24 default) = one decode split by char time, and
    # enables diar∥ASR overlap for e2e RTF < 0.2 on the target PC.
    asr_unit: str
    # Phase 17: emit a speaker_relabel event (offline re-clustering of the
    # whole session) when the stream is flushed.
    relabel_on_flush: bool
    # Character start times lead the audio slightly; shift before assigning.
    asr_split_shift_sec: float
    # Phase 16 (off: no gain measured, docs/PHASE16): commit at completed
    # sentences (needs partials + punct model).
    sentence_commit: bool
    sentence_commit_min_sec: float
    sentence_commit_gap_sec: float
    sentence_commit_guard_sec: float
    sentence_commit_logodds: float
    sentence_commit_min_evidence: int
    # Phase 13: utterances decoded on a thread pool sharing one recognizer
    # (sherpa releases the GIL). 1 = serial; 0 = auto (cores-1, max 4).
    parallel_workers: int
    # ORT threads of the recognizer when parallel_workers > 1 (the pool and
    # the partials share it). 1 = best throughput; 0 = num_threads_asr
    # (faster partials: docs/ASR_PATH_PLAN.md §5).
    asr_pool_threads: int
    # Text post-processing: "model" (pause-aware lexical 、/。, Phase 14),
    # "rule" (。/？ at utterance end only) or "off".
    punctuation: str
    # Phase 18 conversational model (CC BY-SA 4.0); punct_ja_cv.tsv = CC0 alt.
    punct_model_path: str
    # BiGRU model mixed with the log-linear one (docs/PUNCT_NN.md); "" = off.
    punct_nn_model_path: str
    # Suite-format term dictionary JSON ([{term, aliases[]}]); "" = none.
    dictionary_path: str
    # Phase 16: dictionary terms bias the decoder (hotwords; switches to
    # modified_beam_search). 0 = off (alias / fuzzy correction only).
    # Per-term score = boost, else this x length factor (0.3 / 0.6 / 1.0 for
    # 1 / 2 / >= 3 chars); beam 8 (16: +1 term hit, +17% ASR time).
    # docs/DICTIONARY.md. 1.5 / 4 before: 8 of 27 JSUT term hits.
    hotwords_score: float
    max_active_paths: int
    # the finals' recognizer: modified_beam_search (default; live terms apply on
    # the next decode) or greedy_search (False; beam only with hotwords)
    asr_beam_search: bool
    # LLM accuracy interface (docs/LLM_INTERFACE.md): emit an llm_session
    # event and one llm_context event per final (with a final "id"). Output
    # only: the consumer handles the LLM result. Python only for now.
    llm_context: bool
    # Tokens below this mean log-prob are listed as low-confidence ranges.
    llm_context_low_logprob: float
    # Kana reading of raw_text: "auto" (the host's reader when it set one) or "off".
    llm_context_reading: str
    debug: bool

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

        return replace(
            self,
            model_dir=model_dir,
            vad_model_path=_p(self.vad_model_path),
            encoder=find_model_part(model_dir, _model_file(self.encoder), "encoder"),
            decoder=find_model_part(model_dir, _model_file(self.decoder), "decoder"),
            joiner=find_model_part(model_dir, _model_file(self.joiner), "joiner"),
            tokens=_model_file(self.tokens),
            provider=resolve_provider_string(self.provider, root),
            embedding_model=_p(self.embedding_model),
            segmentation_model=_p(self.segmentation_model),
            diarization_trunk_model=_p(self.diarization_trunk_model),
            diarization_head_model=_p(self.diarization_head_model),
            dictionary_path=_p(self.dictionary_path),
            punct_model_path=_p(self.punct_model_path),
            punct_nn_model_path=_p(self.punct_nn_model_path),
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
            relabel_alike_share=self.diarization_relabel_alike_share,
            relabel_alike_similarity=self.diarization_relabel_alike_similarity,
            warmup_similarity=self.diarization_warmup_similarity,
            live_raw_join=self.diarization_live_raw_join,
            relabel_raw_merge=self.diarization_relabel_raw_merge,
            relabel_new_similarity=self.diarization_relabel_new_similarity,
            live_relabel_sec=self.diarization_live_relabel_sec,
            min_new_speaker_sec=self.diarization_min_new_speaker_sec,
            unsettled_similarity=self.diarization_unsettled_similarity,
            expected_speakers=self.diarization_expected_speakers,
            extra_speaker_min_sec=self.diarization_extra_speaker_min_sec,
            relabel_absorb_share=self.diarization_relabel_absorb_share,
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
            embed_cache=self.diarization_embed_cache,
            embed_cache_max=self.diarization_embed_cache_max,
            embed_backend=self.diarization_embed_backend,
            trunk_model=self.diarization_trunk_model,
            head_model=self.diarization_head_model,
            embed_trunk_share=self.diarization_embed_trunk_share,
            backchannel_seconds=self.turn_backchannel_seconds,
            segmentation_model=self.segmentation_model,
            seg_overlap=self.diarization_seg_overlap,
            seg_aizuchi=self.diarization_seg_aizuchi,
            seg_skip_no_change=self.diarization_seg_skip_no_change,
            frame_refine=self.diarization_frame_refine,
            pause_split_sec=self.diarization_pause_split_sec,
            seg_change_split=self.diarization_seg_change_split,
            seg_change_min_sec=self.diarization_seg_change_min_sec,
            embedder=self.diarization_embedder,
        )

    def turn_options(self) -> TurnOptions:
        return TurnOptions(
            absorb_backchannel=self.turn_absorb_backchannel,
            backchannel_seconds=self.turn_backchannel_seconds,
        )


def default_oed_calibration_path(root: Optional[Path] = None) -> Path:
    """Product CAM++ host calibration (Vox-fitted).

    ``sherpa-campp-zh-host-ja.json`` is opt-in via ``OED_CALIBRATION``:
    JVS read-aloud fit did not beat Vox on JVNV coverage / meeting
    identified-rate (docs/PHASE20_DER_RTF_OED.md).
    """
    if root is None:
        root = Path(__file__).resolve().parents[3]
    return Path(root) / "configs" / "calibration" / (
        "sherpa-campp-zh-host-default.json"
    )


def _oed_options_from_config(config: AsrHarnessConfig):
    """Build ``OedOptions`` from env + Phase 20 refine/embedder fields."""
    from oed.integrations.sherpa_embed_asr import OedOptions

    o = OedOptions.from_env()
    if not o.calibration:
        cal = default_oed_calibration_path()
        if cal.is_file():
            o.calibration = str(cal)
    if config.diarization_embedder:
        o.embedder = str(config.diarization_embedder)
    o.frame_refine = bool(config.diarization_frame_refine)
    o.pause_split_sec = float(config.diarization_pause_split_sec)
    o.seg_change_split = bool(config.diarization_seg_change_split)
    o.seg_change_min_sec = float(config.diarization_seg_change_min_sec)
    return o


def build_diarizer(
    config: AsrHarnessConfig,
    warnings: Optional[list[str]] = None,
) -> Optional[OnlineSpeakerClusterer]:
    """The online speaker clusterer for ``config`` (None when off).

    ``SHERPA_EMBED_ASR_DIARIZER_FACTORY=module[:function]`` swaps in another
    clusterer with this signature (e.g. ``oed.integrations.sherpa_embed_asr``).
    ``diarization.backend=native`` (and compat alias ``oed``) selects that
    Python reference factory when the env is unset. The C++ engine implements
    the same overlay itself. Falls back to the host clusterer if oed is
    missing.
    """
    if not config.enable_diarization:
        return None
    factory = os.environ.get("SHERPA_EMBED_ASR_DIARIZER_FACTORY", "").strip()
    backend = str(config.diarization_backend).strip().lower()
    if not factory and backend in ("oed", "native"):
        factory = "oed.integrations.sherpa_embed_asr"
    if factory:
        try:
            mod, _, fn = factory.partition(":")
            builder = getattr(
                importlib.import_module(mod), fn or "build_diarizer"
            )
            if factory.startswith("oed."):
                return builder(
                    config, warnings, options=_oed_options_from_config(config)
                )
            return builder(config, warnings)
        except Exception as exc:  # noqa: BLE001 — product fallback
            if warnings is not None:
                warnings.append(f"oed_unavailable: {exc}")
            return OnlineSpeakerClusterer(config.diarization_config())
    del warnings  # kept for callers; no backend fallbacks any more
    return OnlineSpeakerClusterer(config.diarization_config())
