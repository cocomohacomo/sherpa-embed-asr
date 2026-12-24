"""Diarization settings and result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

import numpy as np

from ..config_schema import default as _default

Embedder = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class DiarizationConfig:
    """Online clustering knobs (suite-named where semantics match).

    Knobs that are engine settings take the product default from
    ``config_schema.json`` (same as AsrHarnessConfig and the C++
    DiarizationOptions); the rest are component internals."""

    enabled: bool = False
    # 0 = unbounded; soft_cap is memory guard only (NOT suite hard N=3).
    max_speakers: int = _default("max_speakers")
    soft_cap: int = _default("diarization_soft_cap")
    # Cosine match bar (lower → fewer new speakers). Suite community≈0.2.
    similarity_threshold: float = _default("diarization_similarity")
    # Within speaker_gap_seconds, reuse last speaker if sim >= this (≤ main).
    sticky_similarity: float = _default("diarization_sticky_similarity")
    # Phase 16: sticky continuation only for pieces shorter than this.
    # Long pieces (e.g. back-to-back early-commit segments) have reliable
    # embeddings; stickiness merged similar voices (cos 0.33 ≥ sticky 0.30).
    sticky_max_sec: float = _default("diarization_sticky_max_sec")
    # Phase 17 session re-labeling (relabel()): pieces >= relabel_min_sec
    # join streaming micro-clusters (cos >= relabel_micro_threshold), which
    # average-linkage AHC merges down to relabel_threshold.
    relabel_micro_threshold: float = _default("diarization_relabel_micro_threshold")
    relabel_threshold: float = _default("diarization_relabel_threshold")
    # Session mean removal before re-clustering: the embedding mean of the
    # session's long pieces (language / channel / room, shared by everyone)
    # is subtracted, which spreads same-gender voices apart (JVNV clips:
    # clustering accuracy 0.914 -> 0.980). Cosines shrink, so it has its
    # own merge threshold.
    relabel_center: bool = _default("diarization_relabel_center")
    relabel_center_threshold: float = _default("diarization_relabel_center_threshold")
    # Live assignment also checks session-centred cosines once enough long
    # pieces exist (the mean of the recorded long pieces is subtracted from
    # the piece and every prototype). They may only split: joining needs the
    # raw AND the centred cosine (docs/DIAR_SAME_GENDER.md).
    live_center: bool = _default("diarization_live_center")
    live_center_threshold: float = _default("diarization_live_center_threshold")
    live_center_sticky: float = _default("diarization_live_center_sticky")
    live_center_min_pieces: int = _default("diarization_live_center_min_pieces")
    relabel_min_sec: float = 1.0
    relabel_max_items: int = 20000
    relabel_short_follow: bool = True
    relabel_min_cluster_sec: float = _default("diarization_relabel_min_cluster_sec")
    # ... or fewer, when its voice is unlike (cosine below this) every other
    # cluster's (0 = off: only relabel_min_cluster_sec counts).
    relabel_new_similarity: float = _default("diarization_relabel_new_similarity")
    # Clusters whose voices as recorded are this close are one speaker,
    # whatever the centred cosine says (0 = off).
    relabel_raw_merge: float = _default("diarization_relabel_raw_merge")
    # live_center: the join threshold until the session mean is known (the
    # higher of it and similarity_threshold), and the raw cosine from which a
    # piece joins whatever the centred one says (0 = off).
    warmup_similarity: float = _default("diarization_warmup_similarity")
    live_raw_join: float = _default("diarization_live_raw_join")
    # Final re-labeling: clusters with less than this share of the session's
    # speech go to the nearest larger one (0 = off).
    relabel_absorb_share: float = _default("diarization_relabel_absorb_share")
    # ... and those with less than this share when their voice as recorded is
    # like (cosine at least this) a larger cluster's: one person's other mood.
    relabel_alike_share: float = _default("diarization_relabel_alike_share")
    relabel_alike_similarity: float = _default("diarization_relabel_alike_similarity")
    # Phase 19: every live_relabel_sec of stream, re-cluster the session and
    # rebuild the live prototypes from the corrected clusters (0 = off).
    live_relabel_sec: float = _default("diarization_live_relabel_sec")
    live_relabel_min_pieces: int = 6
    speaker_memory: int = _default("diarization_speaker_memory")
    speaker_gap_seconds: float = _default("diarization_gap_seconds")
    embedding_model: str = ""
    sample_rate: int = _default("sample_rate")
    # --- Phase 11: in-segment speaker change detection -----------------
    change_detection: bool = _default("diarization_change_detection")
    change_window_sec: float = _default("diarization_change_window_sec")
    change_hop_sec: float = _default("diarization_change_hop_sec")
    # cos(left context, right context) below this → speaker change.
    change_threshold: float = _default("diarization_change_threshold")
    # Phase 15: a candidate cut inside a real pause (>= pause_min_sec of
    # frames below p90 - pause_db) uses this relaxed bar instead. Longer
    # VAD segments (min_silence 0.5 s) otherwise hide turn changes.
    pause_change_threshold: float = _default("diarization_pause_change_threshold")  # tried 0.45–0.65: no gain (PHASE15)
    pause_min_sec: float = 0.25
    pause_db: float = 30.0
    # Pieces shorter than this are never produced by a split.
    min_piece_sec: float = _default("diarization_min_piece_sec")
    # Where a change cut lands (docs/DIAR_CHANGE_SPLIT.md): "quietest" = the
    # quietest 20 ms within +-hop/2 (often inside a word -> both sides wrote
    # the split word); "pause" = the middle of a pause (>= change_snap_pause_sec
    # below p90 - pause_db) within +-hop/2, else the quietest frame;
    # "pause_only" = no cut without such a pause.
    change_cut: str = _default("diarization_change_cut")
    change_snap_pause_sec: float = _default("diarization_change_snap_pause_sec")
    change_snap_db: float = _default("diarization_change_snap_db")
    # Native session window-embedding cache (C++ PHASE21). Python keeps a
    # per-call cache in find_turn_cut only; these knobs mirror the schema
    # so config files round-trip.
    embed_cache: bool = _default("diarization_embed_cache")
    embed_cache_max: int = _default("diarization_embed_cache_max")
    # Phase 21 P2 (native): host = sherpa; trunk = knf+ORT split CAM++.
    # Python OnlineSpeakerClusterer stays on sherpa; these mirror schema.
    embed_backend: str = _default("diarization_embed_backend")
    trunk_model: str = _default("diarization_trunk_model")
    head_model: str = _default("diarization_head_model")
    embed_trunk_share: bool = _default("diarization_embed_trunk_share")
    # Pieces shorter than this cannot open a new speaker (noisy emb).
    min_new_speaker_sec: float = _default("diarization_min_new_speaker_sec")
    # A speaker with less than min_new_speaker_sec of speech so far (the first
    # voice of a session may be a word) is not settled: its embedding is as
    # unsure as such a piece's, so a longer piece this close to it is that
    # speaker, not a new one (0 = off; docs/DIAR_OVERCOUNT.md).
    unsettled_similarity: float = _default("diarization_unsettled_similarity")
    # Expected number of speakers (0 = none): a prior, not a cap. Past it a
    # new speaker needs a piece of at least extra_speaker_min_sec.
    expected_speakers: int = _default("diarization_expected_speakers")
    extra_speaker_min_sec: float = _default("diarization_extra_speaker_min_sec")
    # Pieces shorter than this do not update centroids.
    min_update_sec: float = 1.5
    # Short pieces: True = Phase 11 order (sticky to last speaker first),
    # False = nearest established voice (aizuchi-friendly).
    short_piece_sticky: bool = False
    # Edge-silence trim for speaker-turn timing: frames quieter than the
    # segment's loud level (p90) minus this many dB. 0 disables.
    trim_silence_db: float = _default("diarization_trim_silence_db")
    # Pieces / overlap ranges up to this long are flagged as backchannel.
    backchannel_seconds: float = _default("turn_backchannel_seconds")
    # --- Phase 12: pyannote segmentation-3.0 (pure NumPy, no 2nd ORT) ------
    segmentation_model: str = ""
    # Frames with two local speakers → overlap range + partner voice.
    seg_overlap: bool = _default("diarization_seg_overlap")
    seg_min_overlap_sec: float = 0.2
    # Exclusive run of another local speaker inside a piece → aizuchi piece.
    seg_aizuchi: bool = _default("diarization_seg_aizuchi")
    seg_min_aizuchi_sec: float = 0.25
    # Phase 21 P4: skip segmentation-3.0 when Plan found no change cut.
    seg_skip_no_change: bool = _default("diarization_seg_skip_no_change")
    # Python eval only (file DER). Native and the live product leave off.
    frame_refine: bool = _default("diarization_frame_refine")
    pause_split_sec: float = _default("diarization_pause_split_sec")
    seg_change_split: bool = _default("diarization_seg_change_split")
    seg_change_min_sec: float = _default("diarization_seg_change_min_sec")
    # Product host always uses the sherpa-onnx extractor. ``ort`` is an
    # eval hint for the oed factory only; this clusterer ignores it.
    embedder: str = _default("diarization_embedder")


class SpeakerPiece(NamedTuple):
    """Labeled sub-span of a VAD segment (samples relative to segment).

    ``start``/``end`` tile the segment (ASR cut points). ``speech_start``
    / ``speech_end`` trim edge silence (VAD hangover, bridged pauses) for
    speaker-turn timing.
    """

    start: int
    end: int
    speaker: str
    speech_start: int = -1
    speech_end: int = -1
    # Simultaneous second voice: ((start, end, speaker|None), ...) relative.
    overlaps: tuple[tuple[int, int, Optional[str]], ...] = ()


@dataclass
class SegmentAnalysis:
    """Audio-only features of one VAD segment (see ``analyze``)."""

    audio: np.ndarray
    sample_rate: int
    spans: list[tuple[int, int]]
    embeddings: list[Optional[np.ndarray]]
    window_starts: list[int]
    window_embeddings: Optional[np.ndarray]
    seg_classes: Optional[np.ndarray]


@dataclass
class _Prototype:
    spk_id: str
    centroid: np.ndarray
    weight: float = 1.0
    last_end: float = 0.0
    touch: int = 0
    # Pieces assigned to this id (new / update / touch / gap reuse / overlap
    # partner); retract() undoes a speaker only while this is unchanged.
    uses: int = 1
    # False once the prototype was merged or rebuilt (not undoable).
    retractable: bool = True
