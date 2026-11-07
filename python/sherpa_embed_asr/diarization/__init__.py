"""Unbounded online speaker diarization (anonymous ``spk_N``).

Mirrors suite online cosine centroids (``diarization/streaming.py``) but
**does not** hard-cap at suite ``MAX_SPEAKERS=3``. Product default is
unbounded with an RSS soft-cap (LRU / nearest merge).

Embedding sources:
  1. Optional WeSpeaker / sherpa speaker embedding ONNX (when present)
  2. Lightweight PCM band-energy fingerprint (always available fallback)

Phase 8: gap sticky (lower bar within ``speaker_gap_seconds``) to curb
oversegmentation.

Phase 11 (pipeline optimisation):

* **Speaker change detection inside a VAD segment.** Silero merges
  turns separated by short pauses, so one VAD segment frequently holds
  several speakers (real-voice eval: 31 turns → 6–11 segments). Labeling
  the whole segment with one id was the dominant DER term.
  The live pipeline calls :meth:`OnlineSpeakerClusterer.analyze` then
  :meth:`OnlineSpeakerClusterer.label_analyzed`. The convenience wrapper
  :meth:`OnlineSpeakerClusterer.label_segment` (PCM in, pieces out) is
  for tests and tools, not user voiceprint naming. It slides
  ``change_window_sec`` windows, splits where left/right context
  similarity drops below ``change_threshold``, snaps each cut to the
  quietest frame and labels each piece.
* **Duration-aware clustering.** Short pieces neither open a new
  speaker (``min_new_speaker_sec``) nor move centroids
  (``min_update_sec``); centroid updates are weighted by speech seconds.
* **Robustness.** Embedding-dimension mismatches (model ↔ fingerprint
  fallback) no longer raise from :meth:`assign`.

Package layout (was one module): :mod:`.options` (settings / result types),
:mod:`.online` (live assignment, embeddings, prototypes), :mod:`.relabel`,
:mod:`.change`, :mod:`.overlap`, :mod:`.refine` (mixins of the clusterer),
:mod:`.audio` (signal helpers). Every name of the old module is re-exported
here.
"""

from __future__ import annotations

from .audio import _clip_ov, _trim_pieces, _merge_adjacent, _pause_mask, _pause_center, _quietest, _l2_normalize, _band_energy_fingerprint  # noqa: F401 (re-export)
from .online import OnlineSpeakerClusterer  # noqa: F401
from .options import Embedder, DiarizationConfig, SpeakerPiece, SegmentAnalysis, _Prototype  # noqa: F401

__all__ = ["DiarizationConfig", "Embedder", "OnlineSpeakerClusterer", "SegmentAnalysis", "SpeakerPiece"]
