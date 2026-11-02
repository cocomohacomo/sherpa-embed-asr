"""ONNX Runtime incremental speaker diarization (community-1).

Ported from whisper-diarization-suite ``diarization/streaming.py`` (MIT).
CPU-only product path; no suite checkout required.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .activity import (
    exclusive_speaker_spans,
    merge_regions,
    overlap_regions,
    speaker_masks,
    speaker_spans,
)
from .features import flat_mono_f32, kaldi_fbank, log_mel_fbank
from .models import (
    EMBEDDING_ONNX,
    PROJECTION_BIAS,
    PROJECTION_WEIGHT,
    SEGMENTATION_ONNX,
    Community1ModelError,
    require_model_file,
)

MAX_SPEAKERS = 3


@dataclass(frozen=True)
class SpeakerTurn:
    """Speaker span; times are relative to the diarize() chunk start."""

    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Community1Config:
    """Knobs for ``PyannoteStreamingDiarizer`` (suite-compatible names)."""

    max_speakers: int = 3
    similarity_threshold: float = 0.2
    speaker_memory: int = 50
    speaker_merge_threshold: float = 0.0
    speaker_embedding: str = "encoder_mean"
    num_threads: int = 2
    model_dir: str = ""

    def __post_init__(self) -> None:
        if self.max_speakers < 1:
            object.__setattr__(self, "max_speakers", 1)
        if self.max_speakers > MAX_SPEAKERS:
            object.__setattr__(self, "max_speakers", MAX_SPEAKERS)
        if self.speaker_embedding not in ("encoder_mean", "community1"):
            raise ValueError(
                "speaker_embedding must be encoder_mean|community1"
            )


# 同梱する ONNX。入手元は Hugging Face の
# altunenes/speaker-diarization-community-1-onnx（segmentation）と
# welcomyou/pyannote-community-1-onnx-split（embedding）。実行時は取得しない。
_SEGMENTATION_FILE = SEGMENTATION_ONNX
_EMBEDDING_FILE = EMBEDDING_ONNX
_WINDOW_SECONDS = 10.0
_EMBED_SECONDS = 3.0
# これより短い音声の埋め込みは揺れが大きい。新しい話者を作らず、
# 重心も更新しない（既存の話者への割り当てにだけ使う）。
_MIN_EMBED_SECONDS = 1.0
# まとめ直しで、単独の発話がこれより短い話者は独立させず、最も近い話者へ入れる。
_MIN_SPEAKER_SECONDS = 2.0
_SAMPLE_RATE = 16000


@dataclass
class _Centroid:
    label: str
    vector: np.ndarray
    count: int


@dataclass(frozen=True)
class _LocalSpeaker:
    """窓の中の話者 1 人（まとめ直しのために残す）。時刻は呼び出しの先頭が 0。"""

    call: int
    window: int
    spans: tuple[tuple[float, float], ...]
    vector: np.ndarray
    seconds: float  # 埋め込みに使った単独の発話の長さ
    trusted: bool
    label: str  # その時点で付けた話者


class SpeakerCluster:
    """埋め込みを最大 3 話者の重心へ増分で割り当てる。"""

    def __init__(
        self, max_speakers: int = 3, threshold: float = 0.75, *, memory: int = 0
    ) -> None:
        if max_speakers < 1:
            raise ValueError("max_speakers は 1 以上です。")
        self._max_speakers = min(max_speakers, MAX_SPEAKERS)
        self._threshold = threshold
        # 重心の更新で、過去の埋め込みに持たせる重みの上限（件数）。0 は無制限。
        self._memory = memory
        self._centroids: list[_Centroid] = []
        # 次に作る話者の番号。統合で重心が減っても、同じ名前を二度使わない。
        self._next_label = 0

    @property
    def size(self) -> int:
        """保持している話者数。"""
        return len(self._centroids)

    def assign(self, embedding: np.ndarray) -> str:
        """コサイン類似度で既存話者へ付ける。枠が埋まっていれば最近傍へマージする。"""
        vector = _unit(np.asarray(embedding, dtype=np.float64).reshape(-1))
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("話者埋め込みが不正です。")
        if not self._centroids:
            return self._add(vector)
        scores = [
            _cosine(vector, centroid.vector) for centroid in self._centroids
        ]
        best = int(np.argmax(np.asarray(scores)))
        at_capacity = len(self._centroids) >= self._max_speakers
        if scores[best] >= self._threshold or at_capacity:
            self._update(best, vector)
            return self._centroids[best].label
        return self._add(vector)

    def assign_window(self, embeddings: dict[int, np.ndarray]) -> dict[int, str]:
        """同じ窓の、信頼できる埋め込みをまとめて全体の話者へ割り当てる。

        - 同じ窓で分かれた話者は、別々の全体話者にする。
        - 類似度がしきい値未満なら、枠が空いていれば新しい話者にする。
        - 重心は、しきい値以上で一致したときだけ更新する。
          枠が埋まって仕方なく割り当てた埋め込みでは更新しない。
        """
        vectors = _checked_units(embeddings)
        locals_ = sorted(vectors)
        scores = self._scores(vectors, locals_)
        room = self._max_speakers - len(self._centroids)
        plan = _best_plan(
            locals_,
            scores,
            pools=[
                [*range(len(self._centroids)), *([None] if room > 0 else [])]
                for _local in locals_
            ],
            new_score=self._threshold,
            room=room,
        )
        mapping: dict[int, str] = {}
        for local_id, choice in zip(locals_, plan):
            if choice is None:
                mapping[local_id] = self._add_or_nearest(vectors[local_id])
                continue
            mapping[local_id] = self._centroids[choice].label
            if scores[local_id][choice] >= self._threshold:
                self._update(choice, vectors[local_id])
        return mapping

    def match_window(
        self,
        embeddings: dict[int, np.ndarray],
        taken: set[str],
    ) -> dict[int, str]:
        """短い（信頼できない）埋め込みを、既存の話者へ割り当てる。

        ``taken`` は同じ窓で既に使った話者。重心は更新しない。
        既存の話者で足りないときだけ、枠が空いていれば新しく作る。
        """
        vectors = _checked_units(embeddings)
        locals_ = sorted(vectors)
        scores = self._scores(vectors, locals_)
        free = [
            index
            for index, centroid in enumerate(self._centroids)
            if centroid.label not in taken
        ]
        room = self._max_speakers - len(self._centroids)
        plan = _best_plan(
            locals_,
            scores,
            pools=[[*free, *([None] if room > 0 else [])] for _local in locals_],
            # 既存の話者を必ず優先させるため、新規は大きく減点する。
            new_score=-10.0,
            room=room,
        )
        mapping: dict[int, str] = {}
        for local_id, choice in zip(locals_, plan):
            if choice is None:
                mapping[local_id] = self._add_or_nearest(vectors[local_id])
            else:
                mapping[local_id] = self._centroids[choice].label
        return mapping

    def _add_or_nearest(self, vector: np.ndarray) -> str:
        """枠が空いていれば新しい話者、埋まっていれば最も近い話者。"""
        if len(self._centroids) < self._max_speakers:
            return self._add(vector)
        scores = [_cosine(vector, centroid.vector) for centroid in self._centroids]
        return self._centroids[int(np.argmax(scores))].label

    def _scores(
        self,
        vectors: dict[int, np.ndarray],
        locals_: list[int],
    ) -> dict[int, list[float]]:
        return {
            local_id: [
                _cosine(vectors[local_id], centroid.vector)
                for centroid in self._centroids
            ]
            for local_id in locals_
        }

    def _add(self, vector: np.ndarray) -> str:
        label = f"SPEAKER_{self._next_label:02d}"
        self._next_label += 1
        self._centroids.append(_Centroid(label=label, vector=vector, count=1))
        return label

    def merge_similar(self, threshold: float) -> dict[str, str]:
        """重心どうしの類似度が ``threshold`` 以上の話者を 1 人にまとめる。

        最も似た組から順にまとめ、先に作った話者の名前を残す（重心は件数で
        重み付けした平均）。戻り値は、消えた名前 → 残した名前。まとめると枠が
        空くので、その後に本当に新しい話者が来れば作れる。
        """
        merged: dict[str, str] = {}
        while len(self._centroids) > 1:
            pairs = [
                (_cosine(left.vector, right.vector), i, j)
                for i, left in enumerate(self._centroids)
                for j, right in enumerate(self._centroids)
                if i < j
            ]
            score, keep, drop = max(pairs)
            if score < threshold:
                break
            kept, dropped = self._centroids[keep], self._centroids[drop]
            total = kept.count + dropped.count
            self._centroids[keep] = _Centroid(
                label=kept.label,
                vector=_unit(kept.vector * kept.count + dropped.vector * dropped.count),
                count=total,
            )
            del self._centroids[drop]
            merged[dropped.label] = kept.label
        return merged

    def _update(self, index: int, vector: np.ndarray) -> None:
        centroid = self._centroids[index]
        count = centroid.count + 1
        # 全部の平均だと、件数が増えるほど新しい埋め込みが効かなくなる。
        # memory があれば、過去の重みをその件数分で頭打ちにする（指数移動平均）。
        past = centroid.count if self._memory <= 0 else min(centroid.count, self._memory)
        merged = _unit((centroid.vector * past + vector) / float(past + 1))
        self._centroids[index] = _Centroid(
            label=centroid.label,
            vector=merged,
            count=count,
        )


class PyannoteStreamingDiarizer:
    """pyannote 由来の ONNX でチャンク単位に話者分離する。

    segmentation は community-1 の ONNX、埋め込みは同じ系統の
    encoder ONNX を実行する。既定は CPU。GPU 指定時は
    OpenVINO EP があれば使い、ASR と GPU を共有するときは排他する。
    """

    # 重心を持ち越すので、切片をまたいで同じ話者番号を付けられる。
    supports_streaming = True

    def __init__(self, config: Community1Config, *, keep_history: bool = False) -> None:
        self._config = config
        self._cluster = SpeakerCluster(
            max_speakers=config.max_speakers,
            threshold=float(config.similarity_threshold),
            memory=config.speaker_memory,
        )
        # speaker_merge_threshold でまとめた話者の名前 → 残した名前。
        self._aliases: dict[str, str] = {}
        # keep_history なら、窓ごとの話者と埋め込みを残す（recluster() で使う）。
        self._keep_history = keep_history
        self._history: list[_LocalSpeaker] = []
        self._calls = 0
        self._segmentation: object | None = None
        self._embedding: object | None = None
        # community1 の埋め込みの全結合層（重み (256, 5120) とバイアス (256,)）。
        self._projection: tuple[np.ndarray, np.ndarray] | None = None
        self._providers: list[Provider] = []
        # GPU で続けて失敗した回数と、CPU へ切り替えたか（reset() で GPU を試し直す）。
        self._gpu_failures = 0
        self._forced_cpu = False
        self.warnings: list[str] = []
        self.last_overlap_regions: list[tuple[float, float]] = []

    def close(self) -> None:
        """ONNX セッションを手放す。次の分離で読み込み直す。"""
        self._segmentation = None
        self._embedding = None
        self._projection = None
        self._providers = []

    def reset(self) -> None:
        """話者の重心を捨てる。ONNX セッションは読み込んだまま使う。

        途中で GPU から CPU へ切り替えていれば、次の分離で GPU を試し直す。
        """
        self._cluster = SpeakerCluster(
            max_speakers=self._config.max_speakers,
            threshold=float(self._config.similarity_threshold),
            memory=self._config.speaker_memory,
        )
        self._aliases = {}
        self._history = []
        self._calls = 0
        self.last_overlap_regions = []
        self._gpu_failures = 0
        if self._forced_cpu:
            self._forced_cpu = False
            self.close()

    def retarget(self, config: Community1Config) -> None:
        """設定（ASR のデバイスで決まるスレッド数など）を変え、セッションを開き直す。

        話者の重心は持ち越す（セッションの途中でも話者番号を変えない）。
        """
        self._config = config
        self.close()

    def diarize(
        self,
        samples: np.ndarray,
        sample_rate: int,
    ) -> list[SpeakerTurn]:
        """このチャンクの話者区間を返す。時刻はチャンク先頭が 0。

        同時発話の区間は ``last_overlap_regions`` にも残す（旧来の方式）。
        """
        turns, regions = self.diarize_with_overlaps(samples, sample_rate)
        self.last_overlap_regions = regions
        return turns

    def diarize_with_overlaps(
        self,
        samples: np.ndarray,
        sample_rate: int,
    ) -> tuple[list[SpeakerTurn], list[tuple[float, float]]]:
        """話者区間と同時発話の区間を返す。時刻はチャンク先頭が 0。

        GPU で続けて ``_GPU_FAILURES_BEFORE_CPU`` 回失敗したら（ドライバの
        リセットやスリープ復帰の後など）、CPU で開き直してこの切片をやり直す。
        """
        audio = flat_mono_f32(samples, sample_rate, _SAMPLE_RATE)
        if audio.size == 0:
            return [], []
        before = copy.deepcopy(self._cluster)
        try:
            result = self._diarize_audio(audio)
        except Community1ModelError:
            raise
        except Exception as exc:
            self._cluster = before  # 失敗した切片で重心を動かさない
            if not self._uses_gpu_ep():
                raise
            self._gpu_failures += 1
            if self._gpu_failures < _GPU_FAILURES_BEFORE_CPU:
                raise
            self._warn(
                f"話者分離が GPU で {self._gpu_failures} 回続けて失敗したため CPU で"
                f"開き直す（新しいセッションで GPU を試し直す）: {type(exc).__name__}: {exc}"
            )
            self._forced_cpu = True
            self.close()
            result = self._diarize_audio(audio)
        self._gpu_failures = 0
        return result

    def _diarize_audio(
        self, audio: np.ndarray
    ) -> tuple[list[SpeakerTurn], list[tuple[float, float]]]:
        segmentation, embedding = self._ensure_sessions()
        regions: list[tuple[float, float]] = []
        # (話者区間, ローカル → 全体の話者, 短い埋め込み, 長い埋め込み)
        windows: list[
            tuple[
                dict[int, list[tuple[float, float]]],
                dict[int, str],
                dict[int, np.ndarray],
                dict[int, np.ndarray],
            ]
        ] = []
        seconds: dict[tuple[int, int], float] = {}
        # 1 巡目: 長い区間の埋め込みだけで話者を決める。
        for index, (start, end) in enumerate(_windows(audio.size)):
            piece = audio[start:end]
            logits = self._run_segment(segmentation, piece)
            origin = start / float(_SAMPLE_RATE)
            duration = piece.size / float(_SAMPLE_RATE)
            regions.extend(
                overlap_regions(logits, duration, origin=origin)
            )
            local = speaker_spans(logits, duration, origin=origin)
            if self._config.speaker_embedding == "community1":
                trusted, loose, used = self._embed_window(embedding, piece, logits, local)
            else:
                alone = exclusive_speaker_spans(logits, duration, origin=origin)
                trusted, loose, used = self._embed_locals(embedding, audio, local, alone)
            seconds.update({(index, local_id): value for local_id, value in used.items()})
            windows.append((local, self._cluster.assign_window(trusted), loose, trusted))
        # 2 巡目: 短い区間を、決まった話者へ割り当てる。
        turns: list[SpeakerTurn] = []
        history: list[_LocalSpeaker] = []
        for index, (local, mapping, loose, trusted) in enumerate(windows):
            if loose:
                mapping.update(
                    self._cluster.match_window(loose, set(mapping.values()))
                )
            vectors = {**trusted, **loose}
            for local_id, spans in local.items():
                for span_start, span_end in spans:
                    turns.append(
                        SpeakerTurn(
                            start=span_start,
                            end=span_end,
                            speaker=mapping[local_id],
                        )
                    )
                if self._keep_history and local_id in vectors:
                    history.append(
                        _LocalSpeaker(
                            call=self._calls,
                            window=index,
                            spans=tuple(spans),
                            vector=_unit(np.asarray(vectors[local_id], dtype=np.float64).reshape(-1)),
                            seconds=seconds.get((index, local_id), 0.0),
                            trusted=local_id not in loose,
                            label=mapping[local_id],
                        )
                    )
        threshold = self._config.speaker_merge_threshold
        if threshold > 0:
            self._aliases.update(self._cluster.merge_similar(threshold))
        if self._aliases:
            turns = [replace(turn, speaker=self._resolve(turn.speaker)) for turn in turns]
        # 成功した呼び出しだけを残す（GPU で失敗してやり直した分は入れない）。
        self._history.extend(history)
        self._calls += 1
        turns.sort(key=lambda turn: (turn.start, turn.end, turn.speaker))
        return turns, merge_regions(regions)

    def recluster(self, threshold: float | None = None) -> list[list[SpeakerTurn]]:
        """これまでの全部の窓の話者を、まとめてクラスタリングし直す。

        ``keep_history=True`` で作ったときだけ使える。戻り値は ``diarize()`` の
        呼び出しごとの話者区間（時刻はそれぞれの呼び出しの先頭が 0）。来た順に
        1 回で決める増分の割り当てと違い、全体を見てから決め直すので、途中で
        間違えた話者や、同じ人を 2 人に分けたものを直せる。``threshold`` は
        同じ話者とみなす重心の類似度（省略時は ``similarity_threshold``）。
        """
        if not self._keep_history:
            raise RuntimeError("recluster() は keep_history=True で作ったときだけ使えます。")
        labels = recluster_speakers(
            self._history,
            threshold=float(self._config.similarity_threshold if threshold is None else threshold),
            max_speakers=self._config.max_speakers,
        )
        calls: list[list[SpeakerTurn]] = [[] for _ in range(self._calls)]
        for item, label in zip(self._history, labels):
            for start, end in item.spans:
                calls[item.call].append(SpeakerTurn(start=start, end=end, speaker=label))
        for turns in calls:
            turns.sort(key=lambda turn: (turn.start, turn.end, turn.speaker))
        return calls

    def _resolve(self, label: str) -> str:
        """統合で消えた名前を、残した名前へたどる。"""
        seen: set[str] = set()
        while label in self._aliases and label not in seen:
            seen.add(label)
            label = self._aliases[label]
        return label

    def _embed_locals(
        self,
        embedding: object,
        audio: np.ndarray,
        local: dict[int, list[tuple[float, float]]],
        alone: dict[int, list[tuple[float, float]]],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
        """ローカル話者ごとの埋め込みを、長い区間と短い区間に分けて返す。

        埋め込みは、その話者だけが話す区間を長い順に最大 3 秒集めて取る。
        集まった長さが 1 秒未満なら「短い」とし、話者を新しく作らない。
        単独区間が無ければ、重なりを含む最長区間を短いものとして使う。
        3 つ目の戻り値は、話者ごとに埋め込みへ使った単独の発話の秒数。
        """
        trusted: dict[int, np.ndarray] = {}
        loose: dict[int, np.ndarray] = {}
        used: dict[int, float] = {}
        for local_id, spans in local.items():
            piece = _gather(audio, alone.get(local_id) or [], _EMBED_SECONDS)
            reliable = piece.size >= _MIN_EMBED_SECONDS * _SAMPLE_RATE
            used[local_id] = piece.size / float(_SAMPLE_RATE)
            if piece.size == 0:
                longest = max(spans, key=lambda item: item[1] - item[0])
                piece = _gather(audio, [longest], _EMBED_SECONDS)
            vector = self._run_embed(embedding, piece)
            (trusted if reliable else loose)[local_id] = vector
        return trusted, loose, used

    def _embed_window(
        self,
        embedding: object,
        piece: np.ndarray,
        logits: np.ndarray,
        local: dict[int, list[tuple[float, float]]],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
        """pyannote community-1 と同じ埋め込み（``speaker_embedding="community1"``）。

        窓全体の Kaldi fbank を encoder に 1 回だけ通し、話者ごとに、その話者だけが
        話しているフレームで重み付けした統計プーリング（平均と不偏標準偏差）を
        とって、全結合層で 256 次元にする。単独のフレームが足りない話者は、
        重なりを含む全フレームで重み付けする（pyannote の exclude_overlap と同じ）。
        単独の発話が 1 秒未満なら「短い」とする（話者を新しく作らない）。
        """
        weight, bias = self._ensure_projection()
        frames = self._run_encode(embedding, kaldi_fbank(piece, _SAMPLE_RATE))
        masks = speaker_masks(logits)
        clean = masks & (masks.sum(axis=1, keepdims=True) < 2)
        hop = piece.size / float(_SAMPLE_RATE) / float(max(1, masks.shape[0]))
        trusted: dict[int, np.ndarray] = {}
        loose: dict[int, np.ndarray] = {}
        used: dict[int, float] = {}
        for local_id in local:
            alone = _resample_mask(clean[:, local_id], frames.shape[1])
            active = alone if alone.sum() >= 2 else _resample_mask(masks[:, local_id], frames.shape[1])
            vector = weight @ weighted_stats(frames, active) + bias
            seconds = float(clean[:, local_id].sum()) * hop
            used[local_id] = seconds
            (trusted if seconds >= _MIN_EMBED_SECONDS else loose)[local_id] = vector
        return trusted, loose, used

    def _ensure_projection(self) -> tuple[np.ndarray, np.ndarray]:
        if self._projection is None:
            weight = np.load(_model_file(PROJECTION_WEIGHT)).astype(np.float64)
            bias = np.load(_model_file(PROJECTION_BIAS)).astype(np.float64)
            if weight.ndim != 2 or bias.shape != (weight.shape[0],):
                raise Community1ModelError(
                    f"埋め込みの全結合層の形が合いません: weight {weight.shape}, bias {bias.shape}"
                )
            self._projection = (weight, bias)
        return self._projection

    def _run_encode(self, session: object, features: np.ndarray) -> np.ndarray:
        return _encode(session, features)

    def _uses_gpu_ep(self) -> bool:
        return False

    @property
    def uses_gpu(self) -> bool:
        return False

    def _run_segment(self, session: object, audio: np.ndarray) -> np.ndarray:
        return _segment(session, audio)

    def _run_embed(self, session: object, piece: np.ndarray) -> np.ndarray:
        return _embed(session, piece)

    def _ensure_sessions(self) -> tuple[object, object]:
        if self._segmentation is not None and self._embedding is not None:
            return self._segmentation, self._embedding
        global _ACTIVE_MODEL_DIR
        _ACTIVE_MODEL_DIR = (
            Path(self._config.model_dir)
            if self._config.model_dir
            else None
        )
        from ..native_runtime import ort_coexistence

        # Never import a second ORT that would hit the suite DLL clash.
        compat = ort_coexistence()
        if not compat["ok"]:
            raise Community1ModelError(compat["reason"])
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise Community1ModelError(
                "onnxruntime がインストールされていません。"
            ) from exc
        config = self._config
        if self._forced_cpu:
            pass  # CPU-only product path
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(config.num_threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        providers = ["CPUExecutionProvider"]
        try:
            segmentation = _session(ort, options, providers, _SEGMENTATION_FILE)
            embedding = _session(ort, options, providers, _EMBEDDING_FILE)
        except Community1ModelError:
            raise
        except Exception as exc:
            if providers == ["CPUExecutionProvider"]:
                raise Community1ModelError(
                    f"話者分離の ONNX を読み込めません: {exc}"
                ) from exc
            # GPU の ExecutionProvider で開けない（ドライバ・GPU 無しなど）ときは CPU で。
            self._warn(
                f"話者分離を GPU で開けないため CPU で実行する: {type(exc).__name__}: {exc}"
            )
            providers = ["CPUExecutionProvider"]
            # GPU 用に決めたスレッド数を、CPU で ASR（GPU）と並ぶときの数に直す。
            options.intra_op_num_threads = int(self._config.num_threads)
            try:
                segmentation = _session(ort, options, providers, _SEGMENTATION_FILE)
                embedding = _session(ort, options, providers, _EMBEDDING_FILE)
            except Exception as cpu_exc:
                raise Community1ModelError(
                    f"話者分離の ONNX を読み込めません: {cpu_exc}"
                ) from cpu_exc
        self._segmentation = segmentation
        self._embedding = embedding
        self._providers = providers
        return segmentation, embedding

    def _warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


_GPU_PROVIDERS = ("OpenVINOExecutionProvider", "DmlExecutionProvider")
# GPU でこの回数続けて失敗したら、CPU で開き直す（1 回なら一時的な失敗とみなす）。
_GPU_FAILURES_BEFORE_CPU = 2
# OpenVINO EP は既定で CPU に載る。GPU を明示する。
_PROVIDER_OPTIONS = {"OpenVINOExecutionProvider": {"device_type": "GPU"}}

Provider = str | tuple[str, dict[str, str]]


def _providers_for(ort: object, device: str) -> list[Provider]:
    """ONNX Runtime に渡す ExecutionProvider の並び（GPU 系は先頭）。"""
    if device != "GPU":
        return ["CPUExecutionProvider"]
    available = set(
        ort.get_available_providers()  # type: ignore[attr-defined]
    )
    for name in _GPU_PROVIDERS:
        if name in available:
            options = _PROVIDER_OPTIONS.get(name)
            first: Provider = (name, options) if options else name
            return [first, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _provider_name(provider: Provider) -> str:
    return provider if isinstance(provider, str) else provider[0]


def _windows(total: int) -> list[tuple[int, int]]:
    win = int(_WINDOW_SECONDS * _SAMPLE_RATE)
    starts: list[tuple[int, int]] = []
    cursor = 0
    while cursor < total:
        end = min(total, cursor + win)
        if total - end < int(0.5 * _SAMPLE_RATE):
            end = total
        starts.append((cursor, end))
        cursor = end
    return starts


def _segment(session: object, audio: np.ndarray) -> np.ndarray:
    payload = audio.reshape(1, 1, -1)
    outputs = session.run(  # type: ignore[attr-defined]
        None,
        {"input_values": payload},
    )
    return np.asarray(outputs[0][0], dtype=np.float32)


def _encode(session: object, features: np.ndarray) -> np.ndarray:
    """fbank (frames, 80) を encoder に通し、フレームごとの特徴 (2560, F) を返す。"""
    output = session.run(  # type: ignore[attr-defined]
        None,
        {"fbank_features": features.reshape(1, features.shape[0], features.shape[1])},
    )[0]
    frames = np.asarray(output, dtype=np.float64)[0]
    # (2560, F)。(256, 10, F) の形で出す変換もあるので、最後の軸以外をまとめる。
    return frames.reshape(-1, frames.shape[-1])


def weighted_stats(frames: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """重み付きの平均と不偏標準偏差を連結する（pyannote の StatsPool と同じ式）。

    ``frames`` は (特徴, フレーム)、``weights`` は (フレーム,)。
    """
    w = np.asarray(weights, dtype=np.float64)[np.newaxis, :]
    v1 = w.sum() + 1e-8
    mean = (frames * w).sum(axis=1) / v1
    v2 = float((w * w).sum())
    variance = (((frames - mean[:, np.newaxis]) ** 2) * w).sum(axis=1) / (v1 - v2 / v1 + 1e-8)
    return np.concatenate([mean, np.sqrt(np.maximum(variance, 0.0))])


def _resample_mask(mask: np.ndarray, frames: int) -> np.ndarray:
    """segmentation のフレームを encoder のフレーム数へ（最近傍。torch の nearest と同じ）。"""
    source = np.asarray(mask, dtype=np.float64)
    if source.size == frames or source.size == 0:
        return source if source.size else np.zeros(frames)
    index = np.floor(np.arange(frames) * (source.size / float(frames))).astype(int)
    return source[np.minimum(index, source.size - 1)]


def _gather(
    audio: np.ndarray,
    spans: list[tuple[float, float]],
    limit_seconds: float,
) -> np.ndarray:
    """区間を長い順に、合計 ``limit_seconds`` 秒まで連結する。"""
    budget = int(limit_seconds * _SAMPLE_RATE)
    pieces: list[np.ndarray] = []
    for start, end in sorted(spans, key=lambda item: item[0] - item[1]):
        if budget <= 0:
            break
        begin = max(0, int(start * _SAMPLE_RATE))
        stop = min(audio.size, int(end * _SAMPLE_RATE), begin + budget)
        if stop > begin:
            pieces.append(audio[begin:stop])
            budget -= stop - begin
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces)


def _embed(session: object, piece: np.ndarray) -> np.ndarray:
    features = log_mel_fbank(piece, _SAMPLE_RATE)
    output = session.run(  # type: ignore[attr-defined]
        None,
        {"fbank_features": features.reshape(1, features.shape[0], 80)},
    )[0]
    vector = np.asarray(output, dtype=np.float64)
    if vector.ndim == 3:
        vector = vector.mean(axis=-1)
    return vector.reshape(-1)


def _session(
    ort: object,
    options: object,
    providers: list[Provider],
    filename: str,
) -> object:
    path = _model_file(filename)
    return ort.InferenceSession(  # type: ignore[attr-defined]
        str(path),
        sess_options=options,
        providers=providers,
    )


_ACTIVE_MODEL_DIR: Path | None = None


def _model_file(filename: str) -> Path:
    """Resolve ONNX / npy under the active model directory."""
    return require_model_file(filename, _ACTIVE_MODEL_DIR)


def _checked_units(embeddings: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    vectors: dict[int, np.ndarray] = {}
    for local_id, embedding in embeddings.items():
        vector = _unit(np.asarray(embedding, dtype=np.float64).reshape(-1))
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("話者埋め込みが不正です。")
        vectors[local_id] = vector
    return vectors


def _best_plan(
    locals_: list[int],
    scores: dict[int, list[float]],
    *,
    pools: list[list[int | None]],
    new_score: float,
    room: int,
) -> tuple[int | None, ...]:
    """各ローカル話者の行き先（重心の番号、None は新規）を総当たりで決める。

    同じ重心は 1 回まで、新規は ``room`` 人まで。成り立たないときは
    1 対 1 をあきらめ、それぞれ最も近い重心へ送る。話者は 1 窓あたり
    最大 3、重心も最大 3 なので、組み合わせは高々 64 通り。
    """
    best: tuple[int | None, ...] | None = None
    best_score = -np.inf
    for plan in itertools.product(*pools):
        used = [choice for choice in plan if choice is not None]
        if len(used) != len(set(used)):
            continue
        if sum(choice is None for choice in plan) > room:
            continue
        total = sum(
            new_score if choice is None else scores[local_id][choice]
            for local_id, choice in zip(locals_, plan)
        )
        if total > best_score + 1e-12:
            best_score = total
            best = plan
    if best is not None:
        return best
    return tuple(
        int(np.argmax(scores[local_id])) if scores[local_id] else None
        for local_id in locals_
    )


def recluster_speakers(
    history: list[_LocalSpeaker],
    *,
    threshold: float,
    max_speakers: int,
) -> list[str]:
    """窓ごとの話者を全体でまとめ直し、``history`` と同じ順に話者名を返す。

    1. 長い（信頼できる）埋め込みを、重心の類似度が最も高い組から順にまとめる
       （重みは単独の発話の秒数）。``threshold`` を下回ったら止め、話者が
       ``max_speakers`` を超えていれば、さらに近い組からまとめる。同じ窓の
       2 人は別人なので、同じ窓の話者を含む組はまとめない。
    2. 単独の発話が合計 ``_MIN_SPEAKER_SECONDS`` 秒未満の話者は、最も近い
       話者へ入れる（短い声の揺れで作られた話者）。
    3. 短い埋め込みは、同じ窓で使われていない話者のうち最も近いものへ割り当てる。
    4. 名前は最初に現れた順に ``SPEAKER_00`` から付け直す。

    長い埋め込みが 1 つも無ければ、その時点で付けた名前をそのまま返す。
    """
    trusted = [index for index, item in enumerate(history) if item.trusted]
    if not trusted:
        return [item.label for item in history]
    clusters = [
        _Group({index}, {(history[index].call, history[index].window)},
               history[index].vector * max(history[index].seconds, 1e-3),
               history[index].seconds)
        for index in trusted
    ]
    _agglomerate(clusters, threshold, max_speakers)
    _absorb_small(clusters, _MIN_SPEAKER_SECONDS)
    owner: dict[int, int] = {}
    for number, group in enumerate(clusters):
        for index in group.members:
            owner[index] = number
    centroids = [_unit(group.total) for group in clusters]
    # 短い埋め込み: 窓ごとに、まだ使われていない話者のうち最も近いものへ。
    by_window: dict[tuple[int, int], list[int]] = {}
    for index, item in enumerate(history):
        if not item.trusted:
            by_window.setdefault((item.call, item.window), []).append(index)
    for window, members in by_window.items():
        taken = {
            owner[index]
            for index, item in enumerate(history)
            if item.trusted and (item.call, item.window) == window
        }
        free = [number for number in range(len(clusters)) if number not in taken]
        scores = {
            index: [_cosine(history[index].vector, centroid) for centroid in centroids]
            for index in members
        }
        plan = _best_plan(
            members,
            scores,
            pools=[list(free) or list(range(len(clusters))) for _member in members],
            new_score=-10.0,
            room=0,
        )
        for index, choice in zip(members, plan):
            owner[index] = int(np.argmax(scores[index])) if choice is None else choice
    # 最初に現れた順に名前を付ける。
    order: dict[int, str] = {}
    for index in sorted(range(len(history)), key=lambda i: (history[i].call, history[i].window)):
        number = owner[index]
        if number not in order:
            order[number] = f"SPEAKER_{len(order):02d}"
    return [order[owner[index]] for index in range(len(history))]


@dataclass
class _Group:
    """まとめ直しの途中のクラスタ。``total`` は秒数で重み付けした埋め込みの和。"""

    members: set[int]
    windows: set[tuple[int, int]]
    total: np.ndarray
    seconds: float


def _agglomerate(clusters: list[_Group], threshold: float, max_speakers: int) -> None:
    """重心の類似度が高い組から順にまとめる（同じ窓の話者を含む組はまとめない）。

    類似度の行列と、クラスタ × 窓の所属行列を持ち、まとめるたびに 1 行だけ
    計算し直す（1 時間で窓の話者は約 1000、総当たりでは遅すぎる）。
    """
    count = len(clusters)
    if count < 2:
        return
    windows = sorted({window for group in clusters for window in group.windows})
    column = {window: index for index, window in enumerate(windows)}
    member = np.zeros((count, len(windows)), dtype=bool)
    for index, group in enumerate(clusters):
        member[index, [column[window] for window in group.windows]] = True
    units = np.stack([_unit(group.total) for group in clusters])
    similarity = units @ units.T
    blocked = (member.astype(np.int32) @ member.T.astype(np.int32)) > 0
    similarity[blocked] = -np.inf  # 同じ窓の話者どうし（と自分自身）
    alive = np.ones(count, dtype=bool)
    groups: list[_Group | None] = list(clusters)
    while alive.sum() > 1:
        flat = int(np.argmax(similarity))
        keep, drop = divmod(flat, count)
        score = float(similarity[keep, drop])
        if not np.isfinite(score):
            break
        if score < threshold and alive.sum() <= max_speakers:
            break
        kept, dropped = groups[keep], groups[drop]
        assert kept is not None and dropped is not None
        groups[keep] = _Group(
            kept.members | dropped.members,
            kept.windows | dropped.windows,
            kept.total + dropped.total,
            kept.seconds + dropped.seconds,
        )
        groups[drop] = None
        alive[drop] = False
        member[keep] |= member[drop]
        similarity[drop, :] = -np.inf
        similarity[:, drop] = -np.inf
        merged = groups[keep]
        assert merged is not None
        units[keep] = _unit(merged.total)
        row = units @ units[keep]
        row[~alive] = -np.inf
        row[(member.astype(np.int32) @ member[keep].astype(np.int32)) > 0] = -np.inf
        similarity[keep, :] = row
        similarity[:, keep] = row
    clusters[:] = [group for group in groups if group is not None]


def _absorb_small(clusters: list[_Group], minimum: float) -> None:
    """単独の発話が ``minimum`` 秒未満の話者を、最も近い話者へ入れる。"""
    while len(clusters) > 1:
        small = [index for index, group in enumerate(clusters) if group.seconds < minimum]
        if not small:
            return
        drop = min(small, key=lambda index: clusters[index].seconds)
        vector = _unit(clusters[drop].total)
        candidates = [
            (_cosine(vector, _unit(group.total)), index)
            for index, group in enumerate(clusters)
            if index != drop and not (group.windows & clusters[drop].windows)
        ] or [
            (_cosine(vector, _unit(group.total)), index)
            for index, group in enumerate(clusters)
            if index != drop
        ]
        _merge(clusters, max(candidates)[1], drop)


def _merge(clusters: list[_Group], keep: int, drop: int) -> None:
    kept, dropped = clusters[keep], clusters[drop]
    clusters[keep] = _Group(
        kept.members | dropped.members,
        kept.windows | dropped.windows,
        kept.total + dropped.total,
        kept.seconds + dropped.seconds,
    )
    del clusters[drop]


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)
