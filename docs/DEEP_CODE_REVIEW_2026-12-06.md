# Deep Code Review: sherpa-embed-asr (2026-12-06)

## 1. Scope and review boundary

- Repository: `cocomohacomo/sherpa-embed-asr`
- Branch reviewed: `main`
- Base implementation revision: `82f6c2f75980610b9e415e1f8c4a0f1479c8749b`
- Review-report-only commit already on main: `0e6bcfadacedbaa5b52586ea6fba7174b7b6acc2`
- Review type: source inspection of core engine, stream/finalization, decoder, diarization/channel processing, transcript, persistence/crypto, C ABI, Python API, build configuration, and the CI evidence previously retrieved.
- **No implementation, test, build, model, or packaging files were changed. This document is the only intended change.**

This review expands the previous report. It is not a claim that every line has been dynamically exercised on every supported OS/compiler/model combination. Items are classified as confirmed source-level defects, CI-observed failures, or optimization/hardening candidates requiring targeted tests.

## 2. Executive assessment

The codebase has a substantial feature set and several sound engineering decisions: a narrow C ABI, bounded finalization queues, explicit event types, atomic file replacement, encrypted voiceprint persistence, shared configuration schema, and measured native/Python parity work.

The main architectural risk is that the engine has accumulated many independent processing stages around a central stateful `Engine`: VAD/cuts, partials, speaker splitting, language routing, re-decode/rescue, diarization, text normalization/correction, session recording, and asynchronous event delivery. These stages have different latency and state lifetimes but share broad internal state and synchronization. The next optimization should therefore focus on explicit stage contracts, immutable job inputs, bounded memory, and measurable per-stage costs rather than local micro-optimizations alone.

The highest-priority correctness issues remain:
1. no-sherpa ABI-shell compilation failure (CI-observed);
2. native diarization tests yielding 3 speakers where the fixture expects 2 (CI-observed);
3. 48 kHz Python streaming test producing no update events (CI-observed);
4. Windows Media Foundation silently skipping sample buffers on decode errors (confirmed source-level defect);
5. arbitrary-sized raw int16 byte chunks silently losing odd trailing bytes (confirmed source-level defect);
6. plaintext voiceprint migration not reloading under the cross-process lock (confirmed source-level race).

## 3. Findings by function

### A. Build system, compilation boundaries, and package contract

#### A1. [P1, CI-confirmed] sherpa-disabled build path is not compile-safe

The ABI-shell configuration defines `SHERPA_EMBED_ASR_HAS_SHERPA=0`, and `LangModel::rec` is conditionally declared only when sherpa-onnx is enabled in `src/engine_impl.hpp`. `src/engine_decode.cpp` references `LangModel::rec` without guarding all such references. The `cmake-abi-shell` job in smoke run #569 fails with “no member named rec”.

**Impact:** a supported no-runtime build cannot compile; this is a release blocker for consumers and CI.

**Recommendation:** keep all recognizer-specific data and call sites behind the same feature guard, or provide a no-sherpa stub abstraction with a consistent interface. Add compile-only CI for both feature values and ensure the no-sherpa target compiles every core translation unit, not only a reduced smoke subset.

#### A2. [P2, confirmed] `SHERPA_EMBED_ASR_FETCH_SHERPA` is advertised but unused

`CMakeLists.txt` declares `SHERPA_EMBED_ASR_FETCH_SHERPA` as a FetchContent option, but the inspected build logic does not consume it or fetch sherpa-onnx. The active FetchContent path is for kaldi-native-fbank.

**Impact:** a public build option has no effect and misleads downstream packagers.

**Recommendation:** either implement a pinned, reproducible sherpa-onnx fetch path, including license and runtime-bundle checks, or remove/deprecate the option and document the external dependency contract.

#### A3. [P2, architecture] Core internal header is a broad dependency hub

`src/engine_impl.hpp` includes many unrelated subsystems (audio conditioning, channels, diarization, text post-processing, voiceprints, session audio, model/config helpers) and defines stream/channel state plus PCM ring implementation. Most engine translation units include it.

**Impact:** broad rebuild fan-out, high compile-time coupling, harder ownership review, and increased risk that unrelated changes affect the engine's entire translation-unit set.

**Recommendation:** split declarations by stable ownership boundary:
- `engine_state.hpp`: minimal Engine state and forward declarations;
- `stream_state.hpp`: per-channel/per-stream mutable state;
- `decode_context.hpp`: immutable decode job inputs and recognizer snapshots;
- feature interfaces for diarization, text pipeline, audio storage, and channel routing.
Move implementation-only helpers out of widely included headers. Avoid including heavyweight third-party headers outside the implementation files that need them.

#### A4. [P2, architecture] Unit tests compile a manually selected source subset

The CMake unit-test executable compiles a hand-selected list of implementation files separately from `sherpa_embed_asr_core`. This is reasonable for internal symbols, but it can drift from the actual library source list and does not by itself prove that every production translation unit compiles in the test configuration.

**Recommendation:** retain the focused unit executable, but add a separate build-only target that compiles the complete production object library under each supported feature configuration. Keep C ABI export checks separate from internal unit tests.

#### A5. [P3, CI warning] FetchContent API deprecation

The nightly ASan log reports direct `FetchContent_Populate(kaldi_native_fbank)` deprecation under CMake 4.5 / CMP0169.

**Recommendation:** migrate to `FetchContent_MakeAvailable` where the dependency layout permits, or explicitly pin/document the policy transition until migration is possible.

---

### B. Engine lifecycle, streaming state, and finalization queue

#### B1. [P1, CI-confirmed] Existing diarization acceptance tests are not green

Nightly-models run #157 reports two failures in `python/tests/test_native_engine.py`: the expected two-speaker fixture yields three speakers, including after `reset_diarization()`.

**Impact:** either clustering behavior, fixture/model determinism, or reset isolation violates the currently asserted contract.

**Recommendation:** record the per-segment embeddings, distances, cluster create/merge decisions, deferred merge/retraction state, and reset generation. Compare native and Python behavior on the same pinned audio/model/runtime. Do not simply change the expected speaker count without explaining the third cluster.

#### B2. [P2, architecture] Stream and channel state is too broad for safe evolution

`StreamState` combines absolute sample positions, VAD cut tracking, partial text/timestamps, commit attempts, and wall-clock partial cadence. `ChannelState` and the shared `Engine::Impl` add ring buffers, VAD state, conditioning, channel gates, and speaker routing.

**Impact:** a reset or new feature must update several interacting fields. The comments explain previous reset drift, but the state still has multiple distinct lifetimes.

**Recommendation:** define explicit state aggregates with lifecycle methods:
- `StreamTimelineState` for absolute sample/time offsets;
- `VadCommitState` for VAD/cut decisions;
- `PartialDecodeState` for partial text and cadence;
- `ChannelProcessingState` for gate/conditioning/VAD;
- `MeetingState` for speaker/voiceprint/session state.
Each should expose `ResetStream`, `ResetMeeting`, and/or `Drain` semantics as appropriate. Add invariants for monotonic sample positions and valid ring ranges.

#### B3. [P2, architecture] Finalization queue back-pressure is bounded by job count, not actual retained memory

`FinalizeQueue::Submit` limits `inflight_` using `max_pending_` and separately tracks `inflight_samples_`. A single job can still contain a very large audio vector; the queue bound does not enforce a sample/byte budget.

**Impact:** with long utterances or multiple channels, a small job count can still retain a large amount of PCM and predecode state.

**Recommendation:** add a configurable pending-sample or pending-byte budget in addition to job count. Admission should block or apply an explicit documented overflow policy before retaining the job. Publish current and peak queued bytes in metrics.

#### B4. [P2, architecture] Predecode and finalization have split ownership and duplicated audio references

Predecode jobs retain `job.audio`, `job.before`, and a separate `PreDecode` object; the main worker later consumes the predecode result. Shared ownership is safe but the lifecycle is not obvious from the API.

**Recommendation:** formalize a single immutable `FinalJob` state machine (queued → predecoding → decoded → processed → released). Keep immutable PCM buffers shared and avoid copying context audio unless the recognizer API requires contiguous ownership. Track bytes retained by queued, active, and completed jobs separately.

#### B5. [P2, hardening] Queue worker self-destruction path deserves explicit lifecycle proof

`FinalizeQueue::Stop` detaches the worker if called from the worker thread. The public C ABI documentation prohibits destroy from inside event callbacks, which reduces exposure, but detaching a worker that continues to access the queue object is unsafe if the owning object is then destroyed.

**Recommendation:** make self-stop a non-destructive request only; never detach a worker that still references `this`. Defer destruction to an owning thread or use a shared worker state whose lifetime outlives the queue wrapper. Add a regression test for callback-triggered shutdown attempts and assert the documented error path.

#### B6. [P2, CI/behavior] 48 kHz Python streaming emits no update events

Nightly-models run #157 fails `test_stream_48k_int16_bytes` because the collected `update` list is empty.

**Recommendation:** trace the full path from byte conversion through resampling, `push_pcm`, native final/normalized/correction callbacks, and event-to-segment mapping. Log frame counts and event types at each boundary. Add tests for 16 kHz and 48 kHz with multiple chunk sizes, including a single-chunk baseline.

---

### C. ASR decode, language routing, rescue, and performance

#### C1. [P2, performance] Decode path can perform multiple full inference passes on one final

`Engine::RunAsr` may:
- run the main recognizer;
- route to every configured language recognizer when confidence is low;
- re-decode sparse/empty/holey segments with additional padding;
- restore dropped heads and internal holes;
- split a multi-speaker final and decode each piece.

These are individually motivated quality mechanisms, but their costs can compound on a single difficult final.

**Impact:** tail latency and RTF can become unpredictable; the aggregate may be several times the base recognizer cost even when the final transcript barely changes.

**Recommendation:** add a per-final decode budget and explicit reason counters/timers. Record base decode cost, routing cost, rescue cost, split cost, and whether each secondary pass changed the accepted text. Use a staged decision policy: cheap audio/metadata checks first, then at most the necessary expensive rescue. Provide a mode to cap secondary passes for real-time workloads.

#### C2. [P2, performance] Language routing is a serial scan over all language recognizers

`RouteLanguage` invokes each loaded language recognizer sequentially when the main model's mean log-probability is below threshold.

**Impact:** worst-case cost scales approximately with the number of configured languages. The user-facing language feature can therefore degrade RTF even when only one language is spoken.

**Recommendation:** consider a cheap language-ID gate or profile shortlist before ASR decode. Cache route decisions at utterance/turn level, with confidence and expiry, and retain the existing main-model confidence fast path. Benchmark 1/2/4/8 configured languages.

#### C3. [P2, performance] Speaker split copies the context window and repeatedly builds per-piece vectors

In `RunAsr`, the speaker-split path copies `before` into a new vector, appends the current audio, then creates temporary vectors for each piece's times and tokens.

**Impact:** avoidable allocations and PCM copies on a latency-sensitive finalization path.

**Recommendation:** use a reusable scratch arena or span-based decode input where supported; reserve time/token output capacity once and append offsets in place. Keep the current path as a correctness baseline and require identical golden events before adopting a zero-copy variant.

#### C4. [P2, observability] Decode rescue decisions are not sufficiently summarized as a single trace

The implementation has audit records and counters, but the review did not find a single per-final trace that connects initial decode, language route, speaker split, sparse/hole/empty rescue, text post-processing, and final acceptance.

**Recommendation:** emit one compact per-final diagnostic record with stable final/job ID, input sample range, decode passes and reasons, each pass's wall time/RTF, token/character counts, selected hypothesis, and post-processing deltas. Keep raw audio and sensitive transcript text out of normal telemetry.

#### C5. [P3, performance] Repeated frame-energy calculations

Loudest-frame checks, hole restoration, quiet-frame selection, channel analysis, and audit logging each compute frame energy over related PCM ranges. Some are necessary for distinct semantics, but overlapping work can be reused within a final job.

**Recommendation:** build an optional per-job low-cost frame-feature cache (RMS/energy and frame boundaries) and share it among rescue/cut/audit decisions. Only enable it when multiple consumers need the same frame grid; benchmark CPU and memory before retaining it.

---

### D. VAD, PCM ring, and multichannel input

#### D1. [P2, performance] PCM ring uses front erasure and copies for owned slices

The ring appends into a vector and, after exceeding twice its capacity, erases the oldest prefix. `View` provides a zero-copy view, while `Slice` creates an owned copy.

**Impact:** prefix erasure shifts retained samples; callers that use `Slice` still allocate/copy. This is not necessarily dominant at the current capacity, but it is a structural hot-path cost.

**Recommendation:** consider a true circular buffer or segmented immutable blocks with absolute indices. Keep a contiguous fast view for sherpa calls when a window is contiguous; otherwise copy only at the decoder boundary. Add wraparound and stale-view tests.

#### D2. [P2, performance] Auto-channel analysis has pairwise allocation and FFT work

`AnalyzeInput` allocates nested vectors for channel frame levels, spectra, pairwise cross-power, and lag data. It performs FFTs per channel and pairwise coherence work for each selected speech frame.

**Impact:** setup/analysis cost and temporary memory grow with channel count and frame count; nested allocation overhead is unnecessary.

**Recommendation:** flatten channel/frequency matrices, reuse FFT workspaces, compute only required channel pairs, and cap/stratify analysis frames. Publish analysis wall time and selected-frame count. Validate the decision boundary for mono/stereo recorders and multi-mic arrays before changing the algorithm.

#### D3. [P2, correctness hardening] Multichannel input assumptions need stronger validation

The Python public API accepts 2-D arrays and heuristically transposes when the first dimension is small and less than the second. This is convenient but ambiguous for very short recordings or channel-first arrays with unusual frame counts.

**Recommendation:** make layout explicit or document the heuristic and add tests for (frames, channels), (channels, frames), one-frame, empty, and small arrays. Validate channel count and sample-rate values before changing stream state.

---

### E. Audio decoding and resampling

#### E1. [P1, confirmed] Media Foundation decoder silently skips failed sample buffers

In `src/audio_decode.cpp`, `DecodeWithMediaFoundation` continues when `ConvertToContiguousBuffer` fails and also does not fail the decode if `IMFMediaBuffer::Lock` fails. It can therefore return success with audio samples silently omitted.

**Impact:** truncated or discontinuous decoded audio can be presented as a valid transcript input. This is a data-integrity defect, not merely a diagnostic issue.

**Recommendation:** treat conversion/lock/unlock failures as decode errors, preserve the HRESULT, and clear partial output on failure. Validate that every accepted sample contributes a frame-aligned number of floats and that the final sample count is divisible by channel count. Add fault-injection tests where buffer conversion or locking fails.

#### E2. [P1, confirmed] Raw int16 byte chunks silently discard odd trailing bytes

`python/sherpa_embed_asr/api.py::to_float32` truncates every byte input to an even length before creating an int16 view. `Transcriber.feed` applies this conversion independently to every chunk, while the public docstring promises arbitrary chunk sizes.

**Impact:** if a chunk boundary splits an int16 sample, one byte is dropped and the next chunk begins at the wrong byte boundary. Audio samples are corrupted and total duration can shrink.

**Recommendation:** maintain a one-byte carry buffer for byte-stream inputs, prepend it to the next chunk, and reject a final dangling byte at `finish()` (or document a deliberate padding policy). Test every split offset across a known int16 byte stream, including odd chunk lengths.

#### E3. [P2, performance/memory] File decode holds compressed bytes and decoded PCM concurrently

`DecodeAudioFile` reads the complete compressed file into a `std::string`, then decodes the complete recording into a second float buffer. The Python wrapper can then hold a NumPy view of that decoded buffer while resampling or downmixing creates further arrays.

**Impact:** peak memory is substantially larger than the final mono 16 kHz signal. With the current 4 GiB compressed-file cap and 2^31-float decoded cap, the theoretical limit is far beyond practical 8 GB machines.

**Recommendation:** add a streaming file-decoder path for codecs that support incremental reads, or memory-map/read bounded compressed chunks. Downmix/resample into the final destination incrementally. Define a practical configurable decoded-byte cap based on host memory, not only an absolute multi-gigabyte ceiling.

#### E4. [P2, performance] Python streaming resampler allocates and filters every chunk

`Resampler.__call__` concatenates history and input, calls `np.convolve`, concatenates the previous sample, builds time/index arrays, and interpolates. This is vectorized but creates multiple temporary arrays per feed.

**Recommendation:** benchmark realistic 10–100 ms chunks at 44.1/48 kHz. Consider a stateful polyphase implementation or native resampler with a rational integer phase accumulator. Preserve exact chunk-boundary equivalence and anti-alias response in golden tests. Do not replace the current implementation based only on synthetic throughput.

#### E5. [P2, correctness/latency] Resampler end-of-stream behavior is not explicit

The streaming resampler has no explicit `flush` method. Its filter history and interpolation phase are only advanced by input chunks; `Transcriber.finish()` flushes the ASR engine but not the resampler.

**Impact:** the intended tail-padding/group-delay contract is unclear, especially for non-integer rate ratios and short final chunks.

**Recommendation:** specify whether the resampler is zero-phase, causal, or latency-compensated; define the exact output sample count for N input samples; add a flush operation if the filter requires tail emission. Test arbitrary chunk partitions against a single-shot reference for 44.1, 48, 32, and 22.05 kHz, including one-sample and very short inputs.

#### E6. [P2, robustness] Floating-point audio is not uniformly sanitized at decode boundaries

CAF float PCM and Media Foundation float samples are copied into the output without an explicit finite-value check at the decoder boundary. Session recording sanitizes values later, but the main decode/recognition path may consume NaN/Inf or out-of-range values first.

**Recommendation:** define one input normalization contract (finite, bounded float32, channel/sample-rate constraints) and enforce it once at the API boundary. Count repaired samples in metrics. Avoid repeated sanitization in every downstream stage.

---

### F. Diarization, voiceprint identity, and speaker corrections

#### F1. [P1, CI-confirmed] Extra speaker cluster is a release-level behavior discrepancy

See B1. The third cluster must be traced to embedding quality, segmentation windows, deferred merges, soft caps, or reset semantics. The current test evidence does not identify which.

**Recommendation:** add deterministic per-segment clustering traces and a native-vs-reference comparison before altering thresholds.

#### F2. [P2, confirmed race] Plaintext voiceprint migration can overwrite a concurrent writer

`VoiceprintDb::Open` loads a plaintext store before acquiring the inter-process lock, then acquires the lock and writes that previously loaded snapshot encrypted. A concurrent writer can update the plaintext store between the read and lock acquisition.

**Impact:** the migration write can overwrite the concurrent writer's changes.

**Recommendation:** acquire the lock first, reload the latest on-disk plaintext store while holding it, then encrypt and atomically replace that exact snapshot. Add a multi-process race test.

#### F3. [P2, security hardening] Key-file read/create path needs stronger atomicity and TOCTOU protection

The POSIX master-key path checks ownership/mode with `stat` before opening the key file, then opens it separately. Creation writes the small key with one `write` call and does not remove a partial file if the write/fsync fails.

**Impact:** a path replacement between `stat` and `open` can invalidate the security check; a short write or interruption can leave a damaged key file that blocks later use.

**Recommendation:** open with `O_NOFOLLOW` where available, validate the opened descriptor with `fstat`, use a complete EINTR-safe write loop, fsync, and remove the incomplete file on failure. Consider atomic creation and parent-directory fsync.

#### F4. [P2, security hygiene] Encrypted-store detection reads sensitive bytes without explicit wiping

`IsEncryptedStoreFile` reads the complete store into a string and returns after checking the magic bytes without wiping the buffer. If the file is plaintext legacy OEDSTOR2, this leaves a plaintext voiceprint copy in ordinary heap memory until allocator reuse.

**Recommendation:** wipe the buffer on every path (RAII secure buffer), or inspect only the first eight bytes through a bounded read.

#### F5. [P2, performance] Voiceprint store change detection re-reads and hashes the entire file

`VoiceprintDb::Stamp` reads the entire store and computes FNV-1a whenever checking for changes. Refresh operations can therefore add full-store I/O and hashing to list/get/edit paths.

**Recommendation:** use a cheap metadata precheck (file identity, size, high-resolution mtime) and hash only when metadata changes; retain a robust content check under the lock before committing. Do not use the non-cryptographic hash as an authenticity mechanism.

#### F6. [P2, performance] Voiceprint enroll-file path creates a full mono copy

`asr_voiceprint_db_enroll_file` decodes interleaved PCM, allocates a mono vector, then passes it to enrollment/resampling. For long multichannel recordings this creates another full-length buffer.

**Recommendation:** downmix in bounded blocks directly into the enrollment window/resampler pipeline. Keep a single canonical mono buffer only if the embedding backend requires contiguous input.

---

### G. Transcript, session audio, and persistence

#### G1. [P2, performance/memory] Session WAV export temporarily duplicates the entire timeline

`SessionAudio::WriteWav` allocates a zero-filled byte string for the entire session timeline, writes every sample into it, then appends that string to a second `ByteWriter` buffer before atomic file writing. The stored int16 spans remain resident too.

**Impact:** peak memory can approach multiple copies of the session audio plus the retained recording. Long meetings with gaps increase the timeline allocation further.

**Recommendation:** stream RIFF header and PCM spans into a unique temporary file while holding a stable snapshot, seek/write silence for gaps, fsync and atomically replace. For files exceeding the RIFF 32-bit size limit, either emit RF64 or return an explicit format limitation without allocating the full output.

#### G2. [P2, performance/contention] Session serialization holds the audio mutex for the full copy

`SaveBytes` and `WriteWav` serialize/copy all spans while holding `mu_`. Concurrent audio append is blocked for the duration.

**Recommendation:** snapshot immutable span references or swap to chunked append-only blocks, then serialize outside the hot append lock. Measure worst-case lock hold time for 30/60/120 minute recordings.

#### G3. [P2, correctness] Session WAV uses the session timeline, but its format limit is a hard failure

`WriteWav` rejects a timeline larger than a classic RIFF WAV can represent. The in-memory session archive supports a different, larger format and sparse spans.

**Recommendation:** document this boundary in the public API and add RF64/W64 output if long-session export is a supported product use case. Avoid silently clipping or truncating.

#### G4. [P2, performance] Transcript JSON is assembled through repeated string concatenation

`TranscriptNative::Json` constructs per-character JSON objects and repeatedly appends strings, including temporary one-character UTF-32 strings converted to UTF-8.

**Impact:** large transcripts incur repeated allocations and copying; per-character metadata can dominate serialization time.

**Recommendation:** reserve output capacity from known segment/character sizes and use a small append/escape writer. Convert character UTF-32 to UTF-8 without constructing a temporary `u32string` for each character. Benchmark 10k/100k-character transcripts.

#### G5. [P2, correctness/API] Text edits choose the segment with the largest overlap, but do not reject ambiguous ties

`TranscriptNative::EditText` chooses the first segment with the largest positive overlap. If the requested interval overlaps multiple segments equally or spans multiple utterances, the API silently edits one.

**Recommendation:** specify whether edits target a segment ID, exact time range, or best-overlap segment. Prefer stable segment IDs; otherwise reject ties and report the selected interval. Add boundary and overlap tests.

---

### H. C ABI and Python wrapper

#### H1. [P1, confirmed] Python byte-stream framing defect

See E2. This is part of the documented public streaming API and should be fixed before release.

#### H2. [P2, exception safety] `Transcriber.transcribe` can leave a stream active after an exception

`transcribe` sets `_queueing=False`, begins a stream, pushes chunks, and calls `finish`; its `finally` restores configuration and queueing but does not reset/abort the native stream if loading, pushing, waiting, or export raises.

**Impact:** a subsequent call may see stale active/native state or report “stream in progress” even though the previous operation failed.

**Recommendation:** add an explicit abort/reset lifecycle and use it in exception cleanup. Preserve the original exception while recording cleanup failures. Test injected failures during push, flush, wait_text, and export.

#### H3. [P2, exception safety] `Transcriber.finish` is not transactional

If `wait_text`, `drain`, JSON export, or parsing fails, `_active` remains true and the engine is not reset. This may be intentional for retryable timeouts, but the behavior is not distinguished between timeout and unrecoverable failure.

**Recommendation:** define retryable timeout semantics separately from terminal errors. Use a state enum (idle/streaming/finishing/failed/closed) and ensure every transition has a documented recovery path.

#### H4. [P2, API correctness] Feed validates sample-rate changes after beginning a stream

`feed` calls `_begin()` before constructing/validating `Resampler(rate)`. An invalid sample rate can therefore leave the transcriber marked active even though no audio was accepted.

**Recommendation:** validate the rate and input shape before mutating stream state. Add tests asserting invalid first input leaves the object idle.

#### H5. [P2, API robustness] Final/update association uses rounded wall-clock timestamps as the key

`Transcriber._finals` maps rounded `(t0_unix, t1_unix)` pairs to segment indexes. This relies on timestamp uniqueness after rounding and on the native event path always supplying matching values.

**Impact:** collisions or missing/zero timestamps can associate an update with the wrong segment or no segment.

**Recommendation:** expose a stable native segment/job ID in appended C ABI fields and use that as the primary association key. Keep timestamps as metadata, not identity.

#### H6. [P2, maintainability] Python and native pipelines have overlapping responsibilities

The Python wrapper converts/downmixes/resamples and remaps events; the native engine also has channel processing, resampling-related helpers, transcript ownership, and text stages. The package additionally retains a Python reference/simulation pipeline for evaluation and parity.

**Impact:** multiple places can own subtly different sample-count, timing, channel, and text semantics.

**Recommendation:** publish a clear ownership table:
- input framing/downmix/resample owner;
- VAD and segmentation owner;
- transcript/segment ID owner;
- speaker identity/relabel owner;
- normalization/correction owner.
Make Python a thin adapter for product paths and keep the reference pipeline isolated as a test oracle. Maintain explicit golden parity tests for every supported feature.

#### H7. [P3, cleanup] Repeated imports and duplicated error-code include in C API implementation

`src/c_api.cpp` includes `error_code.hpp` twice and groups includes from several subsystems in a non-uniform order. This is not a runtime defect but indicates cleanup opportunities.

**Recommendation:** deduplicate includes and enforce include-what-you-use or clang-tidy checks. Avoid broad style-only churn until correctness fixes are complete.

---

### I. Text processing, dictionary, and correction

#### I1. [P2, architecture] Text pipeline stage ordering is difficult to reason about from the central Engine

The engine integrates punctuation, numeral conversion, dictionary/hotword handling, correction re-decode, seibunka normalization, language-specific post-processing, and LLM context event emission. Some stages run synchronously while correction/normalization can emit later updates.

**Impact:** output provenance and latency attribution are harder to maintain; later updates depend on matching an earlier final.

**Recommendation:** model text processing as an explicit pipeline with typed stage inputs/outputs and immutable original ASR text. Each stage should declare whether it can modify text, timing, speaker labels, or only metadata. Attach a stable final ID to every asynchronous update.

#### I2. [P2, testing] Native/Python parity must include edge-case timing and event order, not only transcript text

A text-equal test can miss differences in character timestamps, event ordering, speaker assignments, punctuation, and reset behavior.

**Recommendation:** golden comparisons should cover event type/order, stable IDs, sample/time ranges, language, speaker status, char timestamps, normalized text, and final transcript export. Include multilingual, overlap, empty/noise, and reset fixtures.

---

### J. CI, test strategy, and release readiness

#### J1. [P1, CI-confirmed] Current model CI is not green

Nightly-models run #157 has 3 test failures and 2 errors:
- two native diarization assertions expect 2 speakers but observe 3;
- 48 kHz Python stream has no update events;
- two corpus outage/cache tests fail because `pyarrow` is unavailable.

#### J2. [P2, CI-confirmed] Corpus fallback tests do not install their optional runtime dependency

The outage tests enter `_ParquetRows`, which imports `pyarrow.parquet`; the workflow environment lacks `pyarrow`.

**Recommendation:** declare the dependency in the CI evaluation extra or test the optional-dependency-missing behavior explicitly. Do not make a network fallback test accidentally depend on an undeclared package.

#### J3. [P2, CI/infrastructure] ASan evidence is incomplete

The reviewed ASan job ended with exit 143 during runner shutdown/build termination. This is not a confirmed sanitizer finding, but it is also not a successful memory-safety verification.

**Recommendation:** rerun ASan on a stable runner and preserve the full sanitizer output. Do not mark ASan as passed based on a job that was terminated.

#### J4. [P2, test architecture] Missing failure-injection coverage

The inspected tests cover many golden paths, but the review identified insufficient direct coverage for:
- Media Foundation buffer conversion/lock failures;
- odd-byte chunk boundaries;
- partial key-file writes and EINTR;
- concurrent plaintext migration and writer;
- queue destruction from callback context;
- large session WAV export and memory budget;
- invalid sample rate and failed finish recovery;
- resampler flush/sample-count behavior.

**Recommendation:** add deterministic unit/fault-injection tests for these boundaries before broad performance refactoring.

## 4. Redundancy and optimization register

| Area | Current cost/risk | Recommended direction | Priority |
|---|---|---|---|
| Engine internals | broad header coupling | split state and feature interfaces | P2 |
| Decode rescue | multiple full ASR passes | per-final decode budget and staged rescue | P2 |
| Language routing | serial decode across all profiles | shortlist / cached language route | P2 |
| Speaker split | copied context and per-piece temporaries | reusable scratch and immutable spans | P2 |
| PCM ring | front erase and owned slices | circular/segmented ring | P2 |
| Channel analysis | nested allocations and pairwise FFT work | flat reusable workspace and bounded frames | P2 |
| File decoding | compressed + decoded full buffers | incremental decode/downmix/resample | P2 |
| Python resampler | per-chunk temporary arrays | stateful polyphase/native implementation | P2 |
| Session export | multiple full-size copies under lock | snapshot + streaming atomic writer | P2 |
| Transcript JSON | per-character temporary strings | reserved append writer | P2 |
| Voiceprint refresh | full-file read/hash | metadata precheck + locked content verification | P2 |
| C ABI event matching | rounded timestamps as identity | stable segment ID | P2 |
| Python wrapper | failure can leave stream active | explicit lifecycle state and abort path | P2 |

## 5. Recommended implementation order (separate future change set)

### Phase 0: release blockers
1. Fix sherpa-disabled build compilation.
2. Reproduce and resolve the 48 kHz event regression.
3. Trace the extra diarization cluster and restore the 2-speaker fixture.
4. Fix raw-byte chunk framing and Media Foundation silent sample loss.
5. Make the corpus CI dependency explicit and rerun model tests.

### Phase 1: data integrity and lifecycle
1. Lock-protected voiceprint plaintext migration.
2. Key-file atomic create/read hardening.
3. Python Transcriber state machine and exception-safe abort/reset.
4. Stable segment IDs for async updates.
5. Queue worker lifetime proof and shutdown tests.

### Phase 2: memory and latency
1. Decode-pass accounting and per-final budget.
2. File decode/downmix/resample streaming.
3. Session audio snapshot and streaming WAV/RF64 writer.
4. PCM ring and channel-analysis workspace.
5. Python resampler state/flush/sample-count contract.
6. Transcript serialization allocation reduction.

### Phase 3: architecture cleanup
1. Split `engine_impl.hpp` state by lifecycle and feature.
2. Define typed decode/finalization stage contracts.
3. Separate product native adapter from reference Python pipeline.
4. Consolidate duplicate input/text transformations.
5. Remove unused CMake options and migrate deprecated FetchContent usage.

## 6. Required validation gates for future implementation

A future implementation PR should not be considered complete unless it includes:

- full sherpa-enabled and sherpa-disabled builds;
- Windows MSVC and Linux builds;
- C ABI export/symbol compatibility checks;
- model-backed golden event parity (text, timestamps, event order, speakers);
- 16/44.1/48 kHz arbitrary-chunk streaming tests;
- odd-byte input tests for raw int16 byte streams;
- diarization/voiceprint reset and multi-process store tests;
- ASan and TSan successful runs (not terminated);
- memory peak and RTF measurements for 10/30/60-minute recordings;
- no regression in CER/DER or transcript completeness;
- license/package audit on the final distribution.

## 7. Review limitations

- This is source inspection plus previously retrieved CI logs; no local compiler, model bundle, Windows Media Foundation runtime, or target hardware was available in this review session.
- Performance items are optimization candidates, not claims of measured speedup.
- CI failures are tied to the cited runs and should be rechecked before a release decision.
- No implementation change is authorized by this report.

## 8. Change boundary

Only `docs/DEEP_CODE_REVIEW_2026-12-06.md` is added by this review commit. No implementation, test, build, model, or packaging files are modified.
