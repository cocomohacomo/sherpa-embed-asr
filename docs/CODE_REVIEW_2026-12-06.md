# Code Review Report (2026-12-06)

## Scope and constraints

- Repository: `cocomohacomo/sherpa-embed-asr`
- Reviewed ref: `main`
- Reviewed HEAD: `82f6c2f75980610b9e415e1f8c4a0f1479c8749b`
- Review mode: static inspection of project/build/API/storage/audio paths, recent commit diffs, and GitHub Actions evidence.
- **No product/library implementation files were modified.** This report is the only intended repository change.
- This is a focused review, not a claim that every source line, platform, or runtime path has been exhaustively executed.

## Executive summary

The repository has multiple recent performance and robustness improvements, including geometric session-audio growth, per-writer atomic temporary files, voiceprint-store file locking, and bounded benchmark history. However, the current CI evidence shows the default smoke build and model-backed Python tests are not green. These failures should be treated as release blockers until reproduced and resolved.

## Findings

### [P1] The no-sherpa CMake configuration does not compile

**Evidence**
- GitHub Actions workflow `smoke`, run #569, job `cmake-abi-shell`.
- Build fails in `src/engine_decode.cpp` because `Engine::Impl::LangModel` has no member named `rec`.
- Reported references include lines 64, 67, 277, and 282.
- The failing job explicitly configures the supported ABI-shell path without sherpa-onnx, then attempts to build the library.

**Impact**
- A documented configuration (`SHERPA_ONNX_ROOT` absent) cannot produce the ABI shell.
- CI stops before unit tests and the remaining smoke checks execute.

**Recommendation**
- Audit the `LangModel` definition and all recognizer-dependent call sites.
- Keep the no-sherpa build path compile-safe with compile-time guards or a shared abstraction that exists in both configurations.
- Add/retain a CI compile test for both sherpa-enabled and sherpa-disabled builds.

### [P1] Native diarization tests report an unexpected third speaker

**Evidence**
- GitHub Actions `nightly-models`, run #157, job `models`.
- `python/tests/test_native_engine.py::test_ready_event_metrics_and_stage_times`: expected `speaker_count == 2`, observed 3.
- `python/tests/test_native_engine.py::test_reset_diarization_starts_a_new_meeting`: expected 2, observed 3.

**Impact**
- The current synthetic/native diarization contract is not met in these tests.
- The reset test also makes it important to distinguish a genuine third cluster from stale state carried across a meeting boundary.

**Recommendation**
- Capture per-segment speaker assignments, embedding distances, cluster creation/merge decisions, and reset state for the failing fixture.
- Verify the result on the same pinned model/runtime and compare against the Python reference.
- Do not weaken the expected count until the fixture and intended clustering contract have been revalidated.

### [P1] 48 kHz int16 streaming test emits no update events

**Evidence**
- Same `nightly-models` run #157, job `models`.
- `python/tests/test_python_api.py::test_stream_48k_int16_bytes` fails at `self.assertTrue(updates)`; the collected update list is empty.

**Impact**
- The public Python streaming API's update-event behavior is not verified for chunked 48 kHz int16 input.
- This is distinct from final transcript correctness and should be investigated as an event/timing contract.

**Recommendation**
- Trace the input conversion path (int16 bytes -> resampling -> native feed), event polling, and update/final ordering.
- Add diagnostics for per-feed consumed frames, resampler output frames, native event count, and event type.
- Retain assertions that update events refer to valid final segment indices.

### [P2] Corpus fallback tests lack the Parquet runtime dependency

**Evidence**
- Same `nightly-models` run #157, job `models`.
- Both outage/cache tests enter `_ParquetRows` from `python/sherpa_embed_asr/corpus_eval.py`.
- Import fails with `ModuleNotFoundError: No module named 'pyarrow'`.

**Impact**
- The tests cannot validate the intended fallback behavior when the datasets-server endpoint is unavailable.
- The failure is currently an environment/dependency failure, not evidence that the cache fallback algorithm itself is incorrect.

**Recommendation**
- Declare `pyarrow` in the test/evaluation extra used by this workflow, or isolate the fallback behind an explicit optional dependency and test its absence separately.
- Keep a test for complete-cache operation during network outage and another for incomplete-cache failure.

### [P2] Plaintext voiceprint-store migration can overwrite a concurrent update

**Evidence**
- `src/voiceprint_db.cpp`, `VoiceprintDb::Open`: the existing plaintext store is loaded before acquiring `FileLock`; after the lock is acquired, the already-loaded `store_` is written back encrypted.
- The normal `Commit` path correctly performs read/refresh/change/write while holding the lock, but the migration path does not re-read the latest store under that lock.

**Impact**
- If another process updates the plaintext store between the initial load and migration lock acquisition, migration can write the stale snapshot and discard the concurrent update.

**Recommendation**
- Acquire the store lock before the migration read, reload the current file while holding the lock, then encrypt/write that exact snapshot.
- Add a multi-process regression test that races first-open migration against a normal writer.

### [P2] POSIX atomic replacement does not sync the parent directory

**Evidence**
- `src/file_io.cpp`, `WritePrivateFileAtomic`: the temporary file is fsynced and renamed, but the containing directory is not fsynced after rename.
- The Windows path uses `FlushFileBuffers` and `MOVEFILE_WRITE_THROUGH`; the POSIX path has no corresponding directory durability step.

**Impact**
- Replacement is atomic for concurrent readers, but after sudden power loss or kernel crash the rename itself is not guaranteed durable on filesystems that require a directory fsync.

**Recommendation**
- After successful rename, open the parent directory and fsync it on supported POSIX platforms. Document any platform/filesystem exceptions.
- Add fault-injection or crash-consistency coverage if durable persistence is a product requirement.

### [P2] CMake declares an unused FetchContent option

**Evidence**
- `CMakeLists.txt` declares `SHERPA_EMBED_ASR_FETCH_SHERPA`, described as fetching sherpa-onnx via FetchContent.
- The inspected CMake configuration does not consume this option or declare a sherpa-onnx FetchContent dependency. The only active FetchContent path inspected is for kaldi-native-fbank.

**Impact**
- Users can enable a configuration option that has no effect, creating a misleading build contract.

**Recommendation**
- Either implement the advertised fetch path with a pinned revision and license/build checks, or remove/deprecate the unused option and update documentation.

### [P3] CMake FetchContent usage emits a deprecation warning

**Evidence**
- ASan job log for run #157 reports that direct `FetchContent_Populate(kaldi_native_fbank)` is deprecated under CMake 4.5 / CMP0169.

**Impact**
- Not the cause of the current build failure, but a future CMake release may remove this path.

**Recommendation**
- Migrate to `FetchContent_MakeAvailable` where compatible, or use the documented policy transition temporarily with an explicit compatibility note.

## Positive observations

- `SessionAudio::Append` no longer reserves exactly the new size on every push; this removes a quadratic-growth pattern.
- `WritePrivateFileAtomic` uses unique temporary names and retries interrupted POSIX writes/fsync.
- Voiceprint commits use a process-level lock and refresh the latest on-disk state before normal read-modify-write commits.
- Transcript character storage now uses a code point plus timestamp rather than a per-character UTF-8 string allocation; JSON and saved-session serialization retain UTF-8 representation.
- Benchmark timeline points and full historical run payloads are bounded.
- The TSan job passed in the reviewed nightly run, including the shared-trunk concurrent-call scenario.
- License/redistribution audit passed in the reviewed smoke run.

## CI snapshot at review time

| Workflow/job | Run | Result | Notes |
|---|---:|---|---|
| smoke / cmake-abi-shell | #569 | FAIL | Compile error: missing `LangModel::rec` |
| nightly-models / models | #157 | FAIL | 3 test failures and 2 errors |
| nightly-models / tsan | #157 | PASS | TSan stages completed |
| nightly-models / asan | #157 | FAIL | Runner shutdown/termination (exit 143), not a sanitizer finding in the captured log |
| smoke / license audit | #569 | PASS | License and redistribution audit step passed |

The ASan job was terminated by a runner shutdown signal while building; this is classified as infrastructure/incomplete evidence, not as a confirmed memory-safety defect.

## Recommended remediation order

1. Restore the no-sherpa ABI-shell build.
2. Reproduce and resolve the 48 kHz update-event regression.
3. Diagnose the extra diarization cluster without relaxing the acceptance contract.
4. Fix the Parquet test dependency declaration.
5. Make plaintext-store migration use a lock-protected reload.
6. Complete POSIX rename durability and clean up the CMake option/deprecation debt.

## Change boundary

This commit adds only this review report. No files under `src/`, `include/`, `python/`, `CMakeLists.txt`, or runtime/build scripts were changed.
