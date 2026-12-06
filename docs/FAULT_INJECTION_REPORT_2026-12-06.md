# Fault Injection Report: FinalizationQueue / Session Restore / Voiceprint Migration

Date: 2026-12-06
Repository: `cocomohacomo/sherpa-embed-asr`
Base implementation inspected: `eb5aa0a9d8c483277857b062e1caadc8315cc306`
Test-only commits: `fe48d07f541a7ee7cdb8c388c9a555c93d5eb946`, `ec08338f2e15d8844d9305e33f13446e968617eb`, `09a7fd5b408da4cf8fcf17ae779be5e868952d79`

## Scope and change restriction

The production implementation, existing tests, CMake files, workflow definitions, package metadata, model files and distribution artifacts were not edited.

Added only:
- `python/tests/test_review_fault_injection_20261206.py`

The test module compiles the actual `src/finalize_queue.cpp` and `src/archive.cpp` into temporary C++17 test executables at test runtime. The voiceprint migration interleaving is a deterministic source-guided fault model, because constructing a full native OED/encryption integration environment is outside this isolated test's scope. Session manifest validation is tested with the actual lightweight JSON parser and number parser, mirroring the exact ImportSession check; a full Engine::ImportSession integration test is not claimed.

## 1. FinalizationQueue

### FQ-01: Stop / Submit race

Source sequence:
1. `Submit()` calls `StartLocked()` before waiting for capacity.
2. `StartLocked()` returns immediately when `worker_.joinable()` is true.
3. `Stop()` sets `stop_ = true`, then joins the worker.
4. `WorkerMain()` exits when `stop_ && jobs_.empty()`.
5. A blocked submitter is waiting on `inflight_ < max_pending_`. When a running job completes it decrements `inflight_` and notifies `cv_`.
6. If the worker observes stop + empty queue and exits before the awakened submitter reacquires `mu_`, the submitter can enqueue after worker exit. Its earlier `StartLocked()` already returned while the worker was joinable.

Potential effects:
- job remains queued with no worker;
- `PendingSamples()` remains non-zero;
- `WaitIdle()` can wait indefinitely until a later Submit happens to restart the queue;
- Stop may return while the racing Submit has accepted work that was not drained.

The new C++ harness runs 300 gated stop/submit interleavings against the actual `src/finalize_queue.cpp`, checks processed count and pending samples, and also checks post-Stop restart. It includes worker exception injection to verify sticky failure and inflight release.

Classification: high-priority concurrency race candidate. A deterministic failure is a confirmed reproduction; a clean 300-round run is only a bounded stress result, not proof of absence. TSan coverage is still required.

### FQ-02: worker exception

The harness injects a throwing ProcessFn and checks:
- `Failed()` reports the first exception;
- `WaitIdle()` returns;
- `PendingSamples()` returns to zero.

This tests the actual queue implementation, not a Python model.

## 2. Session restore

### SR-01: Archive container corruption

The new C++ harness compiles the actual `src/archive.cpp` and exercises `EncodeArchive()` / `DecodeArchive()` with:
- truncated fixed header;
- hostile entry count;
- truncated entry name;
- truncated entry payload;
- duplicate names;
- traversal-style entry name;
- trailing bytes;
- 64-bit payload length overflow / impossible declared size.

For rejected inputs, it also verifies that the caller's previous output vector is unchanged. This is a direct test of the archive decoder, not the full Engine restore transaction.

### SR-02: session_end_sec semantic validation

Observed source:
```cpp
double end = 0.0;
if (const json::JsonValue* e = root.Get("session_end_sec")) ParseWholeDouble(e->str, &end);
if (!(end >= 0.0) || end > 1e9) return fail("saved session: bad session_end_sec", ASR_ERR_FORMAT);
```

The boolean result from `ParseWholeDouble` is ignored. When parsing fails, the output argument is not assigned, so `end` remains 0.0 and passes the following range check. The field is also optional in this code path: if absent, `end` remains 0.0.

The harness uses the repository's actual `json_lite.hpp` and inline `ParseWholeDouble()` and mirrors the exact check with:
- string value `"not-a-number"`;
- missing `session_end_sec`.

Both are accepted by the current validation expression. A source assertion ties this observation to the current ImportSession code.

Classification: confirmed validation gap in the manifest check. This is distinct from archive byte-level corruption handling. The complete restore transaction, including transcript, diarizer, audio and settings rollback behavior, still needs native integration/fault-injection coverage.

## 3. Voiceprint migration

### VP-01: legacy plaintext migration overwrites a concurrent commit

Observed `VoiceprintDb::Open()` flow:
- `LoadSecureStore(path_, ...)` reads the legacy plaintext store into a local `loaded` object;
- `store_ = std::move(loaded)`;
- only then does it acquire `FileLock`;
- it writes `store_` through `SaveSecureStore()`;
- unlike `Commit()`, this migration path does not call `Refresh()` after acquiring the lock.

The test uses events/barriers to force this schedule:
1. migration reads legacy profile snapshot;
2. another holder commits an additional profile;
3. migration obtains the lock and saves the earlier snapshot;
4. the concurrent profile disappears.

The test also asserts the current source order and that the Open migration block contains no `Refresh()`.

Classification: deterministic reproduction of the source-described lost-update interleaving. This is a source-guided file-state model, not an integration run through the encryption backend or OS FileLock. A native multi-process test with a legacy OEDSTOR2 fixture is still needed to verify the complete implementation path.

### VP-02: migration write failure

The source inspection verifies that failure to acquire the migration lock or re-encrypt the legacy store sets `note->warning`; this branch does not set `locked_ = true`. The legacy data remains loaded in memory, while the file remains plaintext if the rewrite failed. Whether this is the intended degraded mode should be explicit in the storage contract.

## 4. Execution status

The new test file is included in the normal `python -m unittest discover -s python/tests -v` command in both smoke and nightly workflows.

Latest CI status checked after the report/test commits:
- Smoke #584, #585 and #586: failed at the no-sherpa ABI-shell build before Python unittest discovery. The log confirms the same four `LangModel::rec` missing-member errors in `src/engine_decode.cpp`.
- Smoke #587, #588 and #589: in progress at the latest status check; no completed unittest result was available. #589 corresponds to the report commit.
- Nightly #173, #174, #175 and #176: cancelled during the run (ASan/TSan/models were cancelled or did not finish).
- Nightly #177: in progress; models, ASan and TSan jobs had started, but no unittest completion was available.

Therefore the C++ harnesses and Python source-guided tests are committed but **not yet CI-PASS**. Do not treat an upstream build failure as a test failure for these cases. Once a build reaches unittest discovery, individual test output must be inspected; compiler errors in the standalone harness itself must be fixed before interpreting its behavior.

## 5. Recommended remediation order (not implemented)

1. FinalizeQueue: define a synchronized accepting/stopping/stopped state. Submit must either be rejected during stop or participate in a restart protocol that cannot enqueue behind an exited worker. Wake blocked submitters on stop and return an explicit result/error.
2. Session manifest: require `session_end_sec`, require the expected JSON type, check `ParseWholeDouble` return value, and reject non-finite/out-of-range values before any settings or engine state mutation.
3. Voiceprint migration: acquire the file lock before loading the legacy store, or reload/compare the source stamp while holding the lock immediately before migration write. Preserve concurrent updates and make migration failure state explicit.
4. Add native multi-process migration tests and full Engine::ImportSession transaction/fault injection.
5. Run TSan for FinalizationQueue stop/submit and multi-holder voiceprint writes.

## 6. Change-scope audit

The compare from the preceding report commit to the latest test commit contains only:
- `python/tests/test_review_fault_injection_20261206.py` (new).

No production source, headers, existing tests, CMake, workflows, package metadata, models, fixtures or distribution artifacts changed.
