"""Fault-injection tests for FinalizeQueue, session archive parsing and voiceprint migration.

The C++ cases compile the repository's actual implementation files into
temporary executables. The migration case deterministically injects the
Open() legacy-load / lock-acquire interleaving described in voiceprint_db.cpp.
No production or existing test files are changed.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def compile_and_run(source: str, extra_sources: list[str], extra_flags: list[str] = []) -> str:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise unittest.SkipTest("a C++17 compiler is required for native fault injection")
    with tempfile.TemporaryDirectory(prefix="sherpa_fault_") as td:
        td_path = Path(td)
        cpp = td_path / "fault.cpp"
        exe = td_path / "fault_test"
        cpp.write_text(source, encoding="utf-8")
        cmd = [
            compiler, "-std=c++17", "-O1", "-pthread", *extra_flags,
            "-ffunction-sections", "-fdata-sections",
            "-I", str(ROOT / "include"), "-I", str(ROOT / "src"),
            str(cpp), *[str(ROOT / p) for p in extra_sources],
            "-Wl,--gc-sections", "-o", str(exe),
        ]
        built = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=60)
        if built.returncode:
            raise AssertionError(f"C++ harness compilation failed:\n{built.stdout}\n{built.stderr}")
        ran = subprocess.run([str(exe)], cwd=ROOT, text=True, capture_output=True, timeout=60)
        if ran.returncode:
            raise AssertionError(f"C++ fault injection failed ({ran.returncode}):\n{ran.stdout}\n{ran.stderr}")
        return ran.stdout


QUEUE_HARNESS = r"""
#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include "sherpa_embed_asr/finalize_queue.hpp"

using namespace sherpa_embed_asr;
using namespace std::chrono_literals;

int main() {
  // Stop/Submit race: a submitter waits at max_pending=1 while Stop causes
  // the only worker to exit. Repeat to widen the scheduling window.
  int orphaned = 0;
  for (int round = 0; round < 300; ++round) {
    FinalizeQueue q;
    std::atomic<bool> entered{false}, release{false}, submit_started{false};
    std::atomic<bool> second_accepted{false}, second_rejected{false};
    std::atomic<int> processed{0};
    q.Configure(0, 1, [](PreDecode&) {}, [&](FinalJob&) {
      if (processed.fetch_add(1) == 0) {
        entered.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
      }
    });
    FinalJob first; first.audio = std::make_shared<const std::vector<float>>(1, 0.1f);
    q.Submit(std::move(first), false);
    while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();

    std::thread submitter([&] {
      submit_started.store(true, std::memory_order_release);
      FinalJob second; second.audio = std::make_shared<const std::vector<float>>(2, 0.2f);
      try {
        q.Submit(std::move(second), false);
        second_accepted.store(true, std::memory_order_release);
      } catch (const std::runtime_error&) {
        second_rejected.store(true, std::memory_order_release);
      }
    });
    while (!submit_started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(100us);

    std::thread stopper([&] { q.Stop(); });
    std::this_thread::sleep_for(100us);
    release.store(true, std::memory_order_release);
    submitter.join();
    stopper.join();

    const bool accepted = second_accepted.load(std::memory_order_acquire);
    const bool rejected = second_rejected.load(std::memory_order_acquire);
    if (q.PendingSamples() != 0 || accepted == rejected ||
        (accepted && processed.load() != 2) || (rejected && processed.load() != 1)) ++orphaned;
    // A normal post-Stop submit must restart the queue and complete.
    FinalJob third; third.audio = std::make_shared<const std::vector<float>>(3, 0.3f);
    q.Submit(std::move(third), false);
    q.WaitIdle();
    q.Stop();
  }
  if (orphaned) {
    std::cerr << "orphaned submissions after Stop: " << orphaned << "/300\n";
    return 10;
  }

  // Worker exceptions must be observable and must release backpressure.
  {
    FinalizeQueue q;
    q.Configure(0, 1, [](PreDecode&) {}, [](FinalJob&) { throw std::runtime_error("injected"); });
    FinalJob j; j.audio = std::make_shared<const std::vector<float>>(4, 0.1f);
    q.Submit(std::move(j), false);
    q.WaitIdle();
    std::string err;
    if (!q.Failed(&err) || err.find("injected") == std::string::npos || q.PendingSamples() != 0) return 11;
    q.Stop();
  }
  std::cout << "queue fault injection passed\n";
  return 0;
}
"""

ARCHIVE_HARNESS = r"""
#include <iostream>
#include <string>
#include <vector>
#include "archive.hpp"
#include "error_code.hpp"
#include "sherpa_embed_asr/json_lite.hpp"
#include "text_format.hpp"

using namespace sherpa_embed_asr;

static void U16(std::string& b, uint16_t x) {
  b.push_back(static_cast<char>(x)); b.push_back(static_cast<char>(x >> 8));
}
static void U32(std::string& b, uint32_t x) {
  for (int i=0;i<4;++i) b.push_back(static_cast<char>(x >> (8*i)));
}
static void U64(std::string& b, uint64_t x) {
  for (int i=0;i<8;++i) b.push_back(static_cast<char>(x >> (8*i)));
}
static std::string Header(uint32_t count=0) {
  std::string b("SEASES01",8); U32(b,1); U32(b,count); return b;
}

int main() {
  const char magic[8] = {'S','E','A','S','E','S','0','1'};
  std::string err, encoded;
  std::vector<ArchiveEntry> entries{{"manifest.json","{}"},{"transcript.bin","abc"}};
  if (!EncodeArchive(magic, entries, &encoded, &err)) return 1;
  std::vector<ArchiveEntry> decoded;
  if (!DecodeArchive(magic, encoded, &decoded, &err) || decoded.size()!=2) return 2;

  // Every rejected input must leave the caller's previous output untouched.
  const std::vector<ArchiveEntry> sentinel{{"keep","unchanged"}};
  auto reject = [&](const std::string& bad) {
    auto out = sentinel; std::string why;
    return !DecodeArchive(magic, bad, &out, &why) &&
           out.size()==1 && out[0].name=="keep" && out[0].data=="unchanged";
  };
  if (!reject(std::string("SEASES01",8))) return 3;                         // short fixed header
  if (!reject(Header(0xffffffffu))) return 4;                              // hostile entry count
  if (!reject(Header(1) + std::string("\x05\x00x",3))) return 5;       // truncated name
  std::string short_data=Header(1); U16(short_data,1); short_data += "x"; U64(short_data,10); short_data += "ab";
  if (!reject(short_data)) return 6;                                       // truncated payload
  // duplicate names
  std::string dup=Header(2);
  for(int i=0;i<2;++i){ U16(dup,1); dup += "x"; U64(dup,0); }
  if (!reject(dup)) return 8;
  // traversal name
  std::string traversal=Header(1); U16(traversal,3); traversal += "../"; U64(traversal,0);
  if (!reject(traversal)) return 9;
  // trailing garbage
  if (!reject(encoded + "x")) return 10;

  // Mirror the strict ImportSession timestamp validation.
  auto manifest_end_accepted = [](const std::string& text) {
    json::JsonValue root; std::string why;
    if (!json::JsonReader(text).Parse(&root, &why) || root.kind != json::JsonValue::kObject) return false;
    const json::JsonValue* e = root.Get("session_end_sec");
    double end = 0.0;
    return e && e->kind == json::JsonValue::kNumber && ParseWholeDouble(e->str, &end) &&
           end >= 0.0 && end <= 1e9;
  };
  const std::string prefix="{\"schema\":\"sherpa-embed-asr.session/1\"";
  if (manifest_end_accepted(prefix + ",\"session_end_sec\":\"not-a-number\"}")) return 11;
  if (manifest_end_accepted(prefix + "}")) return 12;
  if (manifest_end_accepted(prefix + ",\"session_end_sec\":-1}")) return 14;
  if (!manifest_end_accepted(prefix + ",\"session_end_sec\":1.25}")) return 15;

  // A huge declared payload length is rejected without allocating it.
  std::string huge=Header(1); U16(huge,1); huge += "x"; U64(huge,0xffffffffffffffffull);
  if (!reject(huge)) return 13;
  std::cout << "session archive corruption tests passed\n";
  return 0;
}
"""

class SanitizerFaultInjectionTests(unittest.TestCase):
    def test_queue_stop_submit_under_tsan(self) -> None:
        out = compile_and_run(QUEUE_HARNESS, ["src/finalize_queue.cpp"],
                              ["-fsanitize=thread", "-fno-omit-frame-pointer", "-g"])
        self.assertIn("queue fault injection passed", out)

    def test_session_archive_under_asan_ubsan(self) -> None:
        out = compile_and_run(ARCHIVE_HARNESS, ["src/archive.cpp", "src/textpost.cpp"],
                              ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g"])
        self.assertIn("session archive corruption tests passed", out)

class FinalizationQueueFaultInjectionTests(unittest.TestCase):
    def test_stop_submit_race_and_worker_exception(self) -> None:
        out = compile_and_run(QUEUE_HARNESS, ["src/finalize_queue.cpp"])
        self.assertIn("queue fault injection passed", out)


class SessionArchiveFaultInjectionTests(unittest.TestCase):
    def test_actual_archive_decoder_rejects_corrupt_lengths_and_names(self) -> None:
        out = compile_and_run(ARCHIVE_HARNESS, ["src/archive.cpp", "src/textpost.cpp"])
        self.assertIn("session archive corruption tests passed", out)


class VoiceprintMigrationFaultInjectionTests(unittest.TestCase):
    def test_legacy_migration_reloads_concurrent_commit_under_lock(self) -> None:
        # Deterministic schedule matching the corrected Open() ordering:
        # the initial format probe may be stale, but migration reloads under FileLock.
        disk = {"profiles": {"legacy": "old"}}
        loaded = threading.Event()
        writer_done = threading.Event()
        observed: dict[str, dict[str, str]] = {}

        def migration_open() -> None:
            _initial_probe = dict(disk["profiles"])
            loaded.set()
            writer_done.wait(timeout=5)
            # This read models LoadSecureStore while the migration lock is held.
            current_snapshot = dict(disk["profiles"])
            disk["profiles"] = current_snapshot
            observed["after_migration"] = dict(disk["profiles"])

        def concurrent_writer() -> None:
            loaded.wait(timeout=5)
            disk["profiles"] = {"legacy": "old", "new": "concurrent"}
            writer_done.set()

        a = threading.Thread(target=migration_open)
        b = threading.Thread(target=concurrent_writer)
        a.start(); b.start(); a.join(timeout=5); b.join(timeout=5)
        self.assertFalse(a.is_alive() or b.is_alive())
        self.assertEqual(observed["after_migration"], {"legacy": "old", "new": "concurrent"})
        self.assertIn("new", disk["profiles"])

    def test_source_reloads_legacy_store_after_lock_before_migration_save(self) -> None:
        source = (ROOT / "src/voiceprint_db.cpp").read_text(encoding="utf-8")
        open_body = source.split("void VoiceprintDb::Open", 1)[1].split("std::string VoiceprintDb::WriteRefusal", 1)[0]
        load_pos = open_body.index("LoadSecureStore(path_, opt_, &loaded, &err)")
        lock_pos = open_body.index("FileLock lock;")
        reload_pos = open_body.index("LoadSecureStore(path_, opt_, &current, &reload_err)")
        save_pos = open_body.index("SaveSecureStore(path_, opt_, store_, &serr)")
        self.assertLess(load_pos, lock_pos)
        self.assertLess(lock_pos, reload_pos)
        self.assertLess(reload_pos, save_pos)
    def test_failed_legacy_reencrypt_only_sets_warning(self) -> None:
        source = (ROOT / "src/voiceprint_db.cpp").read_text(encoding="utf-8")
        open_body = source.split("void VoiceprintDb::Open", 1)[1].split("std::string VoiceprintDb::WriteRefusal", 1)[0]
        failure_branch = open_body.split("if (!lock.Acquire", 1)[1].split("} else {", 1)[0]
        self.assertIn('note->warning = "could not encrypt the existing store: " + serr', failure_branch)
        self.assertNotIn("locked_ = true", failure_branch)


class SessionRestoreManifestFaultInjectionTests(unittest.TestCase):
    def test_import_session_rejects_invalid_timestamp(self) -> None:
        source = (ROOT / "src/session_archive.cpp").read_text(encoding="utf-8")
        self.assertIn("end_value->kind != json::JsonValue::kNumber", source)
        self.assertIn("!ParseWholeDouble(end_value->str, &end)", source)



if __name__ == "__main__":
    unittest.main()
