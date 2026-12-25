/**
 * @file voiceprint_db.hpp
 * @brief The voiceprint store on disk (docs/VOICEPRINT_DB.md). Internal.
 *
 * One class for every holder of the store: the engine's IdentifyingClusterer
 * and the stand-alone handle of the C ABI (asr_voiceprint_db_*). It keeps
 *   - the store (oed::Store, OEDSTOR2) and the file it came from,
 *   - the encryption options (secure_store.hpp),
 *   - "locked": the file exists but could not be opened (another user / key,
 *     altered). A locked file is never overwritten.
 *   - the file's stamp at the last load / save, so a change written by another
 *     holder (another handle, the engine, another process) is read back before
 *     this one writes: one person's edit never erases another's.
 * Each change to a person is written at once (Commit): on a failed write the
 * store goes back to what it was.
 */
#ifndef SHERPA_EMBED_ASR_VOICEPRINT_DB_HPP_
#define SHERPA_EMBED_ASR_VOICEPRINT_DB_HPP_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "oed/store.hpp"
#include "secure_store.hpp"

namespace sherpa_embed_asr {

/* What happened on Open / Refresh (for warnings). */
struct VoiceprintOpenNote {
  bool loaded = false;          /* the file was there and read */
  bool encrypted_plain = false; /* an older plaintext store was re-saved encrypted */
  std::string warning;          /* set when something went wrong (locked, re-save failed) */
};

class VoiceprintDb {
 public:
  explicit VoiceprintDb(std::string model_key = "campplus", std::string model_id = "campplus");

  /* Read the store at path ("" = in memory only). A missing file is an
   * empty store (written on the first change). A store that cannot be opened
   * leaves this one empty and locked. */
  void Open(const std::string& path, const SecureStoreOptions& opt, VoiceprintOpenNote* note);

  const std::string& Path() const { return path_; }
  bool Locked() const { return locked_; }
  const std::string& LockError() const { return lock_error_; }
  /* the reason a write is refused ("" = writable) */
  std::string WriteRefusal() const;

  oed::Store& Store() { return store_; }
  const oed::Store& Store() const { return store_; }

  /* The speaker model in use (speaker_model_id.hpp), known once it is loaded.
   * From here on voiceprints of another model are never compared: this store
   * is emptied, and a file with such voiceprints is locked (left as it is)
   * until they are deleted. Checked again on every Refresh. "" = fine, or the
   * reason. *note: it cannot be told. */
  std::string UseModel(const std::string& id, std::string* note = nullptr);
  const std::string& Model() const { return model_; }

  /* Replace the whole store (settings pack import) and unlock. */
  void Replace(oed::Store store);
  void SetLocked(bool locked, const std::string& why);

  /* Write to Path() (dest "" ) or to another file. Refuses to overwrite a
   * locked Path(). Path() is written holding <store>.lock. */
  bool Save(const std::string& dest, std::string* err);

  /* Read the file again when another holder changed it since this one last
   * read or wrote it. Returns true when the store was replaced. A file that
   * can no longer be opened locks this holder (it keeps what it had). */
  bool Refresh(std::string* err);

  /* Apply change to the store and write it (when there is a file). On a
   * failed change or write the store is restored. No file: in memory only.
   * With a file the whole read-change-write holds <store>.lock (FileLock),
   * and refresh_first reads another holder's newer file inside it first, so
   * two programs that change the store at once both keep their change
   * (*refreshed: the store was replaced from the file). A holder with
   * changes of its own not yet on disk passes refresh_first = false.
   * keep_unsaved: a change whose write fails stays in memory (pending, goes
   * with the next save) instead of being undone; *ran tells whether change
   * was called at all (false: the lock was not taken). */
  bool Commit(const std::function<bool(oed::Store&, std::string*)>& change, std::string* err,
              bool refresh_first = true, bool* refreshed = nullptr, bool keep_unsaved = false,
              bool* ran = nullptr);

  /* how long a write waits for another program's write (ms) */
  void SetLockTimeout(int ms) { lock_timeout_ms_ = ms; }

  /* [{"id","name","samples","seconds","status"}] — active samples only */
  std::string ProfilesJson() const;
  /* one person with every sample, or "" when there is none:
   * {"id","name","active","status","samples","seconds","sample_list":[
   *   {"id","source","condition","seconds","weight","state"}]} */
  std::string ProfileJson(const std::string& id) const;

 private:
  std::string Stamp() const;
  static const char* const kStampUnreadable; /* Stamp() of a file that exists but cannot be read */
  bool SaveUnlocked(const std::string& dest, std::string* err);
  std::string CheckModel(std::string* note);

  oed::Store store_;
  std::string model_key_, model_id_;
  std::string model_; /* UseModel; "" = not checked */
  std::string path_;
  SecureStoreOptions opt_;
  bool locked_ = false;
  std::string lock_error_;
  int lock_timeout_ms_ = 10000;
  std::string stamp_; /* "" = no file at the last load / save */
};

/* One enrollment window: an embedding and its speech seconds. */
struct EnrollWindow {
  std::vector<float> emb;
  double seconds = 0.0;
};

/* Pre-enrollment audio → embeddings: frames 30 dB under the peak are dropped
 * (10 ms frames), the rest is cut into 3 s windows (the last one takes a
 * remainder under 0.5 s; at least 0.5 s of speech). Windows whose embedding
 * is empty or all zero are skipped. Empty + *err when nothing is usable. */
std::vector<EnrollWindow> EnrollWindows(const float* samples, int32_t n, int32_t sample_rate,
                                        const std::function<std::vector<float>(const float*, int32_t)>& embed,
                                        std::string* err);

/* Mono float PCM from src_rate to dst_rate (linear interpolation). */
std::vector<float> ResampleLinear(const float* samples, int64_t n, int32_t src_rate, int32_t dst_rate);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_VOICEPRINT_DB_HPP_ */
