// Native multi-process FileLock/VoiceprintDb lost-update test (Linux CI).
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include "voiceprint_db.hpp"

using namespace sherpa_embed_asr;

int main() {
  for (int round = 0; round < 20; ++round) {
    char pattern[] = "/tmp/sea-vp-multiprocess-XXXXXX";
    char* dir = mkdtemp(pattern);
    if (!dir) return 1;
    const std::string path = std::string(dir) + "/voiceprints.oed";
    int ready[2], go_a[2], go_b[2];
    if (pipe(ready) || pipe(go_a) || pipe(go_b)) return 2;

    auto child = [&](const char* id, int go_read) -> pid_t {
      const pid_t pid = fork();
      if (pid != 0) return pid;
      /* Keep the ready writer and this child's release reader open. The
       * parent closes its unused ends only after both children are forked. */
      close(ready[0]);
      close(go_a[1]);
      close(go_b[1]);
      if (go_read == go_a[0]) {
        close(go_b[0]);
      } else {
        close(go_a[0]);
      }

      VoiceprintDb db;
      SecureStoreOptions opt; opt.encrypt = false;
      db.Open(path, opt, nullptr);
      const char signal = 'R';
      if (write(ready[1], &signal, 1) != 1) _exit(10);
      char release = 0;
      if (read(go_read, &release, 1) != 1) _exit(11);
      std::string err;
      const bool ok = db.Commit([&](oed::Store& store, std::string*) {
        store.AddUserSample(id, std::vector<double>{1.0, 0.25, 0.5}, 1.0,
                            "fault-injection", 1.0, "", id, "");
        return true;
      }, &err, true);
      if (!ok) { std::cerr << "child " << id << ": " << err << "\n"; _exit(12); }
      _exit(0);
    };

    const pid_t a = child("writer-a", go_a[0]);
    const pid_t b = child("writer-b", go_b[0]);
    if (a < 0 || b < 0) return 3;

    /* Parent owns only the ready reader and release writers after fork. */
    close(ready[1]);
    close(go_a[0]);
    close(go_b[0]);

    char signals[2];
    if (read(ready[0], &signals[0], 1) != 1 || read(ready[0], &signals[1], 1) != 1) return 4;
    const char release = 'G';
    if (write(go_a[1], &release, 1) != 1 || write(go_b[1], &release, 1) != 1) return 5;
    int sa=0,sb=0;
    waitpid(a,&sa,0); waitpid(b,&sb,0);
    close(ready[0]); close(go_a[1]); close(go_b[1]);
    if (!WIFEXITED(sa) || WEXITSTATUS(sa) || !WIFEXITED(sb) || WEXITSTATUS(sb)) return 6;

    VoiceprintDb check;
    SecureStoreOptions opt; opt.encrypt = false;
    check.Open(path, opt, nullptr);
    if (!check.Store().Find("writer-a") || !check.Store().Find("writer-b") ||
        check.Store().Profiles().size() != 2) {
      std::cerr << "lost update in round " << round << "\n";
      return 7;
    }
    std::remove(path.c_str());
    std::remove((path + ".lock").c_str());
    rmdir(dir);
  }
  std::cout << "voiceprint multi-process commits passed: 20/20\n";
  return 0;
}
