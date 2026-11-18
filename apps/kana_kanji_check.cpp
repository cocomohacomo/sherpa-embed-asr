/**
 * @file kana_kanji_check.cpp
 * @brief The engine loads two kana-kanji tables identically (docs/DOWNSIZING.md §6).
 *
 *   kana_kanji_check <full.tsv> <pruned.tsv> [seibunka_keep.tsv]
 *
 * Every reading of the full table: the spellings (Find) and the common-word
 * flag (IsWord); every spelling on its lines: ReadingOf. Exit 0 when all
 * agree, 1 otherwise (scripts/prune_kana_kanji.py, pack_distro).
 */
#include <cstdio>
#include <fstream>
#include <string>

#include "sherpa_embed_asr/seibunka.hpp"

using sherpa_embed_asr::KanaKanjiDict;

namespace {
std::u32string U32(const std::string& s) {
  std::u32string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    char32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += n;
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: kana_kanji_check <full.tsv> <pruned.tsv> [seibunka_keep.tsv]\n");
    return 2;
  }
  KanaKanjiDict a, b;
  if (!a.Load(argv[1]) || !b.Load(argv[2])) {
    std::fprintf(stderr, "kana_kanji_check: cannot load a table\n");
    return 1;
  }
  if (argc > 3) {
    a.LoadKeep(argv[3]);
    b.LoadKeep(argv[3]);
  }
  std::ifstream in(argv[1], std::ios::binary);
  std::string line;
  size_t readings = 0, spellings = 0, diff = 0;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::u32string r = U32(line.substr(0, tab));
    const auto fa = a.Find(r), fb = b.Find(r);
    bool same = fa.size() == fb.size() && a.IsWord(r) == b.IsWord(r);
    for (size_t i = 0; same && i < fa.size(); ++i) same = fa[i].surface == fb[i].surface && fa[i].cost == fb[i].cost;
    const std::string rest = line.substr(tab + 1);
    for (size_t p = 0; p < rest.size();) {
      size_t e = rest.find(',', p);
      if (e == std::string::npos) e = rest.size();
      const std::string item = rest.substr(p, e - p);
      p = e + 1;
      const std::u32string s = U32(item.substr(0, item.rfind(':')));
      std::u32string ra, rb;
      same = same && a.ReadingOf(s, &ra) == b.ReadingOf(s, &rb) && ra == rb;
      ++spellings;
    }
    ++readings;
    if (!same && diff++ < 5) std::fprintf(stderr, "differs: %s\n", line.c_str());
  }
  const bool ok = diff == 0 && a.size() == b.size();
  std::printf("kana_kanji_check: %zu readings, %zu spellings, %zu differ, live %zu / %zu: %s\n", readings, spellings,
              diff, a.size(), b.size(), ok ? "identical" : "DIFFERENT");
  return ok ? 0 : 1;
}
