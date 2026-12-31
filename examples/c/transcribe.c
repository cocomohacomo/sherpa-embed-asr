/*
 * transcribe.c — minimal C consumer of the sherpa-embed-asr C ABI.
 *
 *   transcribe <mono-16bit.wav> [json|srt|vtt|txt] [--no-diarization]
 *
 * Streams the WAV through the engine in 100 ms chunks (as a live capture
 * would), prints final lines with speaker and character timing to stderr,
 * then writes the session transcript (corrected speakers) to stdout.
 * Models / configs are found next to the library (install-root discovery),
 * so it runs from any working directory without environment variables.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa_embed_asr/asr_c_api.h"

static int read_wav(const char* path, float** pcm, int32_t* n, int32_t* sample_rate) {
  FILE* f = fopen(path, "rb");
  if (!f) return 0;
  char hdr[12];
  if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
    fclose(f);
    return 0;
  }
  uint16_t fmt = 0, ch = 0, bits = 0;
  uint32_t rate = 0;
  for (;;) {
    char id[4];
    uint32_t size = 0;
    if (fread(id, 1, 4, f) != 4 || fread(&size, 4, 1, f) != 1) break;
    if (!memcmp(id, "fmt ", 4)) {
      unsigned char b[16];
      if (size < 16 || fread(b, 1, 16, f) != 16) break;
      fmt = (uint16_t)(b[0] | b[1] << 8);
      ch = (uint16_t)(b[2] | b[3] << 8);
      rate = (uint32_t)(b[4] | b[5] << 8 | b[6] << 16 | (uint32_t)b[7] << 24);
      bits = (uint16_t)(b[14] | b[15] << 8);
      fseek(f, (long)(size - 16 + (size & 1)), SEEK_CUR);
    } else if (!memcmp(id, "data", 4)) {
      if (fmt != 1 || ch != 1 || bits != 16) break;
      *sample_rate = (int32_t)rate;
      int16_t* raw = (int16_t*)malloc(size);
      if (!raw || fread(raw, 1, size, f) != size) {
        free(raw);
        break;
      }
      *n = (int32_t)(size / 2);
      *pcm = (float*)malloc(sizeof(float) * (size_t)*n);
      for (int32_t i = 0; i < *n; ++i) (*pcm)[i] = raw[i] / 32768.0f;
      free(raw);
      fclose(f);
      return 1;
    } else {
      fseek(f, (long)(size + (size & 1)), SEEK_CUR);
    }
  }
  fclose(f);
  return 0;
}

static void on_event(const AsrEvent* ev, void* user) {
  (void)user;
  if (ev->type == ASR_EVENT_FINAL && ev->text && *ev->text) {
    fprintf(stderr, "[%7.2f-%7.2f] %-6s %s", ev->speech_t0_sec, ev->speech_t1_sec,
            ev->spk_id ? ev->spk_id : "", ev->text);
    if (ev->char_count > 0)
      fprintf(stderr, "  (%d chars, first at %.2f s)", ev->char_count, ev->char_times[0]);
    fputc('\n', stderr);
  } else if (ev->type == ASR_EVENT_RELABEL && ev->turn_index == 0) {
    fprintf(stderr, "-- speaker relabel (%s, %d pieces)\n", ev->text ? ev->text : "", ev->speaker_count);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <mono 16-bit wav> [json|srt|vtt|txt] [--no-diarization]\n", argv[0]);
    return 2;
  }
  const char* format = argc > 2 && argv[2][0] != '-' ? argv[2] : "srt";
  int diar = 1;
  for (int i = 2; i < argc; ++i)
    if (!strcmp(argv[i], "--no-diarization")) diar = 0;
  float* pcm = NULL;
  int32_t n = 0, rate = 16000;
  if (!read_wav(argv[1], &pcm, &n, &rate)) {
    fprintf(stderr, "need a mono 16-bit PCM WAV: %s\n", argv[1]);
    return 1;
  }
  fprintf(stderr, "sherpa-embed-asr %s (header %s)\n", asr_version(), ASR_VERSION_STRING);
  AsrConfig cfg;
  ASR_CONFIG_INIT(&cfg); /* version-safe: passes sizeof(AsrConfig) of this header */
  cfg.enable_diarization = diar;
  cfg.sample_rate = rate; /* the engine converts other rates to 16 kHz */
  AsrEngine* eng = ASR_ENGINE_CREATE(&cfg, "emit_partials=0");
  if (!eng || !asr_engine_is_ready(eng)) {
    if (eng) {
      fprintf(stderr, "engine init failed (%s): %s\n", asr_error_name(asr_engine_last_error_code(eng)),
              asr_engine_last_error(eng));
      asr_engine_destroy(eng);
    }
    char missing[2048];
    asr_bundle_check(NULL, missing, (int32_t)sizeof(missing));
    fprintf(stderr, "missing files:\n%s", missing);
    return 1;
  }
  asr_engine_set_callback(eng, on_event, NULL);
  const int32_t chunk = rate / 10;
  for (int32_t i = 0; i < n; i += chunk)
    asr_engine_push_pcm(eng, pcm + i, n - i < chunk ? n - i : chunk);
  asr_engine_flush(eng);
  const int len = asr_engine_export(eng, format, NULL, 0);
  if (len < 0) {
    fprintf(stderr, "unknown format %s\n", format);
    return 2;
  }
  char* out = (char*)malloc((size_t)len + 1);
  asr_engine_export(eng, format, out, len + 1);
  fwrite(out, 1, (size_t)len, stdout);
  fprintf(stderr, "rtf=%.3f\n", asr_engine_rtf(eng));
  free(out);
  free(pcm);
  asr_engine_destroy(eng);
  return 0;
}
