/**
 * @file audio_decoders_impl.cpp
 * @brief The vendored single-file decoders' implementations (third_party/audio_decoders,
 *        public domain / MIT-0), in one translation unit. Compiled without our warnings.
 */
#define DR_WAV_IMPLEMENTATION
#define DR_WAV_NO_STDIO
#define DR_FLAC_IMPLEMENTATION
#define DR_FLAC_NO_STDIO
#define DR_MP3_IMPLEMENTATION
#define DR_MP3_NO_STDIO
#include "dr_wav.h"
#include "dr_flac.h"
#include "dr_mp3.h"

#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#include "stb_vorbis.c"
