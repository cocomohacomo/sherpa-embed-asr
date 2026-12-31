cmake_minimum_required(VERSION 3.16)
project(sherpa_embed_asr VERSION 0.20.0 LANGUAGES CXX)
# asr_c_api.h carries the version as macros (ASR_VERSION_*): they must say the same
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/sherpa_embed_asr/asr_c_api.h" _asr_header)
string(REGEX MATCH "#define ASR_VERSION_STRING \"([0-9.]+)\"" _m "${_asr_header}")
if(NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION)
  message(FATAL_ERROR "asr_c_api.h ASR_VERSION_STRING (${CMAKE_MATCH_1}) != project version ${PROJECT_VERSION}")
endif()

# Prefer g++ on mixed clang/g++ hosts (e.g. some cloud images).
# Override with -DCMAKE_CXX_COMPILER=...
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Sources hold Japanese literals (U'、', u8"…"): every MSVC target reads them as
# UTF-8 (the unit tests and tools compile src/*.cpp themselves).
if(MSVC)
  add_compile_options(/utf-8)
endif()

option(SHERPA_EMBED_ASR_BUILD_APPS "Build demo apps" ON)
option(SHERPA_EMBED_ASR_FETCH_SHERPA "Fetch sherpa-onnx via FetchContent" OFF)
option(SHERPA_EMBED_ASR_WITH_TRUNK
  "Opt-in CAM++ trunk embedder (kaldi-native-fbank + sherpa's onnxruntime)" ON)

# Locate sherpa-onnx C API (preferred: SHERPA_ONNX_ROOT or find_package).
set(SHERPA_EMBED_ASR_HAS_SHERPA 0)
# Cached so automatic re-configures (CMakeLists edits) keep finding sherpa
# instead of silently producing an ABI-only shell.
set(SHERPA_ONNX_ROOT "" CACHE PATH "sherpa-onnx folder with include/ and lib/")
if(DEFINED ENV{SHERPA_ONNX_ROOT} AND NOT "$ENV{SHERPA_ONNX_ROOT}" STREQUAL "")
  set(SHERPA_ONNX_ROOT "$ENV{SHERPA_ONNX_ROOT}" CACHE PATH "sherpa-onnx folder with include/ and lib/" FORCE)
endif()

if(SHERPA_ONNX_ROOT)
  set(_sherpa_inc "${SHERPA_ONNX_ROOT}/include")
  set(_sherpa_lib_dir "${SHERPA_ONNX_ROOT}/lib")
  # NO_CMAKE_FIND_ROOT_PATH: absolute SHERPA_ONNX_ROOT must not be re-rooted
  # under the MinGW sysroot when cross-compiling Windows from Linux.
  find_library(SHERPA_ONNX_C_API_LIB
    NAMES sherpa-onnx-c-api sherpa_onnx_c_api
    PATHS "${_sherpa_lib_dir}"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH)
  if(SHERPA_ONNX_C_API_LIB AND EXISTS "${_sherpa_inc}/sherpa-onnx/c-api/c-api.h")
    set(SHERPA_EMBED_ASR_HAS_SHERPA 1)
    message(STATUS "sherpa-onnx found at ${SHERPA_ONNX_ROOT}")
  endif()
endif()

if(NOT SHERPA_EMBED_ASR_HAS_SHERPA)
  find_path(SHERPA_ONNX_INCLUDE_DIR sherpa-onnx/c-api/c-api.h)
  find_library(SHERPA_ONNX_C_API_LIB NAMES sherpa-onnx-c-api sherpa_onnx_c_api)
  if(SHERPA_ONNX_INCLUDE_DIR AND SHERPA_ONNX_C_API_LIB)
    set(SHERPA_EMBED_ASR_HAS_SHERPA 1)
    set(_sherpa_inc "${SHERPA_ONNX_INCLUDE_DIR}")
    message(STATUS "sherpa-onnx via find_*: ${SHERPA_ONNX_C_API_LIB}")
  endif()
endif()

if(NOT SHERPA_EMBED_ASR_HAS_SHERPA)
  message(WARNING
    "sherpa-onnx C API not found. Building ABI shell without ASR runtime. "
    "Set SHERPA_ONNX_ROOT or install sherpa-onnx. Python harness still works.")
endif()

# Shared settings schema (also read by the Python harness) → C++ string.
set(_schema_json "${CMAKE_CURRENT_SOURCE_DIR}/python/sherpa_embed_asr/config_schema.json")
# As a byte array: MSVC limits a string literal to ~16 KB (C2026), the schema is larger.
file(READ "${_schema_json}" _schema_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," SHERPA_EMBED_ASR_SCHEMA "${_schema_hex}")
configure_file(src/config_schema_data.inc.in "${CMAKE_CURRENT_BINARY_DIR}/generated/config_schema_data.inc" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_schema_json}")

# The engine's objects, built once: the shared library below is made of them,
# and the Unix-only dev tools link them directly (they call C++ internals the
# library does not export).
add_library(sherpa_embed_asr_core OBJECT
  src/engine.cpp
  src/asr_model.cpp
  src/engine_stream.cpp
  src/engine_channels.cpp
  src/engine_speakers.cpp
  src/engine_hotwords.cpp
  src/channel_speakers.cpp
  src/own_voice.cpp
  src/crosstalk.cpp
  src/input_resampler.cpp
  src/engine_init.cpp
  src/engine_finalize.cpp
  src/engine_final.cpp
  src/engine_decode.cpp
  src/engine_events.cpp
  src/finalize_split.cpp
  src/finalize_queue.cpp
  src/correction.cpp
  src/correction_text.cpp
  src/stream_cuts.cpp
  src/engine_options.cpp
  src/c_api.cpp
  src/llm_context.cpp
  src/config.cpp
  src/diarization.cpp
  src/diarization_turncut.cpp
  src/diarization_relabel.cpp
  src/diarization_recluster.cpp
  src/diarization_state.cpp
  src/speaker_book.cpp
  src/diarization_segment.cpp
  src/campplus_trunk.cpp
  src/fbank.cpp
  src/ort_session.cpp
  src/voiceprint.cpp
  src/voiceprint_db.cpp
  src/speaker_model_id.cpp
  src/voiceprint_db_api.cpp
  src/voiceprint_bundle.cpp
  src/secure_store.cpp
  src/secure_blob.cpp
  src/file_io.cpp
  src/user_dir.cpp
  src/aux_iva.cpp
  src/fft.cpp
  src/segmentation.cpp
  src/turns.cpp
  src/textpost.cpp
  src/term_learner.cpp
  src/punct_tidy.cpp
  src/homophone.cpp
  src/text_core_api.cpp
  src/punct_loglinear.cpp
  src/transcript.cpp
  src/install_root.cpp
  src/sherpa_runtime.cpp
  src/swoosh_fusion.cpp
  src/transducer.cpp
  src/settings_pack.cpp
  src/settings_apply.cpp
  src/archive.cpp
  src/session_archive.cpp
  src/session_audio.cpp
  src/audio_decode.cpp
  src/audio_decoders_impl.cpp
  src/engine_settings.cpp
  src/seibunka.cpp
  src/ngram_scorer.cpp
  src/term_graph.cpp
  src/audio_conditioning.cpp
  src/seibunka_ranker.cpp
  third_party/oed/src/decision.cpp
  third_party/oed/src/labeling.cpp
  third_party/oed/src/store.cpp
)
set_target_properties(sherpa_embed_asr_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(sherpa_embed_asr SHARED $<TARGET_OBJECTS:sherpa_embed_asr_core>)
add_library(sherpa_embed_asr::sherpa_embed_asr ALIAS sherpa_embed_asr)
# link dependencies of the engine objects (the library and the dev tools)
set(SEA_LINK_DEPS "")

target_include_directories(sherpa_embed_asr
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_include_directories(sherpa_embed_asr_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/oed/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/audio_decoders"
)
# the vendored decoders (public domain / MIT-0) are compiled as they are, without our warnings
set_source_files_properties(src/audio_decoders_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_BUILD
  SHERPA_EMBED_ASR_VERSION_STRING="${PROJECT_VERSION}")

# Encrypted voiceprint store (docs/VOICEPRINT_ENCRYPTION.md): Windows uses CNG +
# DPAPI (bcrypt/crypt32, linked below); elsewhere OpenSSL libcrypto. Without it the library still
# builds, but refuses to save a voiceprint store unless voiceprint_encrypt=0.
if(NOT WIN32)
  find_package(OpenSSL COMPONENTS Crypto)
  if(OpenSSL_FOUND)
    target_link_libraries(sherpa_embed_asr_core PRIVATE OpenSSL::Crypto)
    list(APPEND SEA_LINK_DEPS OpenSSL::Crypto)
    target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_OPENSSL=1)
    message(STATUS "Voiceprint store encryption: OpenSSL ${OPENSSL_VERSION}")
  else()
    message(WARNING "Voiceprint store encryption: OFF (OpenSSL libcrypto not found); voiceprints cannot be saved")
  endif()
endif()
if(MSVC)
  set_source_files_properties(
    third_party/oed/src/decision.cpp
    third_party/oed/src/labeling.cpp
    third_party/oed/src/store.cpp
    PROPERTIES COMPILE_OPTIONS "/W3")
endif()

if(SHERPA_EMBED_ASR_HAS_SHERPA)
  target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_SHERPA=1)
  # Token log-probs (short low-confidence filter) exist only in newer C APIs.
  include(CheckStructHasMember)
  set(CMAKE_REQUIRED_INCLUDES "${_sherpa_inc}")
  check_struct_has_member("SherpaOnnxOfflineRecognizerResult" ys_log_probs
    "sherpa-onnx/c-api/c-api.h" SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS LANGUAGE CXX)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
    target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS=1)
  endif()
  target_include_directories(sherpa_embed_asr_core PRIVATE "${_sherpa_inc}")
  list(APPEND SEA_LINK_DEPS ${SHERPA_ONNX_C_API_LIB})
else()
  target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_SHERPA=0)
endif()

# Phase 21 P2: CAM++ trunk/head (same ORT .so as sherpa; knf fbank).
set(SHERPA_EMBED_ASR_HAS_TRUNK 0)
if(SHERPA_EMBED_ASR_WITH_TRUNK AND SHERPA_EMBED_ASR_HAS_SHERPA)
  set(_ort_lib_dirs "")
  if(SHERPA_ONNX_ROOT)
    list(APPEND _ort_lib_dirs "${SHERPA_ONNX_ROOT}/lib")
    # Windows installs keep the import lib beside the DLL in bin/.
    if(WIN32 AND EXISTS "${SHERPA_ONNX_ROOT}/bin")
      list(APPEND _ort_lib_dirs "${SHERPA_ONNX_ROOT}/bin")
    endif()
  endif()
  get_filename_component(_sherpa_lib_parent "${SHERPA_ONNX_C_API_LIB}" DIRECTORY)
  list(APPEND _ort_lib_dirs "${_sherpa_lib_parent}")
  find_library(SHERPA_EMBED_ASR_ONNXRUNTIME_LIB
    NAMES onnxruntime libonnxruntime
    PATHS ${_ort_lib_dirs}
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH)
  if(WIN32)
    set(SHERPA_EMBED_ASR_ONNXRUNTIME_LIB "") # taken from the loaded DLL (src/sherpa_runtime.cpp)
  endif()
  if((WIN32 OR SHERPA_EMBED_ASR_ONNXRUNTIME_LIB) AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ort_c_api/include/onnxruntime_c_api.h")
    include(FetchContent)
    set(KALDI_NATIVE_FBANK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(KALDI_NATIVE_FBANK_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
    set(_saved_build_shared_libs ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_Declare(kaldi_native_fbank
      GIT_REPOSITORY https://github.com/csukuangfj/kaldi-native-fbank.git
      GIT_TAG v1.23.0
      GIT_SHALLOW TRUE)
    FetchContent_GetProperties(kaldi_native_fbank)
    if(NOT kaldi_native_fbank_POPULATED)
      FetchContent_Populate(kaldi_native_fbank)
      add_subdirectory(${kaldi_native_fbank_SOURCE_DIR} ${kaldi_native_fbank_BINARY_DIR}
                       EXCLUDE_FROM_ALL)
    endif()
    set(BUILD_SHARED_LIBS ${_saved_build_shared_libs})
    # kissfft (part of kaldi-native-fbank): src/fbank.cpp calls it too, by the names it is built with
    target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_TRUNK=1
      $<TARGET_PROPERTY:kissfft,INTERFACE_COMPILE_DEFINITIONS>)
    # SYSTEM: third-party headers, their warnings are not ours
    target_include_directories(sherpa_embed_asr_core SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ort_c_api/include"
      "${kaldi_native_fbank_SOURCE_DIR}"
      $<TARGET_PROPERTY:kissfft,INTERFACE_INCLUDE_DIRECTORIES>)
    list(APPEND SEA_LINK_DEPS kaldi-native-fbank-core ${SHERPA_EMBED_ASR_ONNXRUNTIME_LIB})
    set(SHERPA_EMBED_ASR_HAS_TRUNK 1)
    message(STATUS "CAM++ trunk embedder: ON ${SHERPA_EMBED_ASR_ONNXRUNTIME_LIB}")
  else()
    message(STATUS "CAM++ trunk embedder: OFF (need onnxruntime next to sherpa + vendored headers)")
  endif()
endif()
if(NOT SHERPA_EMBED_ASR_HAS_TRUNK)
  target_compile_definitions(sherpa_embed_asr_core PRIVATE SHERPA_EMBED_ASR_HAS_TRUNK=0)
endif()

if(MSVC)
  target_compile_options(sherpa_embed_asr_core PRIVATE /W4 /utf-8)
  if(TARGET asr_demo_file)
    # asr_demo_file added below; utf-8 applied after target exists
  endif()
else()
  target_compile_options(sherpa_embed_asr_core PRIVATE -Wall -Wextra -Wpedantic)
  # Segmentation / embedding loops are hot: optimise even in default builds.
  target_compile_options(sherpa_embed_asr_core PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()
target_link_libraries(sherpa_embed_asr PRIVATE ${SEA_LINK_DEPS})
if(UNIX AND NOT APPLE)
  # Export the C ABI only (asr_*, cmake/sherpa_embed_asr.map), as the Windows
  # DLL does: internal C++ symbols hidden and unused sections dropped — a
  # smaller library that loads faster. The dev tools link the objects.
  set_target_properties(sherpa_embed_asr_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_compile_options(sherpa_embed_asr_core PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(sherpa_embed_asr PRIVATE
    -Wl,--gc-sections -Wl,--exclude-libs,ALL
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/sherpa_embed_asr.map)
  set_property(TARGET sherpa_embed_asr APPEND PROPERTY LINK_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/sherpa_embed_asr.map)
endif()

# The canceller's and the resampler's AVX2 loops give the portable ones' bits: a compiler whose
# baseline has FMA must not fuse the products and sums of either.
if(NOT MSVC)
  set_source_files_properties(src/crosstalk.cpp src/input_resampler.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# Model-free C++ unit tests (smoke CI; ctest).
# Internal functions are not exported from the DLL: compile them in.
add_executable(sherpa_embed_asr_unit_tests tests/cpp/unit_tests.cpp src/asr_model.cpp src/term_learner.cpp src/punct_tidy.cpp src/homophone.cpp src/crosstalk.cpp src/input_resampler.cpp src/own_voice.cpp src/seibunka.cpp src/ngram_scorer.cpp src/term_graph.cpp src/audio_conditioning.cpp src/seibunka_ranker.cpp src/finalize_split.cpp src/finalize_queue.cpp src/stream_cuts.cpp src/correction_text.cpp src/textpost.cpp src/turns.cpp src/punct_loglinear.cpp
  src/secure_store.cpp src/voiceprint_db.cpp src/speaker_model_id.cpp src/secure_blob.cpp src/file_io.cpp src/user_dir.cpp src/aux_iva.cpp src/fft.cpp src/archive.cpp src/settings_apply.cpp src/session_audio.cpp src/speaker_book.cpp src/transcript.cpp third_party/oed/src/store.cpp
  src/segmentation.cpp src/config.cpp src/campplus_trunk.cpp src/diarization.cpp src/diarization_relabel.cpp src/diarization_recluster.cpp src/diarization_segment.cpp src/diarization_state.cpp src/diarization_turncut.cpp src/sherpa_runtime.cpp src/swoosh_fusion.cpp src/transducer.cpp)
target_include_directories(sherpa_embed_asr_unit_tests PRIVATE src include third_party/oed/include "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(OpenSSL_FOUND)
  target_link_libraries(sherpa_embed_asr_unit_tests PRIVATE OpenSSL::Crypto)
  target_compile_definitions(sherpa_embed_asr_unit_tests PRIVATE SHERPA_EMBED_ASR_HAS_OPENSSL=1)
elseif(WIN32)
  target_link_libraries(sherpa_embed_asr_unit_tests PRIVATE bcrypt crypt32)
endif()
enable_testing()
add_test(NAME unit_tests COMMAND sherpa_embed_asr_unit_tests)
# Damaged files into every parser of a host's file (nightly: under ASan / UBSan).
add_executable(sherpa_embed_asr_mutation_tests tests/cpp/mutation_tests.cpp)
target_include_directories(sherpa_embed_asr_mutation_tests PRIVATE src include third_party/oed/include "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(sherpa_embed_asr_mutation_tests PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
target_compile_definitions(sherpa_embed_asr_mutation_tests PRIVATE SHERPA_EMBED_ASR_BUILD)
if(WIN32)
  target_link_libraries(sherpa_embed_asr_mutation_tests PRIVATE bcrypt crypt32 mfplat mfreadwrite mfuuid ole32 version delayimp)
endif()
add_test(NAME mutation_tests COMMAND sherpa_embed_asr_mutation_tests)
# The engine loads the full and the pruned kana-kanji table identically (pack_distro, docs/DOWNSIZING.md §6).
add_executable(kana_kanji_check apps/kana_kanji_check.cpp src/seibunka.cpp src/ngram_scorer.cpp src/term_graph.cpp
  src/seibunka_ranker.cpp src/textpost.cpp src/punct_loglinear.cpp src/file_io.cpp)
target_include_directories(kana_kanji_check PRIVATE src include "${CMAKE_CURRENT_BINARY_DIR}/generated")
# Punctuate saved finals as the engine does (scripts/eval_punct_replay.py, docs/POSTPROCESS.md).
add_executable(punct_replay apps/punct_replay.cpp src/punct_tidy.cpp src/turns.cpp src/punct_loglinear.cpp src/textpost.cpp src/seibunka.cpp
  src/ngram_scorer.cpp src/term_graph.cpp src/seibunka_ranker.cpp src/file_io.cpp)
target_include_directories(punct_replay PRIVATE src include "${CMAKE_CURRENT_BINARY_DIR}/generated")

if(SHERPA_EMBED_ASR_BUILD_APPS)
  add_executable(asr_demo_file apps/asr_demo_file.cpp)
  target_link_libraries(asr_demo_file PRIVATE sherpa_embed_asr)
  add_executable(asr_events_jsonl apps/asr_events_jsonl.cpp)
  target_link_libraries(asr_events_jsonl PRIVATE sherpa_embed_asr)
  add_executable(asr_bundle_check apps/asr_bundle_check.cpp)
  target_link_libraries(asr_bundle_check PRIVATE sherpa_embed_asr)
  add_executable(asr_optimize_model apps/asr_optimize_model.cpp)
  target_link_libraries(asr_optimize_model PRIVATE sherpa_embed_asr)
  # Dev tool (not installed): train / apply the punctuation model.
  # The library exports the C ABI only (ASR_API); these tools call C++
  # internals, so they link the engine objects (Unix-only).
  if(NOT WIN32)
    add_executable(punct_loglinear_tool apps/punct_loglinear_tool.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
    target_link_libraries(punct_loglinear_tool PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
    # Dev tool: C++ text stages on stdin for python/tests/test_native_text_parity.py.
    add_executable(asr_parity_tool apps/asr_parity_tool.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
    target_link_libraries(asr_parity_tool PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
    add_executable(embed_cache_smoke apps/embed_cache_smoke.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
    target_link_libraries(embed_cache_smoke PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
    add_executable(campplus_trunk_smoke apps/campplus_trunk_smoke.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
    target_link_libraries(campplus_trunk_smoke PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
    if(SHERPA_EMBED_ASR_HAS_TRUNK)
      target_include_directories(campplus_trunk_smoke PRIVATE src)
      target_include_directories(campplus_trunk_smoke SYSTEM PRIVATE "${kaldi_native_fbank_SOURCE_DIR}")
      target_compile_definitions(campplus_trunk_smoke PRIVATE SHERPA_EMBED_ASR_HAS_TRUNK=1)
      add_test(NAME fbank COMMAND campplus_trunk_smoke --fbank)
    endif()
    if(SHERPA_EMBED_ASR_HAS_SHERPA)
      add_executable(asr_native_check apps/asr_native_check.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
      target_include_directories(asr_native_check PRIVATE src "${_sherpa_inc}")
      target_compile_definitions(asr_native_check PRIVATE SHERPA_EMBED_ASR_HAS_SHERPA=1)
      target_link_libraries(asr_native_check PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
    endif()
    add_executable(seg_skip_smoke apps/seg_skip_smoke.cpp $<TARGET_OBJECTS:sherpa_embed_asr_core>)
    target_link_libraries(seg_skip_smoke PRIVATE sherpa_embed_asr_core ${SEA_LINK_DEPS} ${CMAKE_DL_LIBS})
  endif()
  if(MSVC)
    target_compile_options(asr_demo_file PRIVATE /utf-8)
  endif()
endif()

# Self-contained distribution: the library finds its bundled sherpa-onnx /
# onnxruntime next to itself; apps find the library in ../lib.
set_target_properties(sherpa_embed_asr PROPERTIES INSTALL_RPATH "$ORIGIN")
if(TARGET asr_events_jsonl)
  set_target_properties(asr_demo_file asr_events_jsonl asr_bundle_check asr_optimize_model
                        PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS asr_demo_file asr_events_jsonl asr_bundle_check asr_optimize_model RUNTIME DESTINATION bin)
endif()
if(WIN32)
  target_link_libraries(sherpa_embed_asr PRIVATE bcrypt crypt32)  # bcrypt/crypt32: encrypted voiceprint store (CNG AES-GCM + DPAPI)
  # Media Foundation: M4A / AAC / WMA file input (asr_audio_decode_file)
  target_link_libraries(sherpa_embed_asr PRIVATE mfplat mfreadwrite mfuuid ole32 version)
  if(MSVC)
    # Windows N / Server have no Media Foundation: only such a file fails there (audio_decode.cpp
    # looks for the DLLs first), not the whole library.
    target_link_libraries(sherpa_embed_asr PRIVATE delayimp)
    target_link_options(sherpa_embed_asr PRIVATE /DELAYLOAD:mfplat.dll /DELAYLOAD:mfreadwrite.dll)
    if(SHERPA_EMBED_ASR_HAS_SHERPA)
      # the one next to this library, not what PATH / System32 has (src/sherpa_runtime.hpp)
      target_link_options(sherpa_embed_asr PRIVATE /DELAYLOAD:sherpa-onnx-c-api.dll)
    endif()
  endif()
  if(MINGW)
    # Append after objects so -Bstatic wins over the earlier -Bdynamic from
    # toolchain INIT flags; avoids a runtime dep on libwinpthread-1.dll.
    target_link_libraries(sherpa_embed_asr PRIVATE
      -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
  endif()
elseif(UNIX)
  target_link_libraries(sherpa_embed_asr PRIVATE ${CMAKE_DL_LIBS})
endif()


install(TARGETS sherpa_embed_asr EXPORT sherpa_embed_asrTargets
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  INCLUDES DESTINATION include)
set_target_properties(sherpa_embed_asr PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
if(WIN32)
  # Match C# P/Invoke name sherpa_embed_asr.dll (MinGW would otherwise emit
  # libsherpa_embed_asr.dll).
  set_target_properties(sherpa_embed_asr PROPERTIES PREFIX "" OUTPUT_NAME
                        "sherpa_embed_asr")
endif()

# CMake package + pkg-config (Phase 19): find_package(sherpa_embed_asr) or
# `pkg-config --cflags --libs sherpa-embed-asr` against the unpacked bundle.
include(CMakePackageConfigHelpers)
if(WIN32)
  set(ASR_RUNTIME_DIR bin)
else()
  set(ASR_RUNTIME_DIR lib)
endif()
install(EXPORT sherpa_embed_asrTargets NAMESPACE sherpa_embed_asr::
        DESTINATION lib/cmake/sherpa_embed_asr)
configure_package_config_file(cmake/sherpa_embed_asrConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/sherpa_embed_asrConfig.cmake"
  INSTALL_DESTINATION lib/cmake/sherpa_embed_asr)
# The C ABI only grows (functions added, AsrEvent fields appended): a host
# built for 0.14 runs on 0.16, so any newer version satisfies the request.
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/sherpa_embed_asrConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY AnyNewerVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sherpa_embed_asrConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/sherpa_embed_asrConfigVersion.cmake"
        DESTINATION lib/cmake/sherpa_embed_asr)
configure_file(cmake/sherpa-embed-asr.pc.in "${CMAKE_CURRENT_BINARY_DIR}/sherpa-embed-asr.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sherpa-embed-asr.pc" DESTINATION lib/pkgconfig)
install(DIRECTORY examples/ DESTINATION examples)
# Bundle the sherpa-onnx C API runtime (and its onnxruntime) beside us.
# Official win-x64-shared keeps DLLs in lib/; some local installs put import
# libs in lib/ and DLLs in bin/.
if(SHERPA_EMBED_ASR_HAS_SHERPA)
  get_filename_component(_sherpa_rt_dir "${SHERPA_ONNX_C_API_LIB}" DIRECTORY)
  set(_sherpa_rt_dirs "${_sherpa_rt_dir}")
  if(WIN32 AND EXISTS "${SHERPA_ONNX_ROOT}/bin")
    list(APPEND _sherpa_rt_dirs "${SHERPA_ONNX_ROOT}/bin")
  endif()
  set(_sherpa_rt "")
  foreach(_d IN LISTS _sherpa_rt_dirs)
    file(GLOB _sherpa_rt_chunk
      "${_d}/sherpa-onnx-c-api.dll" "${_d}/libsherpa-onnx-c-api.dll"
      "${_d}/sherpa-onnx-c-api.so" "${_d}/libsherpa-onnx-c-api.so"
      "${_d}/sherpa-onnx-c-api.dylib" "${_d}/libsherpa-onnx-c-api.dylib"
      "${_d}/onnxruntime.dll" "${_d}/libonnxruntime.so*"
      "${_d}/libonnxruntime.dylib" "${_d}/onnxruntime_providers_shared.dll")
    list(APPEND _sherpa_rt ${_sherpa_rt_chunk})
  endforeach()
  list(REMOVE_DUPLICATES _sherpa_rt)
  if(_sherpa_rt)
    if(WIN32)
      install(FILES ${_sherpa_rt} DESTINATION bin)
    else()
      install(FILES ${_sherpa_rt} DESTINATION lib)
    endif()
  endif()
endif()
# The public surface is the C ABI only: the C++ headers in include/ are the
# engine's own (their symbols are not exported; docs/DISTRIBUTION.md).
install(FILES include/sherpa_embed_asr/asr_c_api.h DESTINATION include/sherpa_embed_asr)
# configs/ and models/ are staged by scripts/pack_distro.sh (bundle root).

# Windows DX note: produce sherpa_embed_asr.dll + asr_c_api.h for C# P/Invoke.
