cmake_minimum_required(VERSION 3.16)
project(sherpa_embed_asr VERSION 0.19.0 LANGUAGES CXX)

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

add_library(sherpa_embed_asr SHARED
  src/engine.cpp
  src/engine_stream.cpp
  src/engine_channels.cpp
  src/engine_speakers.cpp
  src/engine_hotwords.cpp
  src/channel_speakers.cpp
  src/own_voice.cpp
  src/crosstalk.cpp
  src/engine_finalize.cpp
  src/finalize_split.cpp
  src/finalize_queue.cpp
  src/llm_worker.cpp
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
  src/speaker_book.cpp
  src/diarization_segment.cpp
  src/campplus_trunk.cpp
  src/voiceprint.cpp
  src/voiceprint_bundle.cpp
  src/secure_store.cpp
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
  src/polish.cpp
  src/settings_pack.cpp
  src/settings_pack_io.cpp
  src/engine_settings.cpp
  src/lfm_scorer.cpp
  src/seibunka.cpp
  src/ngram_scorer.cpp
  src/term_graph.cpp
  src/audio_conditioning.cpp
  src/seibunka_ranker.cpp
  third_party/oed/src/decision.cpp
  third_party/oed/src/labeling.cpp
  third_party/oed/src/store.cpp
)
add_library(sherpa_embed_asr::sherpa_embed_asr ALIAS sherpa_embed_asr)

target_include_directories(sherpa_embed_asr
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/oed/include"
)
target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_BUILD
  SHERPA_EMBED_ASR_VERSION_STRING="${PROJECT_VERSION}")

# Encrypted voiceprint store (docs/VOICEPRINT_ENCRYPTION.md): Windows uses CNG +
# DPAPI (bcrypt/crypt32, linked below); elsewhere OpenSSL libcrypto. Without it the library still
# builds, but refuses to save a voiceprint store unless voiceprint_encrypt=0.
if(NOT WIN32)
  find_package(OpenSSL COMPONENTS Crypto)
  if(OpenSSL_FOUND)
    target_link_libraries(sherpa_embed_asr PRIVATE OpenSSL::Crypto)
    target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_OPENSSL=1)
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
  target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_SHERPA=1)
  # Token log-probs (short low-confidence filter) exist only in newer C APIs.
  include(CheckStructHasMember)
  set(CMAKE_REQUIRED_INCLUDES "${_sherpa_inc}")
  check_struct_has_member("SherpaOnnxOfflineRecognizerResult" ys_log_probs
    "sherpa-onnx/c-api/c-api.h" SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS LANGUAGE CXX)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
    target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS=1)
  endif()
  target_include_directories(sherpa_embed_asr PRIVATE "${_sherpa_inc}")
  target_link_libraries(sherpa_embed_asr PRIVATE ${SHERPA_ONNX_C_API_LIB})
else()
  target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_SHERPA=0)
endif()

# Optional in-process LLM scoring (LFM / llm-jp via llama.cpp). Default OFF:
# the product path uses the character n-gram + LLM-Context (external LLM).
# Opt in with -DSHERPA_EMBED_ASR_WITH_LLAMA=ON and LLAMA_CPP_ROOT (include/llama.h
# + lib/libllama | llama.lib). pack_distro --with-llm / -WithLlm sets both.
option(SHERPA_EMBED_ASR_WITH_LLAMA
  "Link llama.cpp for optional in-process LLM correction scoring" OFF)
set(LLAMA_CPP_ROOT "" CACHE PATH "llama.cpp folder with include/llama.h and lib/")
if(SHERPA_EMBED_ASR_WITH_LLAMA)
  if(DEFINED ENV{LLAMA_CPP_ROOT} AND NOT "$ENV{LLAMA_CPP_ROOT}" STREQUAL "" AND NOT LLAMA_CPP_ROOT)
    set(LLAMA_CPP_ROOT "$ENV{LLAMA_CPP_ROOT}" CACHE PATH "" FORCE)
  endif()
endif()
set(SHERPA_EMBED_ASR_HAS_LLAMA 0)
if(SHERPA_EMBED_ASR_WITH_LLAMA AND LLAMA_CPP_ROOT AND EXISTS "${LLAMA_CPP_ROOT}/include/llama.h")
  find_library(_llama_lib NAMES llama libllama PATHS "${LLAMA_CPP_ROOT}/lib" NO_DEFAULT_PATH)
  if(_llama_lib)
    target_include_directories(sherpa_embed_asr PRIVATE "${LLAMA_CPP_ROOT}/include")
    target_link_libraries(sherpa_embed_asr PRIVATE "${_llama_lib}")
    if(UNIX)
      set_property(TARGET sherpa_embed_asr APPEND PROPERTY BUILD_RPATH "${LLAMA_CPP_ROOT}/lib")
      set_property(TARGET sherpa_embed_asr APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()
    set(SHERPA_EMBED_ASR_HAS_LLAMA 1)
  else()
    message(WARNING "SHERPA_EMBED_ASR_WITH_LLAMA=ON but llama library not found under ${LLAMA_CPP_ROOT}/lib")
  endif()
elseif(SHERPA_EMBED_ASR_WITH_LLAMA)
  message(WARNING "SHERPA_EMBED_ASR_WITH_LLAMA=ON but LLAMA_CPP_ROOT has no include/llama.h")
endif()
target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_LLAMA=${SHERPA_EMBED_ASR_HAS_LLAMA})
message(STATUS "sherpa_embed_asr: llama.cpp scoring = ${SHERPA_EMBED_ASR_HAS_LLAMA} (WITH_LLAMA=${SHERPA_EMBED_ASR_WITH_LLAMA})")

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
  if(SHERPA_EMBED_ASR_ONNXRUNTIME_LIB AND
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
    target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_TRUNK=1)
    target_include_directories(sherpa_embed_asr PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ort_c_api/include"
      "${kaldi_native_fbank_SOURCE_DIR}")
    target_link_libraries(sherpa_embed_asr PRIVATE
      kaldi-native-fbank-core
      ${SHERPA_EMBED_ASR_ONNXRUNTIME_LIB})
    set(SHERPA_EMBED_ASR_HAS_TRUNK 1)
    message(STATUS "CAM++ trunk embedder: ON (ORT ${SHERPA_EMBED_ASR_ONNXRUNTIME_LIB})")
  else()
    message(STATUS "CAM++ trunk embedder: OFF (need onnxruntime next to sherpa + vendored headers)")
  endif()
endif()
if(NOT SHERPA_EMBED_ASR_HAS_TRUNK)
  target_compile_definitions(sherpa_embed_asr PRIVATE SHERPA_EMBED_ASR_HAS_TRUNK=0)
endif()

if(MSVC)
  target_compile_options(sherpa_embed_asr PRIVATE /W4 /utf-8)
  if(TARGET asr_demo_file)
    # asr_demo_file added below; utf-8 applied after target exists
  endif()
else()
  target_compile_options(sherpa_embed_asr PRIVATE -Wall -Wextra -Wpedantic)
  # Segmentation / embedding loops are hot: optimise even in default builds.
  target_compile_options(sherpa_embed_asr PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()

# Model-free C++ unit tests (smoke CI; ctest).
# Internal functions are not exported from the DLL: compile them in.
add_executable(sherpa_embed_asr_unit_tests tests/cpp/unit_tests.cpp src/term_learner.cpp src/punct_tidy.cpp src/homophone.cpp src/crosstalk.cpp src/own_voice.cpp src/seibunka.cpp src/ngram_scorer.cpp src/term_graph.cpp src/audio_conditioning.cpp src/seibunka_ranker.cpp src/lfm_scorer.cpp src/finalize_split.cpp src/finalize_queue.cpp src/stream_cuts.cpp src/correction_text.cpp src/textpost.cpp src/turns.cpp src/punct_loglinear.cpp
  src/secure_store.cpp src/aux_iva.cpp src/fft.cpp src/settings_pack_io.cpp third_party/oed/src/store.cpp)
target_include_directories(sherpa_embed_asr_unit_tests PRIVATE src include third_party/oed/include "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(OpenSSL_FOUND)
  target_link_libraries(sherpa_embed_asr_unit_tests PRIVATE OpenSSL::Crypto)
  target_compile_definitions(sherpa_embed_asr_unit_tests PRIVATE SHERPA_EMBED_ASR_HAS_OPENSSL=1)
elseif(WIN32)
  target_link_libraries(sherpa_embed_asr_unit_tests PRIVATE bcrypt crypt32)
endif()
enable_testing()
add_test(NAME unit_tests COMMAND sherpa_embed_asr_unit_tests)
# The engine loads the full and the pruned kana-kanji table identically (pack_distro, docs/DOWNSIZING.md §6).
add_executable(kana_kanji_check apps/kana_kanji_check.cpp src/seibunka.cpp src/ngram_scorer.cpp src/term_graph.cpp
  src/seibunka_ranker.cpp src/lfm_scorer.cpp src/textpost.cpp src/punct_loglinear.cpp)
target_include_directories(kana_kanji_check PRIVATE src include "${CMAKE_CURRENT_BINARY_DIR}/generated")
# Punctuate saved finals as the engine does (scripts/eval_punct_replay.py, docs/POSTPROCESS.md).
add_executable(punct_replay apps/punct_replay.cpp src/punct_tidy.cpp src/turns.cpp src/punct_loglinear.cpp src/textpost.cpp src/seibunka.cpp
  src/ngram_scorer.cpp src/term_graph.cpp src/seibunka_ranker.cpp src/lfm_scorer.cpp)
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
  # Windows DLLs only export the C ABI (ASR_API); C++ LogLinearPunct
  # symbols are not visible to a separate EXE — keep this tool Unix-only.
  if(NOT WIN32)
    add_executable(punct_loglinear_tool apps/punct_loglinear_tool.cpp)
    target_link_libraries(punct_loglinear_tool PRIVATE sherpa_embed_asr)
    # Dev tool: C++ text stages on stdin for python/tests/test_native_text_parity.py.
    add_executable(asr_parity_tool apps/asr_parity_tool.cpp)
    target_link_libraries(asr_parity_tool PRIVATE sherpa_embed_asr)
    add_executable(embed_cache_smoke apps/embed_cache_smoke.cpp)
    target_link_libraries(embed_cache_smoke PRIVATE sherpa_embed_asr)
    add_executable(campplus_trunk_smoke apps/campplus_trunk_smoke.cpp)
    target_link_libraries(campplus_trunk_smoke PRIVATE sherpa_embed_asr)
    add_executable(seg_skip_smoke apps/seg_skip_smoke.cpp)
    target_link_libraries(seg_skip_smoke PRIVATE sherpa_embed_asr)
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
  # MinGW ignores MSVC `#pragma comment(lib, ...)`; link WinHTTP / Winsock
  # explicitly for polish.cpp (llama-server HTTP client).
  target_link_libraries(sherpa_embed_asr PRIVATE ws2_32 bcrypt crypt32)  # bcrypt/crypt32: encrypted voiceprint store (CNG AES-GCM + DPAPI)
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
# Official win-x64-shared keeps DLLs in lib/; some local installs (e.g.
# install-openvino) put import libs in lib/ and DLLs in bin/.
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
# llama.cpp runtime (正文化 / correction) next to the library. Symlinks are
# resolved and installed under their SONAME (pip / sdk trees link elsewhere).
if(SHERPA_EMBED_ASR_HAS_LLAMA)
  if(WIN32)
    file(GLOB _llama_rt "${LLAMA_CPP_ROOT}/bin/llama.dll" "${LLAMA_CPP_ROOT}/bin/ggml*.dll"
                        "${LLAMA_CPP_ROOT}/lib/llama.dll" "${LLAMA_CPP_ROOT}/lib/ggml*.dll")
    if(_llama_rt)
      install(FILES ${_llama_rt} DESTINATION bin)
    endif()
  else()
    foreach(_n llama ggml ggml-base ggml-cpu)
      file(GLOB _so "${LLAMA_CPP_ROOT}/lib/lib${_n}.so.[0-9]" "${LLAMA_CPP_ROOT}/lib/lib${_n}.[0-9].dylib")
      foreach(_f IN LISTS _so)
        get_filename_component(_real "${_f}" REALPATH)
        get_filename_component(_name "${_f}" NAME)
        install(FILES "${_real}" DESTINATION lib RENAME "${_name}")
      endforeach()
    endforeach()
  endif()
endif()
install(DIRECTORY include/sherpa_embed_asr DESTINATION include)
# configs/ and models/ are staged by scripts/pack_distro.sh (bundle root).

# Windows DX note: produce sherpa_embed_asr.dll + asr_c_api.h for C# P/Invoke.
