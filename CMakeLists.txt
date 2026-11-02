cmake_minimum_required(VERSION 3.16)
project(asr_sherpa_lfm VERSION 0.13.0 LANGUAGES CXX)

# Prefer g++ on mixed clang/g++ hosts (e.g. some cloud images).
# Override with -DCMAKE_CXX_COMPILER=...
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ASR_SHERPA_LFM_BUILD_APPS "Build demo apps" ON)
option(ASR_SHERPA_LFM_FETCH_SHERPA "Fetch sherpa-onnx via FetchContent" OFF)

# Locate sherpa-onnx C API (preferred: SHERPA_ONNX_ROOT or find_package).
set(ASR_SHERPA_LFM_HAS_SHERPA 0)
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
    set(ASR_SHERPA_LFM_HAS_SHERPA 1)
    message(STATUS "sherpa-onnx found at ${SHERPA_ONNX_ROOT}")
  endif()
endif()

if(NOT ASR_SHERPA_LFM_HAS_SHERPA)
  find_path(SHERPA_ONNX_INCLUDE_DIR sherpa-onnx/c-api/c-api.h)
  find_library(SHERPA_ONNX_C_API_LIB NAMES sherpa-onnx-c-api sherpa_onnx_c_api)
  if(SHERPA_ONNX_INCLUDE_DIR AND SHERPA_ONNX_C_API_LIB)
    set(ASR_SHERPA_LFM_HAS_SHERPA 1)
    set(_sherpa_inc "${SHERPA_ONNX_INCLUDE_DIR}")
    message(STATUS "sherpa-onnx via find_*: ${SHERPA_ONNX_C_API_LIB}")
  endif()
endif()

if(NOT ASR_SHERPA_LFM_HAS_SHERPA)
  message(WARNING
    "sherpa-onnx C API not found. Building ABI shell without ASR runtime. "
    "Set SHERPA_ONNX_ROOT or install sherpa-onnx. Python harness still works.")
endif()

add_library(asr_sherpa_lfm SHARED
  src/engine.cpp
  src/diarization.cpp
  src/segmentation.cpp
  src/turns.cpp
  src/textpost.cpp
  src/punct_loglinear.cpp
  src/transcript.cpp
  src/install_root.cpp
  src/polish.cpp
)
add_library(asr_sherpa_lfm::asr_sherpa_lfm ALIAS asr_sherpa_lfm)

target_include_directories(asr_sherpa_lfm
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_BUILD
  ASR_SHERPA_LFM_VERSION_STRING="${PROJECT_VERSION}-phase19")

if(ASR_SHERPA_LFM_HAS_SHERPA)
  target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_HAS_SHERPA=1)
  # Token log-probs (short low-confidence filter) exist only in newer C APIs.
  include(CheckStructHasMember)
  set(CMAKE_REQUIRED_INCLUDES "${_sherpa_inc}")
  check_struct_has_member("SherpaOnnxOfflineRecognizerResult" ys_log_probs
    "sherpa-onnx/c-api/c-api.h" ASR_SHERPA_LFM_HAS_YS_LOG_PROBS LANGUAGE CXX)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(ASR_SHERPA_LFM_HAS_YS_LOG_PROBS)
    target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_HAS_YS_LOG_PROBS=1)
  endif()
  target_include_directories(asr_sherpa_lfm PRIVATE "${_sherpa_inc}")
  target_link_libraries(asr_sherpa_lfm PRIVATE ${SHERPA_ONNX_C_API_LIB})
else()
  target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_HAS_SHERPA=0)
endif()

if(MSVC)
  target_compile_options(asr_sherpa_lfm PRIVATE /W4 /utf-8)
  if(TARGET asr_demo_file)
    # asr_demo_file added below; utf-8 applied after target exists
  endif()
else()
  target_compile_options(asr_sherpa_lfm PRIVATE -Wall -Wextra -Wpedantic)
  # Segmentation / embedding loops are hot: optimise even in default builds.
  target_compile_options(asr_sherpa_lfm PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()

if(ASR_SHERPA_LFM_BUILD_APPS)
  add_executable(asr_demo_file apps/asr_demo_file.cpp)
  target_link_libraries(asr_demo_file PRIVATE asr_sherpa_lfm)
  add_executable(asr_events_jsonl apps/asr_events_jsonl.cpp)
  target_link_libraries(asr_events_jsonl PRIVATE asr_sherpa_lfm)
  add_executable(asr_bundle_check apps/asr_bundle_check.cpp)
  target_link_libraries(asr_bundle_check PRIVATE asr_sherpa_lfm)
  # Dev tool (not installed): train / apply the punctuation model.
  # Windows DLLs only export the C ABI (ASR_API); C++ LogLinearPunct
  # symbols are not visible to a separate EXE — keep this tool Unix-only.
  if(NOT WIN32)
    add_executable(punct_loglinear_tool apps/punct_loglinear_tool.cpp)
    target_link_libraries(punct_loglinear_tool PRIVATE asr_sherpa_lfm)
  endif()
  if(MSVC)
    target_compile_options(asr_demo_file PRIVATE /utf-8)
  endif()
endif()

# Self-contained distribution: the library finds its bundled sherpa-onnx /
# onnxruntime next to itself; apps find the library in ../lib.
set_target_properties(asr_sherpa_lfm PROPERTIES INSTALL_RPATH "$ORIGIN")
if(TARGET asr_events_jsonl)
  set_target_properties(asr_demo_file asr_events_jsonl asr_bundle_check
                        PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS asr_demo_file asr_events_jsonl asr_bundle_check RUNTIME DESTINATION bin)
endif()
if(WIN32)
  # MinGW ignores MSVC `#pragma comment(lib, ...)`; link WinHTTP / Winsock
  # explicitly for polish.cpp (llama-server HTTP client).
  target_link_libraries(asr_sherpa_lfm PRIVATE winhttp ws2_32)
  if(MINGW)
    # Append after objects so -Bstatic wins over the earlier -Bdynamic from
    # toolchain INIT flags; avoids a runtime dep on libwinpthread-1.dll.
    target_link_libraries(asr_sherpa_lfm PRIVATE
      -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
  endif()
elseif(UNIX)
  target_link_libraries(asr_sherpa_lfm PRIVATE ${CMAKE_DL_LIBS})
endif()

install(TARGETS asr_sherpa_lfm EXPORT asr_sherpa_lfmTargets
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  INCLUDES DESTINATION include)
set_target_properties(asr_sherpa_lfm PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
if(WIN32)
  # Match C# P/Invoke name asr_sherpa_lfm.dll (MinGW would otherwise emit
  # libasr_sherpa_lfm.dll).
  set_target_properties(asr_sherpa_lfm PROPERTIES PREFIX "" OUTPUT_NAME
                        "asr_sherpa_lfm")
endif()

# CMake package + pkg-config (Phase 19): find_package(asr_sherpa_lfm) or
# `pkg-config --cflags --libs asr-sherpa-lfm` against the unpacked bundle.
include(CMakePackageConfigHelpers)
if(WIN32)
  set(ASR_RUNTIME_DIR bin)
else()
  set(ASR_RUNTIME_DIR lib)
endif()
install(EXPORT asr_sherpa_lfmTargets NAMESPACE asr_sherpa_lfm::
        DESTINATION lib/cmake/asr_sherpa_lfm)
configure_package_config_file(cmake/asr_sherpa_lfmConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/asr_sherpa_lfmConfig.cmake"
  INSTALL_DESTINATION lib/cmake/asr_sherpa_lfm)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/asr_sherpa_lfmConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/asr_sherpa_lfmConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/asr_sherpa_lfmConfigVersion.cmake"
        DESTINATION lib/cmake/asr_sherpa_lfm)
configure_file(cmake/asr-sherpa-lfm.pc.in "${CMAKE_CURRENT_BINARY_DIR}/asr-sherpa-lfm.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/asr-sherpa-lfm.pc" DESTINATION lib/pkgconfig)
install(DIRECTORY examples/ DESTINATION examples)
# Bundle the sherpa-onnx C API runtime (and its onnxruntime) beside us.
# Official win-x64-shared keeps DLLs in lib/; some local installs (e.g.
# install-openvino) put import libs in lib/ and DLLs in bin/.
if(ASR_SHERPA_LFM_HAS_SHERPA)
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
install(DIRECTORY include/asr_sherpa_lfm DESTINATION include)
# configs/ and models/ are staged by scripts/pack_distro.sh (bundle root).

# Windows DX note: produce asr_sherpa_lfm.dll + asr_c_api.h for C# P/Invoke.
