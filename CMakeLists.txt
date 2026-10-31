cmake_minimum_required(VERSION 3.16)
project(asr_sherpa_lfm VERSION 0.1.0 LANGUAGES CXX)

# Prefer g++ on mixed clang/g++ hosts (e.g. some cloud images).
# Override with -DCMAKE_CXX_COMPILER=...
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ASR_SHERPA_LFM_BUILD_APPS "Build demo apps" ON)
option(ASR_SHERPA_LFM_FETCH_SHERPA "Fetch sherpa-onnx via FetchContent" OFF)

# Locate sherpa-onnx C API (preferred: SHERPA_ONNX_ROOT or find_package).
set(ASR_SHERPA_LFM_HAS_SHERPA 0)
if(DEFINED ENV{SHERPA_ONNX_ROOT})
  set(SHERPA_ONNX_ROOT "$ENV{SHERPA_ONNX_ROOT}")
endif()

if(SHERPA_ONNX_ROOT)
  set(_sherpa_inc "${SHERPA_ONNX_ROOT}/include")
  set(_sherpa_lib_dir "${SHERPA_ONNX_ROOT}/lib")
  find_library(SHERPA_ONNX_C_API_LIB
    NAMES sherpa-onnx-c-api sherpa_onnx_c_api
    PATHS "${_sherpa_lib_dir}"
    NO_DEFAULT_PATH)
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
  src/polish.cpp
)
add_library(asr_sherpa_lfm::asr_sherpa_lfm ALIAS asr_sherpa_lfm)

target_include_directories(asr_sherpa_lfm
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_BUILD)

if(ASR_SHERPA_LFM_HAS_SHERPA)
  target_compile_definitions(asr_sherpa_lfm PRIVATE ASR_SHERPA_LFM_HAS_SHERPA=1)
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
  if(MSVC)
    target_compile_options(asr_demo_file PRIVATE /utf-8)
  endif()
endif()

install(TARGETS asr_sherpa_lfm
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib)
install(DIRECTORY include/asr_sherpa_lfm DESTINATION include)
install(DIRECTORY configs/ DESTINATION share/asr_sherpa_lfm/configs)

# Windows DX note: produce asr_sherpa_lfm.dll + asr_c_api.h for C# P/Invoke.
