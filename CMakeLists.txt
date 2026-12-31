cmake_minimum_required(VERSION 3.18)
project(rcdl LANGUAGES CXX VERSION 0.15.0)

# --- Guard: this project only builds on an aarch64 Rockchip board -------------
# The RKNPU2 runtime, RGA and MPP are aarch64 userspace libraries that talk to
# kernel drivers (/dev/rknpu, /dev/rga, /dev/mpp_service). Edit anywhere; build
# and test on the board (scripts/sync.sh + scripts/board_build.sh).
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  message(FATAL_ERROR
    "RCDL builds on an aarch64 Rockchip board (RK3588 / RK3576 / RK356x) only. "
    "Current arch: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)

option(RCDL_BUILD_PYTHON "Build the nanobind Python module" ON)
option(RCDL_BUILD_EXAMPLES "Build example executables" ON)
option(RCDL_BUILD_CLI "Build (and install) the rcdl-cli program for language models" ON)
option(RCDL_INSTALL "Generate install + find_package(rcdl) export rules" ON)
option(RCDL_WITH_RGA "Use the RGA 2-D engine for preprocessing when available" ON)
option(RCDL_WITH_MPP "Use MPP (VPU) for video/JPEG codecs when available" ON)
option(RCDL_WITH_FFMPEG "Read and write containers and network streams through FFmpeg's libavformat when available" ON)
option(RCDL_NPU_ONLY
  "Build only the open NPU backend (rcdl_npu) and its probes: no librknnrt, RGA, MPP or Python" OFF)

# --- open NPU backend --------------------------------------------------------
# Drives the NPU through the rknpu DRM driver directly; needs nothing but libc.
add_library(rcdl_npu STATIC
  src/npu/device.cc
  src/npu/conv.cc
  src/npu/const_pool.cc
  src/npu/pool.cc
  src/npu/program.cc
  src/npu/eltwise.cc
  src/npu/network.cc
  src/npu/cpu_ops.cc
  src/npu/cpu_check.cc
  src/npu/cpu_index.cc
  src/npu/model.cc)
add_library(rcdl::npu ALIAS rcdl_npu)
target_include_directories(rcdl_npu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/npu")
set_target_properties(rcdl_npu PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(rcdl_npu PRIVATE -Wall -Wextra)
find_package(Threads REQUIRED)  # the CPU kernels' worker threads
target_link_libraries(rcdl_npu PUBLIC Threads::Threads)
if(RCDL_BUILD_EXAMPLES)
  add_executable(npu_conv_probe examples/npu_conv_probe.cc)
  target_link_libraries(npu_conv_probe PRIVATE rcdl_npu)
  add_executable(npu_rga_probe examples/npu_rga_probe.cc)
  target_link_libraries(npu_rga_probe PRIVATE rcdl_npu)
  add_executable(npu_layer_probe examples/npu_layer_probe.cc)
  target_link_libraries(npu_layer_probe PRIVATE rcdl_npu)
  add_executable(npu_classify examples/npu_classify.cc)
  target_link_libraries(npu_classify PRIVATE rcdl_npu)
  add_executable(npu_infer examples/npu_infer.cc)
  target_link_libraries(npu_infer PRIVATE rcdl_npu)
  add_executable(npu_run examples/npu_run.cc)
  target_link_libraries(npu_run PRIVATE rcdl_npu)
  add_executable(npu_f16_probe examples/npu_f16_probe.cc)
  target_link_libraries(npu_f16_probe PRIVATE rcdl_npu)
  add_executable(npu_linear_probe examples/npu_linear_probe.cc)
  target_link_libraries(npu_linear_probe PRIVATE rcdl_npu)
  add_executable(llm_decode_bench examples/llm_decode_bench.cc)
  target_link_libraries(llm_decode_bench PRIVATE rcdl_npu)
  add_executable(npu_ln_probe examples/npu_ln_probe.cc)
  target_link_libraries(npu_ln_probe PRIVATE rcdl_npu)
  add_executable(npu_softmax_probe examples/npu_softmax_probe.cc)
  target_link_libraries(npu_softmax_probe PRIVATE rcdl_npu)
  add_executable(npu_cvt_probe examples/npu_cvt_probe.cc)
  target_link_libraries(npu_cvt_probe PRIVATE rcdl_npu)
  add_executable(npu_dpu_raw examples/npu_dpu_raw.cc)
  target_link_libraries(npu_dpu_raw PRIVATE rcdl_npu)
endif()
if(RCDL_NPU_ONLY)
  message(STATUS "RCDL_NPU_ONLY: building the open NPU backend only")
  return()
endif()

# Rockchip's rknn_api.h, for the .rknn path only: librknnrt itself is loaded
# when the first .rknn model is opened. Without the header RCDL builds whole
# and runs .rnpu models (its own compiler's); an .rknn one is refused.
find_package(Rknn QUIET)
if(RKNN_INCLUDE_DIR)
  set(_rcdl_rknn_default ON)
else()
  set(_rcdl_rknn_default OFF)
endif()
option(RCDL_WITH_RKNN "The .rknn path through librknnrt (needs Rockchip's rknn_api.h at build time: scripts/fetch_sdk.sh)"
  ${_rcdl_rknn_default})
if(RCDL_WITH_RKNN AND NOT RKNN_INCLUDE_DIR)
  message(FATAL_ERROR "RCDL_WITH_RKNN needs rknn_api.h (scripts/fetch_sdk.sh, or RKNN_ROOT)")
endif()
message(STATUS "RCDL_WITH_RKNN: ${RCDL_WITH_RKNN}")
# librknnrt is loaded when an .rknn model first needs it (src/backend/rknn_dl.cc):
# nothing references its symbols, and --as-needed keeps it out of every
# target's dependencies, so RCDL loads, and runs .rnpu models, without it.
add_link_options("LINKER:--as-needed")
find_package(Threads REQUIRED)   # std::thread in the async pipelines
find_package(ZLIB)               # PNG images for the language models. Optional.
# OpenMP parallelizes the CPU preproc fallbacks. Optional.
find_package(OpenMP)
find_package(RockchipMedia QUIET)

# OpenCV (conda-forge libopencv in the board's `rcdl` env, or the image's
# libopencv-dev). Optional: code guards on RCDL_HAVE_OPENCV.
if(DEFINED ENV{CONDA_PREFIX})
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
find_package(OpenCV CONFIG QUIET)
if(OpenCV_FOUND)
  message(STATUS "OpenCV ${OpenCV_VERSION} found at ${OpenCV_DIR}")
else()
  message(STATUS "OpenCV not found — image helpers use hand-written fallbacks")
endif()

# FFmpeg, see below. (Here because the rpath depends on where it is.)
if(RCDL_WITH_FFMPEG)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    foreach(_env PREFIX BUILD_PREFIX CONDA_PREFIX)
      if(DEFINED ENV{${_env}} AND EXISTS "$ENV{${_env}}/lib/pkgconfig")
        set(ENV{PKG_CONFIG_PATH} "$ENV{${_env}}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
        break()
      endif()
    endforeach()
    pkg_check_modules(LIBAV QUIET IMPORTED_TARGET libavformat libavcodec libavutil)
  endif()
endif()

# Runtime rpath, searched in this order: where MPP, librga, OpenCV and FFmpeg were linked from
# (one from conda needs conda's libstdc++ too), and where librknnrt is, for its run-time load.
# On a board that last one is /usr/lib: before the others it would bring in the image's own MPP
# and librga. A system directory of the others is left out: the loader looks there anyway, and
# before the conda one it would bring in the image's libstdc++.
# (Not by CMake's list of implicit directories: conda's compiler has conda's lib in it.)
# The libraries get their install path at once (BUILD_WITH_INSTALL_RPATH): a path that CMake is to
# rewrite later ends with an empty entry, which the loader takes for the current directory.
set(_libs "")
foreach(_lib MPP RGA)
  if(${_lib}_FOUND)
    list(APPEND _libs "${${_lib}_LIBRARY}")
  endif()
endforeach()
if(OpenCV_FOUND)
  foreach(_lib ${OpenCV_LIBS})
    if(TARGET ${_lib})
      get_target_property(_lib ${_lib} LOCATION)
    endif()
    list(APPEND _libs "${_lib}")
  endforeach()
endif()
if(LIBAV_FOUND)
  list(APPEND _libs ${LIBAV_LINK_LIBRARIES})
endif()
set(RCDL_RPATH "")
foreach(_lib ${_libs})
  if(IS_ABSOLUTE "${_lib}")
    get_filename_component(_dir "${_lib}" DIRECTORY)
    foreach(_root "${CMAKE_SYSROOT}" "$ENV{CONDA_BUILD_SYSROOT}")  # nothing below it is there at run time
      string(FIND "${_dir}/" "${_root}/" _at)
      if(_root AND _at EQUAL 0)
        set(_dir "/usr/lib")
      endif()
    endforeach()
    if(NOT _dir MATCHES "^/(usr/)?lib(/|$)" AND NOT _dir MATCHES "/sysroot/")
      list(APPEND RCDL_RPATH "${_dir}")
    endif()
  endif()
endforeach()
list(REMOVE_DUPLICATES RCDL_RPATH)
foreach(_env PREFIX CONDA_PREFIX)  # conda's libraries need others from there
  if(DEFINED ENV{${_env}})
    get_filename_component(_conda "$ENV{${_env}}/lib" REALPATH)
    foreach(_dir ${RCDL_RPATH})
      get_filename_component(_real "${_dir}" REALPATH)
      if(_real STREQUAL _conda)
        link_directories("${_dir}")
        add_link_options("-Wl,--disable-new-dtags")
      endif()
    endforeach()
  endif()
endforeach()
if(RKNN_RUNTIME_LIB_DIR)
  list(APPEND RCDL_RPATH "${RKNN_RUNTIME_LIB_DIR}")
endif()
list(REMOVE_DUPLICATES RCDL_RPATH)

# --- core library ------------------------------------------------------------
add_library(rcdl SHARED
  src/core/status.cc
  src/core/dma_buf.cc
  src/core/rga_gate.cc
  src/backend/engine.cc
  src/backend/output_reader.cc
  src/preproc/image.cc
  src/preproc/rga.cc
  src/preproc/letterbox_cpu.cc
  src/preproc/letterbox.cc
  src/preproc/draw.cc
  src/tasks/detection.cc
  src/tasks/classification.cc
  src/tasks/embedding.cc
  src/tasks/pose.cc
  src/tasks/obb.cc
  src/tasks/instance_seg.cc
  src/tasks/segmentation.cc
  src/tasks/depth.cc
  src/tasks/ocr.cc
  src/tasks/face.cc
  src/tasks/features.cc
  src/tasks/superres.cc
  src/tasks/optical_flow.cc
  src/tasks/promptable_seg.cc
  src/tasks/wholebody.cc
  src/tasks/open_vocab.cc
  src/tasks/panoptic_drive.cc
  src/preproc/fbank.cc
  src/preproc/istft.cc
  src/tasks/float_io.cc
  src/tasks/vad.cc
  src/tasks/kws.cc
  src/tasks/asr.cc
  src/tasks/speaker.cc
  src/tasks/audio_tag.cc
  src/tasks/box_score.cc
  src/tasks/detr.cc
  src/tasks/grounding_dino.cc
  src/tasks/rtmo.cc
  src/tasks/kokoro.cc
  src/tasks/kokoro_frontend.cc
  src/tasks/stereo.cc
  src/tasks/video_tracker.cc
  src/tasks/command.cc
  src/tasks/vocoder.cc
  src/tasks/tts.cc
  src/media/mpp_common.cc
  src/media/video_frame.cc
  src/media/video_decoder.cc
  src/media/soft_decoder.cc
  src/media/video_encoder.cc
  src/media/jpeg_codec.cc
  src/media/media_io.cc
  src/tracks/byte_tracker.cc
  src/tracks/reid.cc
  src/tracks/track_history.cc
  src/tracks/counting.cc
  src/tracks/overlay.cc
  src/backend/engine_pool.cc
  src/pipeline/detection_pipeline.cc
  src/pipeline/async_detection_pipeline.cc
  src/pipeline/async_video_detection_pipeline.cc
  src/pipeline/tracking_pipeline.cc
  src/llm/weights.cc
  src/llm/vision.cc
  src/llm/vision_encoder.cc
  src/llm/image.cc
  src/llm/startlux.cc
  src/llm/jev.cc
  src/llm/unlimited_svg.cc
  src/llm/sage.cc
  src/llm/tokenizer.cc
  src/llm/chat_format.cc
  src/llm/qwen35.cc)
target_link_libraries(rcdl PRIVATE $<BUILD_INTERFACE:rcdl_npu>)  # Engine runs .rnpu models on the open backend
add_library(rcdl::rcdl ALIAS rcdl)
# The vision encoder's inputs are Python's to the bit: NumPy rounds after each multiplication; fused
# with the addition after it, some values of the position embedding end up a step of fp16 away.
set_source_files_properties(src/llm/vision_encoder.cc PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/include/rcdl/version.h" @ONLY)

target_include_directories(rcdl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(rcdl PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(ZLIB_FOUND)  # privately: RCDL's headers carry no zlib type
  target_link_libraries(rcdl PRIVATE ZLIB::ZLIB)
  target_compile_definitions(rcdl PRIVATE RCDL_HAVE_ZLIB=1)
  message(STATUS "PNG images for language models: enabled")
else()
  message(STATUS "PNG images for language models: disabled (zlib not found)")
endif()
if(RCDL_WITH_RKNN)
  target_sources(rcdl PRIVATE src/backend/rknn_session.cc src/backend/rknn_dl.cc src/backend/custom_ops.cc)
  target_include_directories(rcdl PRIVATE "${RKNN_INCLUDE_DIR}")
else()
  target_sources(rcdl PRIVATE src/backend/rknn_session_none.cc)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(rcdl PUBLIC OpenMP::OpenMP_CXX)
endif()

# --- RGA (2-D hardware preproc) ----------------------------------------------
set(RCDL_HAVE_RGA OFF)
if(RCDL_WITH_RGA AND RGA_FOUND)
  set(RCDL_HAVE_RGA ON)
  target_link_libraries(rcdl PUBLIC rockchip::rga)
  target_compile_definitions(rcdl PUBLIC RCDL_HAVE_RGA=1)
  message(STATUS "RGA hardware preproc: enabled")
else()
  message(STATUS "RGA hardware preproc: disabled (librga not found or RCDL_WITH_RGA=OFF)")
endif()

# --- MPP (VPU codecs) ---------------------------------------------------------
set(RCDL_HAVE_MPP OFF)
if(RCDL_WITH_MPP AND MPP_FOUND)
  set(RCDL_HAVE_MPP ON)
  target_link_libraries(rcdl PUBLIC rockchip::mpp)
  target_compile_definitions(rcdl PUBLIC RCDL_HAVE_MPP=1)
  message(STATUS "MPP video/JPEG codecs: enabled")
else()
  message(STATUS "MPP video/JPEG codecs: disabled (librockchip_mpp not found or RCDL_WITH_MPP=OFF)")
endif()

# --- FFmpeg (containers, network streams) ---------------------------------------
# libavformat demuxes and muxes; the pixels never pass through FFmpeg (MPP decodes and
# encodes). Linked privately: RCDL's headers carry no FFmpeg type. The conda environment's
# FFmpeg comes first, then the system's (libavformat-dev). Looked for above.
set(RCDL_HAVE_FFMPEG OFF)
if(RCDL_WITH_FFMPEG)
  if(LIBAV_FOUND)
    set(RCDL_HAVE_FFMPEG ON)
    target_link_libraries(rcdl PRIVATE PkgConfig::LIBAV)
    target_compile_definitions(rcdl PUBLIC RCDL_HAVE_FFMPEG=1)
    message(STATUS "FFmpeg containers / network streams: enabled (libavformat ${LIBAV_libavformat_VERSION})")
  endif()
endif()
if(NOT RCDL_HAVE_FFMPEG)
  message(STATUS "FFmpeg containers / network streams: disabled (libavformat not found or RCDL_WITH_FFMPEG=OFF)")
endif()

if(OpenCV_FOUND)
  target_link_libraries(rcdl PUBLIC ${OpenCV_LIBS})
  target_compile_definitions(rcdl PUBLIC RCDL_HAVE_OPENCV=1)
endif()
target_compile_options(rcdl PRIVATE -Wall -Wextra)
set_target_properties(rcdl PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${RCDL_RPATH}")

# In the build tree, prefer the library next to the program. The dependency
# prefix can already contain a different version of librcdl.
set(_rcdl_build_rpath "$ORIGIN" ${RCDL_RPATH})

# --- rcdl-cli: a converted language model from the shell, without Python -------
if(RCDL_BUILD_CLI)
  add_executable(rcdl-cli src/cli/rcdl_cli.cc)
  target_link_libraries(rcdl-cli PRIVATE rcdl::rcdl)
  target_compile_options(rcdl-cli PRIVATE -Wall -Wextra)
  set_target_properties(rcdl-cli PROPERTIES
    BUILD_RPATH "${_rcdl_build_rpath}" INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR};${RCDL_RPATH}")
endif()

# --- examples ----------------------------------------------------------------
if(RCDL_BUILD_EXAMPLES)
  function(rcdl_example name)
    add_executable(${name} examples/${name}.cc)
    target_link_libraries(${name} PRIVATE rcdl::rcdl)
    set_target_properties(${name} PROPERTIES
      BUILD_RPATH "${_rcdl_build_rpath}" INSTALL_RPATH "${RCDL_RPATH}")
  endfunction()
  # On a vendor kernel RGA is librga, not V4L2: the RGA -> NPU probe gets that
  # path (and dma-heap frames the NPU imports) in builds with RGA.
  if(RCDL_HAVE_RGA)
    target_link_libraries(npu_rga_probe PRIVATE rcdl::rcdl)
    set_target_properties(npu_rga_probe PROPERTIES
      BUILD_RPATH "${_rcdl_build_rpath}" INSTALL_RPATH "${RCDL_RPATH}")
  endif()
  rcdl_example(model_info)
  rcdl_example(llm_run)  # a converted language model: perplexity, greedy tokens, timing
  rcdl_example(npu_bench)
  rcdl_example(dma_buf_probe)
  rcdl_example(rga_probe)
  rcdl_example(rga_host_dst)  # RGA into host memory while the neighbouring bytes are written
  rcdl_example(rga_host_src)  # RGA from host memory against the same picture in a dma-buf
  rcdl_example(rga_fresh_dst)  # a new destination dma-buf for every RGA job, the last one freed
  if(RCDL_HAVE_RGA AND RCDL_HAVE_MPP)
    rcdl_example(rga_cpu_cache)  # the CPU and RGA one after the other on the same dma-buf
    target_link_libraries(rga_cpu_cache PRIVATE rcdl_npu ${CMAKE_DL_LIBS})
    rcdl_example(rga_failure)  # RGA made to fail: an error when it was asked for, the CPU with Auto
    target_link_libraries(rga_failure PRIVATE ${CMAKE_DL_LIBS})
  endif()
  rcdl_example(det_demo)
  rcdl_example(video_decode)
  rcdl_example(video_roundtrip)
  rcdl_example(jpeg_roundtrip)
  rcdl_example(video_det_demo)
  rcdl_example(stream_detect)  # a camera (RTSP ...) or a container file in, detections (and a recording) out
  rcdl_example(video_det_async)
  rcdl_example(async_bench)
  rcdl_example(cls_demo)
  rcdl_example(seg_demo)
  rcdl_example(depth_demo)
  rcdl_example(xfeat_demo)
  rcdl_example(sr_demo)
  rcdl_example(flow_demo)
  rcdl_example(sam_demo)
  rcdl_example(wholebody_demo)
  rcdl_example(yolop_demo)
  rcdl_example(async_check)
  # Voice assistant: wake word -> VAD -> recognition -> command -> spoken reply.
  rcdl_example(voice_assistant)
endif()

# --- python module -----------------------------------------------------------
if(RCDL_BUILD_PYTHON)
  find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nb_rc)
  if(NOT _nb_rc EQUAL 0)
    message(FATAL_ERROR "nanobind not found in this env: pip/conda install nanobind "
                        "(or configure with -DRCDL_BUILD_PYTHON=OFF)")
  endif()
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(rcdl_py src/python/rcdl_py.cc)
  target_link_libraries(rcdl_py PRIVATE rcdl::rcdl)
  set_target_properties(rcdl_py PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;${RCDL_RPATH}")

  if(DEFINED SKBUILD)
    install(TARGETS rcdl_py LIBRARY DESTINATION ".")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl_py.pyi")
      install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl_py.pyi" DESTINATION ".")
    endif()
  else()
    set(RCDL_SITE_DIR
      "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
    install(TARGETS rcdl_py LIBRARY DESTINATION "${RCDL_SITE_DIR}")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl_py.pyi")
      install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl_py.pyi" DESTINATION "${RCDL_SITE_DIR}")
    endif()
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl" DESTINATION "${RCDL_SITE_DIR}")
  endif()

  option(RCDL_BUILD_STUBS "Regenerate the rcdl_py.pyi type stub (imports the module)" OFF)
  if(RCDL_BUILD_STUBS)
    nanobind_add_stub(rcdl_py_stub
      MODULE rcdl_py
      OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/python/rcdl_py.pyi"
      PYTHON_PATH $<TARGET_FILE_DIR:rcdl_py>
      DEPENDS rcdl_py)
  endif()
endif()

# --- install / export: find_package(rcdl) for downstream consumers -----------
if(RCDL_INSTALL)
  include(CMakePackageConfigHelpers)

  install(TARGETS rcdl EXPORT rcdlTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  if(RCDL_BUILD_CLI)
    install(TARGETS rcdl-cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  endif()
  # include/rcdl/npu belongs to the experimental rcdl_npu, which is not installed.
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/rcdl"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    PATTERN "npu" EXCLUDE)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/rcdl/version.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/rcdl")

  set(_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/rcdl")
  install(EXPORT rcdlTargets NAMESPACE rcdl:: DESTINATION "${_cmake_dir}")

  set(RCDL_PACKAGE_OPTIONAL_DEPS "")
  if(RCDL_HAVE_RGA OR RCDL_HAVE_MPP)
    string(APPEND RCDL_PACKAGE_OPTIONAL_DEPS "find_dependency(RockchipMedia)\n")
  endif()
  if(OpenMP_CXX_FOUND)
    string(APPEND RCDL_PACKAGE_OPTIONAL_DEPS "find_dependency(OpenMP)\n")
  endif()
  if(OpenCV_FOUND)
    string(APPEND RCDL_PACKAGE_OPTIONAL_DEPS "find_dependency(OpenCV CONFIG)\n")
  endif()
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rcdlConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/rcdlConfig.cmake"
    INSTALL_DESTINATION "${_cmake_dir}")
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rcdlConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/rcdlConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/rcdlConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindRockchipMedia.cmake"
    DESTINATION "${_cmake_dir}")
endif()
