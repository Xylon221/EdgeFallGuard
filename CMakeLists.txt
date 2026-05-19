cmake_minimum_required(VERSION 3.14)
project(EdgeFallGuard CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED
    libavcodec
    libavformat
    libavutil
    libswscale
)

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/3rdparty/librknn_api/include)
include_directories(${FFMPEG_INCLUDE_DIRS})

link_directories(${PROJECT_SOURCE_DIR}/3rdparty/librknn_api/aarch64)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type: Debug or Release" FORCE)
endif()
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -Wall -Wextra -pthread")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -pthread")

add_executable(edge_fall_guard
    src/main.cpp
    src/camera_capture.cpp
    src/rknn_detector.cpp
    src/fall_analyzer.cpp
)

target_link_libraries(edge_fall_guard
    ${OpenCV_LIBS}
    ${FFMPEG_LIBRARIES}
    rknnrt
    dl
)

add_executable(inspect_model tools/inspect_model.cpp)
target_link_libraries(inspect_model rknnrt dl)

add_executable(test_detect tools/test_detect.cpp src/rknn_detector.cpp)
target_link_libraries(test_detect ${OpenCV_LIBS} rknnrt dl)
target_include_directories(test_detect PRIVATE include
    ${PROJECT_SOURCE_DIR}/3rdparty/librknn_api/include)

add_executable(camera_test tools/camera_test.cpp src/rknn_detector.cpp src/fall_analyzer.cpp)
target_link_libraries(camera_test ${OpenCV_LIBS} rknnrt dl)
target_include_directories(camera_test PRIVATE include
    ${PROJECT_SOURCE_DIR}/3rdparty/librknn_api/include)

add_executable(capture_video tools/capture_video.cpp src/rknn_detector.cpp src/fall_analyzer.cpp)
target_link_libraries(capture_video ${OpenCV_LIBS} rknnrt dl)
target_include_directories(capture_video PRIVATE include
    ${PROJECT_SOURCE_DIR}/3rdparty/librknn_api/include)

install(TARGETS edge_fall_guard DESTINATION bin)

option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
    add_subdirectory(tests)
endif()
