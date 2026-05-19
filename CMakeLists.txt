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

install(TARGETS edge_fall_guard DESTINATION bin)

option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
    add_subdirectory(tests)
endif()
