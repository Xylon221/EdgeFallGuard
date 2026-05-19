cmake_minimum_required(VERSION 3.14)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
)
FetchContent_MakeAvailable(googletest)

include_directories(${PROJECT_SOURCE_DIR}/include)

add_executable(test_fall_analyzer
    test_fall_analyzer.cpp
    ${PROJECT_SOURCE_DIR}/src/fall_analyzer.cpp
)

target_link_libraries(test_fall_analyzer
    ${OpenCV_LIBS}
    gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_fall_analyzer)
