#!/bin/bash
set -e

BUILD_TYPE="Release"
BUILD_TESTS="OFF"
JOBS=$(nproc)

while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --test)
            BUILD_TESTS="ON"
            shift
            ;;
        -j*)
            JOBS="${1#-j}"
            shift
            ;;
        *)
            shift
            ;;
    esac
done

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build"

echo "=== EdgeFallGuard Build ==="
echo "  Build type: $BUILD_TYPE"
echo "  Build tests: $BUILD_TESTS"
echo "  Jobs: $JOBS"
echo ""

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$PROJECT_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DBUILD_TESTS="$BUILD_TESTS"

make -j"$JOBS"

echo ""
echo "Build complete: $BUILD_DIR/edge_fall_guard"
