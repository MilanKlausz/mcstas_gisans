#!/bin/bash
# Build a BornAgain wheel for Apple silicon (arm64) from source: libcerf, libheinz, libformfactor and BornAgain, with
# the compilers and libraries of a conda-forge build environment (builder_env.yml). Make the wheel self-contained
# afterwards with fix_wheel_arm64.py. Tested November-December 2026 (23.0, 24.1, 25.0.0; Python 3.11 and 3.12; 25.1.0 with Python 3.12).
#
# Usage:  BA_BUILD_DIR=/path/to/build_folder bash build_arm64.sh ba23|ba24|ba25|ba251
#   BA_BUILD_DIR    folder for the sources (repositories/, cloned if missing), the builds, the install prefix
#                   (<version>/install_arm64[_pyXY]) and the wheels (wheels/plain/); default: the current folder.
#                   Keep it outside the mcstas_gisans repository.
#   BUILD_ENV_NAME  conda environment with the compilers and libraries (default ba_builder); the Python of this
#                   environment is the Python of the wheel. For another Python than the default environment's, give
#                   another environment: its folders get the suffix _pyXY.
#   BUILD_ENV       full path of that environment (default: <conda base>/envs/$BUILD_ENV_NAME).
# libcerf is built from source because conda-forge has no osx-arm64 cerf package (checked November 2026).
set -euo pipefail
VER=${1:?ba23, ba24, ba25 or ba251}
case $VER in
  ba23) BA_TAG=v23.0; HEINZ_TAG=v2.0.1; FF_TAG=v0.3.2; CERF_TAG=v3.2 ;;
  ba24) BA_TAG=v24.1; HEINZ_TAG=v4.1.0; FF_TAG=v0.4.0; CERF_TAG=v3.2 ;;
  ba251) BA_TAG=v25.1.0; HEINZ_TAG=v4.1.0; FF_TAG=v0.5.1; CERF_TAG=v3.2 ;;
  ba25) BA_TAG=v25.0.0; HEINZ_TAG=v4.1.0; FF_TAG=v0.5.1; CERF_TAG=v3.2 ;;   # FindLibraries.cmake of v25.0.0 needs LibHeinz 4.1, formfactor 0.5.1
  *) echo "unknown version $VER (ba23, ba24, ba25 or ba251)"; exit 1 ;;
esac
ROOT="$(cd "${BA_BUILD_DIR:-$PWD}" && pwd)"
REPOS="$ROOT/repositories"
BUILD_ENV_NAME="${BUILD_ENV_NAME:-ba_builder}"
BUILD_ENV="${BUILD_ENV:-$(conda info --base)/envs/$BUILD_ENV_NAME}"
test -x "$BUILD_ENV/bin/python" || { echo "no build environment at $BUILD_ENV (conda env create -f builder_env.yml)"; exit 1; }
PY_SUFFIX=""
[ "$BUILD_ENV_NAME" = ba_builder ] || PY_SUFFIX="_py$("$BUILD_ENV/bin/python" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
PREFIX="$ROOT/$VER/install_arm64$PY_SUFFIX"
B="build_arm64_$VER$PY_SUFFIX"
export PATH="$BUILD_ENV/bin:$PATH"
export CC="$BUILD_ENV/bin/clang" CXX="$BUILD_ENV/bin/clang++"
export MACOSX_DEPLOYMENT_TARGET=14.0
COMMON=(-GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX;$BUILD_ENV"
        -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_INSTALL_RPATH="$PREFIX/lib")

mkdir -p "$REPOS"
for spec in "libcerf $CERF_TAG" "libheinz $HEINZ_TAG" "libformfactor $FF_TAG" "bornagain $BA_TAG"; do
  set -- $spec
  [ -d "$REPOS/$1/.git" ] || git clone "https://jugit.fz-juelich.de/mlz/$1.git" "$REPOS/$1"
  test -z "$(git -C "$REPOS/$1" status --porcelain --untracked-files=no)" || { echo "$1 has local changes"; exit 1; }
  git -C "$REPOS/$1" fetch -q --tags
  git -C "$REPOS/$1" checkout -q "$2"
  echo "== $1 $(git -C "$REPOS/$1" describe --tags)"
done

cmake -S "$REPOS/libcerf" -B "$REPOS/libcerf/$B" "${COMMON[@]}" -DCERF_CPP=ON -DLIB_MAN=OFF -DLIB_RUN=OFF
ninja -C "$REPOS/libcerf/$B" install
cmake -S "$REPOS/libheinz" -B "$REPOS/libheinz/$B" "${COMMON[@]}"
ninja -C "$REPOS/libheinz/$B" install
cmake -S "$REPOS/libformfactor" -B "$REPOS/libformfactor/$B" "${COMMON[@]}"
ninja -C "$REPOS/libformfactor/$B" install
cmake -S "$REPOS/bornagain" -B "$REPOS/bornagain/$B" "${COMMON[@]}" \
  -DPython3_EXECUTABLE="$BUILD_ENV/bin/python" -DBA_GUI=OFF -DCMAKE_CXX_STANDARD=20 -DBA_TESTS=OFF
ninja -C "$REPOS/bornagain/$B" ba_wheel
mkdir -p "$ROOT/wheels/plain"
cp "$REPOS"/bornagain/$B/py/wheel/*.whl "$ROOT/wheels/plain/"
ls -l "$ROOT/wheels/plain/"
echo "Next: $BUILD_ENV/bin/python $(dirname "$0")/fix_wheel_arm64.py $ROOT/wheels/plain/<wheel> $ROOT/wheels/"
