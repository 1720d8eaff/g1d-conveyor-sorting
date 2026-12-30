#!/usr/bin/env bash
set -euo pipefail
COLUMN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COLUMN_SDK="${G1D_UNITREE_SDK:-$HOME/unitree_sdk2}"
COLUMN_ARCH="$(uname -m)"
mkdir -p "$COLUMN_DIR/bin"
/usr/bin/c++ -O3 -DNDEBUG -std=c++17 \
  -isystem "$COLUMN_SDK/include" -isystem "$COLUMN_SDK/thirdparty/include" \
  -isystem "$COLUMN_SDK/thirdparty/include/ddscxx" \
  "$COLUMN_DIR/../onboard/height/g1d_height_control.reference.cpp" \
  -o "$COLUMN_DIR/bin/g1d_height_feedback" \
  -L "$COLUMN_SDK/thirdparty/lib/$COLUMN_ARCH" \
  -Wl,-rpath,"$COLUMN_SDK/thirdparty/lib/$COLUMN_ARCH" \
  "$COLUMN_SDK/lib/$COLUMN_ARCH/libunitree_sdk2.a" -lddsc -lddscxx -lpthread
printf 'Built %s\n' "$COLUMN_DIR/bin/g1d_height_feedback"
