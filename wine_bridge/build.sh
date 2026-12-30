#!/usr/bin/env bash
# Builds the controller bridge. Needs the mingw-w64 compiler (on a Mac: brew install mingw-w64).
set -euo pipefail
cd "$(dirname "$0")"
cc=x86_64-w64-mingw32-gcc
command -v "$cc" >/dev/null || { echo "Missing $cc. On a Mac: brew install mingw-w64"; exit 1; }
mkdir -p prebuilt
"$cc" -O2 -Wall -Wextra -shared -static -o prebuilt/xinput1_3.dll xinput_bridge.c xinput.def -lws2_32
# Games ask for one of three names. All of them get the same library.
cp prebuilt/xinput1_3.dll prebuilt/xinput1_4.dll
cp prebuilt/xinput1_3.dll prebuilt/xinput9_1_0.dll
echo "Built wine_bridge/prebuilt. See docs/MAC.md for where the files go."
