#!/usr/bin/env bash
# Push the staged package to the phone (USB debugging on, `adb devices` shows it) and optionally run a command.
#   scripts/push-android.sh                       push only
#   scripts/push-android.sh cltest|iotest|qnn|mob [args...]   push + run via run.sh
# Model files are NOT pushed by this script (16+ GB): adb push them once to $DEV/models (see NOTES.md).
set -euo pipefail
MOB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PKG="${MOB_PKG:-${CARGO_TARGET_DIR:-$MOB_ROOT/target/mb}/android-pkg}"
DEV="${MOB_DEV_DIR:-/data/local/tmp/mob}"
adb shell mkdir -p "$DEV/bin" "$DEV/qnn" "$DEV/models"
adb push "$PKG/bin/." "$DEV/bin/"
adb push "$PKG/qnn/." "$DEV/qnn/" || true
adb push "$PKG/run.sh" "$DEV/run.sh"
adb shell chmod 755 "$DEV/run.sh" "$DEV/bin/"'*'
if [ $# -gt 0 ]; then adb shell "cd $DEV && ./run.sh $*"; fi
