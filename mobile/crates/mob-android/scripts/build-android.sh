#!/usr/bin/env bash
# Build mob (MA's engine CLI) + the mob-android test/bench bins for arm64-v8a and stage an adb-push layout:
#   $PKG/bin/{mob,mb-cltest,mb-iotest,mb-qnntest}   $PKG/qnn/*.so (+ hexagon-v81 skel)   $PKG/run.sh
# Usage (Git Bash or Linux):  crates/mob-android/scripts/build-android.sh [--no-qnn-libs]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"          # mobile/
. "$HERE/env-android.sh"
cd "$ROOT"
cargo build --release --target aarch64-linux-android -p mob-core --bin mob
cargo build --release --target aarch64-linux-android -p mob-android --bins --features qnn
OUT="$CARGO_TARGET_DIR/aarch64-linux-android/release"
PKG="${MOB_PKG:-$CARGO_TARGET_DIR/android-pkg}"
rm -rf "$PKG"; mkdir -p "$PKG/bin" "$PKG/qnn"
for b in mob mob-a mb-cltest mb-iotest mb-qnntest; do
  "$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/"*/bin/llvm-strip -o "$PKG/bin/$b" "$OUT/$b"
done
cp "$ROOT/crates/mob-android/android/run.sh" "$PKG/run.sh"
# QNN HTP runtime (QAIRT; redistribution is governed by the QAIRT licence -> for local device testing only)
QNN_SDK_ROOT="${QNN_SDK_ROOT:?set QNN_SDK_ROOT to your QAIRT 2.50 SDK directory}"
if [ "${1:-}" != "--no-qnn-libs" ] && [ -d "$QNN_SDK_ROOT/lib/aarch64-android" ]; then
  A="$QNN_SDK_ROOT/lib/aarch64-android"; H="$QNN_SDK_ROOT/lib/hexagon-v81/unsigned"
  cp "$A/libQnnHtp.so" "$A/libQnnHtpV81Stub.so" "$A/libQnnSystem.so" "$A/libQnnHtpPrepare.so" "$PKG/qnn/"
  cp "$H/libQnnHtpV81Skel.so" "$PKG/qnn/"
fi
du -sh "$PKG"/* ; echo "staged: $PKG  ->  scripts/push-android.sh"
