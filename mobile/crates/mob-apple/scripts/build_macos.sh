#!/usr/bin/env bash
# Build mob-apple on a Mac (Apple silicon, macOS 26+, Xcode or Command Line Tools with the Metal toolchain).
# Output layout:  dist/mob-apple/{bin/mob-apple, lib/mob_kernels.metallib, lib/mob_kernels_mpp.metallib, msl/*.metal}
# Usage: crates/mob-apple/scripts/build_macos.sh   (run from anywhere; never needs sudo)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # crates/mob-apple
WS="$(cd "$HERE/../.." && pwd)"                   # mobile/ workspace
OUT="${OUT:-$WS/dist/mob-apple}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT/bin" "$OUT/lib" "$OUT/msl"

command -v xcrun >/dev/null || { echo "xcrun not found: install Xcode / Command Line Tools"; exit 1; }
# Xcode 26 ships the Metal toolchain as a separate component; if `xcrun metal` is missing:
#   xcodebuild -downloadComponent MetalToolchain   (user action; accept Apple's terms yourself)
xcrun -sdk macosx metal -v >/dev/null 2>&1 || { echo "xcrun metal unavailable (see comment above)"; exit 1; }

SRCS=(linear misc deltanet attention)
build_lib() {  # $1 = name, $2 = std, rest = extra flags
  local name="$1" std="$2"; shift 2
  local airs=()
  for s in "${SRCS[@]}"; do
    xcrun -sdk macosx metal -std="$std" -O3 -fno-fast-math -DMOB_METAL "$@" -I "$HERE/msl" \
      -c "$HERE/msl/$s.metal" -o "$TMP/$name-$s.air"
    airs+=("$TMP/$name-$s.air")
  done
  xcrun -sdk macosx metallib "${airs[@]}" -o "$OUT/lib/$name.metallib"
  echo "built $OUT/lib/$name.metallib"
}
# Baseline: Metal 3.2 (M1..M5), simdgroup_matrix GEMM for prefill.
build_lib mob_kernels metal3.2
# M5 (Apple10 GPU family) Neural-Accelerator path: Metal 4 tensor ops (MetalPerformancePrimitives matmul2d).
build_lib mob_kernels_mpp metal4.0 -DMOB_MPP || echo "WARN: MPP metallib failed (needs macOS 26 SDK); baseline still usable"

cd "$WS"
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WS/target/mac}" cargo build --release -p mob-apple --bins
cp "${CARGO_TARGET_DIR:-$WS/target/mac}/release/mob-apple" "${CARGO_TARGET_DIR:-$WS/target/mac}/release/mob-mac" "$OUT/bin/"
cp "$HERE"/msl/*.metal "$HERE"/msl/*.h "$OUT/msl/"
# Optional: CPU-shim kernel tests on the Mac itself (same MSL compiled as C++):
#   MOB_APPLE_HOST_KERNELS=1 cargo test --release -p mob-apple
echo "done: $OUT"
echo "run:  MOB_METALLIB=$OUT/lib/mob_kernels.metallib $OUT/bin/mob-apple info"
