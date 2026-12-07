# Source in Git Bash / WSL-less Windows bash:  . crates/mob-android/scripts/env-android.sh
# Sets the Rust -> Android NDK linker config without touching the shared workspace .cargo/config.
MOB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
NDK="${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT to your Android NDK (r30) directory}"
API="${ANDROID_API:-31}"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) HOST=windows-x86_64; EXT=.cmd ;;
  Linux) HOST=linux-x86_64; EXT= ;;
  Darwin) HOST=darwin-x86_64; EXT= ;;
esac
TC="$NDK/toolchains/llvm/prebuilt/$HOST/bin"
export ANDROID_NDK_ROOT="$NDK"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$TC/aarch64-linux-android${API}-clang${EXT}"
export CC_aarch64_linux_android="$TC/aarch64-linux-android${API}-clang${EXT}"
export AR_aarch64_linux_android="$TC/llvm-ar"
# Oryon (Armv9.2-A): NEON + dotprod + i8mm + fp16 + bf16 are baseline on 8 Elite Gen 5; SVE2/SME are optional.
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="${MOB_ANDROID_RUSTFLAGS:--C target-feature=+neon,+dotprod,+i8mm,+fp16,+bf16 -C link-arg=-Wl,-z,max-page-size=16384}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$MOB_ROOT/target/mb}"
export PATH="$USERPROFILE/.cargo/bin:$PATH"
echo "android env: NDK=$NDK API=$API linker=$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
