#!/system/bin/sh
# On-device launcher (adb shell, /data/local/tmp/mob). Sets library paths for the vendor OpenCL ICD and the
# QNN HTP runtime, and pins the engine to the prime+performance cores via taskset if available.
#   ./run.sh cltest [test|bench]      Adreno OpenCL kernel tests / bandwidth bench
#   ./run.sh iotest <file> [bytes]    UFS random expert-read bench (O_DIRECT + pread pool)
#   ./run.sh qnn run                  HTP FullyConnected parity (real NPU, needs signed/unsigned-PD skel)
#   ./run.sh mob -m models/<part1>.gguf --profile s26u -p "..."   MA's engine
D="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="$D/qnn:/vendor/lib64:/system/vendor/lib64:${LD_LIBRARY_PATH:-}"
# FastRPC searches ADSP_LIBRARY_PATH (';'-separated) for libQnnHtpV81Skel.so
export ADSP_LIBRARY_PATH="$D/qnn;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"
export QNN_BACKEND_LIB="$D/qnn/libQnnHtp.so"
export MOB_OPENCL_LIB="${MOB_OPENCL_LIB:-/vendor/lib64/libOpenCL.so}"
# all 8 cores are prime/perf on SM8850 (no little cores); mob-android pins its own workers from sysfs topology
TS=""; command -v taskset >/dev/null 2>&1 && TS="taskset ff"
cmd="$1"; shift
case "$cmd" in
  cltest) exec $TS "$D/bin/mb-cltest" "${@:-test}" ;;
  iotest) exec $TS "$D/bin/mb-iotest" "$@" ;;
  qnn)    exec $TS "$D/bin/mb-qnntest" "$@" ;;
  mob)    exec $TS "$D/bin/mob" "$@" ;;
  moba)   exec $TS "$D/bin/mob-a" "$@" ;;   # mob + --backend opencl|hetero|qnn
  *) echo "usage: run.sh cltest|iotest|qnn|mob ..."; exit 1 ;;
esac
