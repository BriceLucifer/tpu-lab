#!/bin/sh
# Build the Verilated TPU as a shared library for the Python host driver.
#   ./build.sh [N]   ->  build/N<N>/libtpu.dylib (macOS) or libtpu.so (Linux); N = 4, 8, 16 (default) or 32
set -e
cd "$(dirname "$0")"
N=${1:-16}
OUT=build/N$N
case "$(uname -s)" in Darwin) EXT=dylib ;; *) EXT=so ;; esac
mkdir -p "$OUT"
verilator --cc --build -j 0 -O3 --x-assign fast --x-initial fast -Wall -Wno-fatal \
  -GN="$N" --top-module tpu --Mdir "$OUT/obj" rtl/tpu.v rtl/systolic.v rtl/pe.v rtl/accum.v rtl/act.v \
  -CFLAGS "-O2 -fPIC" > "$OUT/verilator.log" 2>&1 || { tail -40 "$OUT/verilator.log"; exit 1; }
if grep -q '^%Warning' "$OUT/verilator.log"; then grep '^%Warning' "$OUT/verilator.log"; fi
VROOT=$(verilator --getenv VERILATOR_ROOT)
c++ -O2 -std=c++17 -fPIC -shared -I"$OUT/obj" -I"$VROOT/include" -I"$VROOT/include/vltstd" \
  sim/tpu_capi.cpp "$OUT/obj/Vtpu__ALL.a" "$OUT/obj/libverilated.a" -lpthread -o "$OUT/libtpu.$EXT"
echo "Built $OUT/libtpu.$EXT"
