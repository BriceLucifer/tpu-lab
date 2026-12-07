"""Host driver for the Verilated TPU (build/N<N>/libtpu.dylib), talking to it over its 32-bit host bus."""
import ctypes
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEL_IMEM, SEL_DRAM, SEL_UB, SEL_ACC, SEL_PRAM = range(5)


class Device:
    def __init__(self, N=16, acc_rows=512, ub_bytes=1 << 18, dram_bytes=1 << 23, pram=1 << 11):
        ub_rows, dram_rows = ub_bytes // N, min(dram_bytes // N, 1 << 20)   # 20-bit DRAM address field
        imem = 1 << (22 - 2 * (N.bit_length() - 1))
        ext = "dylib" if sys.platform == "darwin" else "so"
        path = os.path.join(ROOT, "build", f"N{N}", f"libtpu.{ext}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: run ./build.sh {N}")
        lib = ctypes.CDLL(path)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        lib.tpu_new.restype = ctypes.c_void_p
        lib.tpu_free.argtypes = [ctypes.c_void_p]
        lib.tpu_write.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, u32p, ctypes.c_uint32]
        lib.tpu_read.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, u32p, ctypes.c_uint32]
        lib.tpu_run.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
        lib.tpu_run.restype = ctypes.c_int64
        lib.tpu_perf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self.lib, self.h = lib, lib.tpu_new()
        self.N, self.acc_rows, self.ub_rows, self.dram_rows = N, acc_rows, ub_rows, dram_rows
        self.imem_size, self.pram_size = imem, pram
        self.stats = dict(runs=0, cycles=0, rows=0, tiles=0, act_rows=0)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.tpu_free(self.h)
            self.h = None

    # ---- raw bus
    def _w(self, sel, addr, words):
        words = np.ascontiguousarray(words, dtype=np.uint32).ravel()
        self.lib.tpu_write(self.h, sel, addr, words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(words))

    def _r(self, sel, addr, n):
        out = np.empty(n, dtype=np.uint32)
        self.lib.tpu_read(self.h, sel, addr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n)
        return out

    # ---- memories
    def write_imem(self, pc, instrs):
        instrs = np.asarray(instrs, dtype=np.uint64)
        assert pc + len(instrs) <= self.imem_size
        self._w(SEL_IMEM, 2 * pc, instrs.view(np.uint32))

    def write_dram(self, row, data):
        data = np.ascontiguousarray(data, dtype=np.int8).reshape(-1, self.N)
        assert row + len(data) <= self.dram_rows
        self._w(SEL_DRAM, row * (self.N // 4), data.view(np.uint32))

    def write_ub(self, row, data):
        data = np.ascontiguousarray(data, dtype=np.int8).reshape(-1, self.N)
        assert row + len(data) <= self.ub_rows
        self._w(SEL_UB, row * (self.N // 4), data.view(np.uint32))

    def read_ub(self, row, nrows):
        return self._r(SEL_UB, row * (self.N // 4), nrows * self.N // 4).view(np.int8).reshape(nrows, self.N)

    def read_dram(self, row, nrows):
        return self._r(SEL_DRAM, row * (self.N // 4), nrows * self.N // 4).view(np.int8).reshape(nrows, self.N)

    def read_acc(self, row, nrows):
        return self._r(SEL_ACC, row * self.N, nrows * self.N).view(np.int32).reshape(nrows, self.N)

    def write_pram(self, entry, bias, mult, shift):
        N = self.N
        words = np.zeros(4 * N, dtype=np.uint32)
        words[:N] = np.asarray(bias, dtype=np.int64).astype(np.int32).view(np.uint32)
        words[N:2 * N] = np.asarray(mult, dtype=np.uint32)
        words[2 * N:3 * N] = np.asarray(shift, dtype=np.uint32)
        self._w(SEL_PRAM, entry * 4 * N, words[:3 * N])

    # ---- execution
    def run(self, pc=0, max_cycles=1 << 32):
        cyc = self.lib.tpu_run(self.h, pc, max_cycles)
        if cyc < 0:
            raise RuntimeError("TPU timeout")
        p = self.perf()
        self.stats["runs"] += 1
        self.stats["cycles"] += p[0]
        self.stats["rows"] += p[1]
        self.stats["tiles"] += p[2]
        self.stats["act_rows"] += p[3]
        return cyc

    def perf(self):
        out = (ctypes.c_uint64 * 5)()
        self.lib.tpu_perf(self.h, out)
        return list(out)
