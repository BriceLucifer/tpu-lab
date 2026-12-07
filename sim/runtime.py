"""Runtime used by models: the same API runs on the Verilated TPU or on the numpy golden model.

    rt.weight(W)              int8 [K, Nout] -> handle (uploaded to DRAM once)
    rt.qparams(bias, mult, shift) -> handle (requant params, uploaded to PRAM once)
    x = rt.put(A)             int8 [M, K] -> tensor in the unified buffer
    y = rt.gemm(x, w, q, relu)  -> int8 tensor left in the UB (fused requant on the ACT unit)
    acc = rt.gemm(x, w)         -> int32 numpy array read back from the accumulators
    rt.get(y)                 -> int8 numpy array
    rt.reset_ub()             free all UB tensors (call once per step)
"""
import numpy as np
from compiler import gemm as G
from compiler import isa
from golden import golden


class Weight:
    def __init__(self, W, base=None, KB=0, NB=0):
        self.W, self.base, self.KB, self.NB = W, base, KB, NB
        self.K, self.Nout = W.shape


class QParams:
    def __init__(self, bias, mult, shift, base=None):
        self.bias, self.mult, self.shift, self.base = bias, mult, shift, base


class Tensor:
    def __init__(self, row, M, cols, data=None):
        self.row, self.M, self.cols, self.data = row, M, cols, data


class GoldenRuntime:
    name = "golden"

    def __init__(self):
        self.macs = 0

    def weight(self, W):
        return Weight(np.asarray(W, np.int8))

    def update_weight(self, w, rows, cols, block):
        w.W[rows, cols] = block

    def qparams(self, bias, mult, shift):
        return QParams(np.asarray(bias, np.int64), np.asarray(mult, np.int64), np.asarray(shift, np.int64))

    def reset_ub(self):
        pass

    def put(self, A):
        A = np.asarray(A, np.int8)
        return Tensor(None, A.shape[0], A.shape[1], A)

    def get(self, t):
        return t.data

    def gemm(self, x, w, q=None, relu=False, ncols=None, cache=True):
        ncols = w.Nout if ncols is None else ncols
        W = w.W[:x.cols, :ncols]
        self.macs += x.M * x.cols * ncols
        if q is None:
            return golden.matmul(x.data, W).astype(np.int32)
        out = golden.requant(golden.matmul(x.data, W), q.bias[:ncols], q.mult[:ncols], q.shift[:ncols], relu)
        return Tensor(None, x.M, ncols, out)


class TPURuntime:
    name = "tpu"

    def __init__(self, dev, check=False):
        self.dev, self.N, self.check = dev, dev.N, check
        self.dram_top = 0
        self.pram_top = 0
        self.ub_top = 0
        self.imem_top = 0
        self.imem_static_end = dev.imem_size // 2   # first half: cached programs; second half: scratch
        self.progs = {}
        self.macs = 0

    # ---- one-time uploads
    def weight(self, W, capacity=None):
        W = np.asarray(W, np.int8)
        img, KB, NB = G.weight_tiles(W, self.N)
        base = self.dram_top
        self.dram_top += len(img)
        assert self.dram_top <= self.dev.dram_rows, "DRAM full"
        self.dev.write_dram(base, img)
        return Weight(W.copy(), base, KB, NB)

    def update_weight(self, w, rows, cols, block):
        """Overwrite part of a resident weight matrix (used for the attention K/V caches)."""
        w.W[rows, cols] = block
        N = self.N
        r0, r1 = rows.start, rows.stop
        c0, c1 = cols.start, cols.stop
        for kb in range(r0 // N, G.ceil_div(r1, N)):
            for nb in range(c0 // N, G.ceil_div(c1, N)):
                tile = G.pad_to(w.W[kb * N:(kb + 1) * N, nb * N:(nb + 1) * N], N, N)
                lo, hi = max(r0, kb * N) - kb * N, min(r1, (kb + 1) * N) - kb * N
                self.dev.write_dram(w.base + (nb * w.KB + kb) * N + lo, tile[lo:hi])

    def qparams(self, bias, mult, shift):
        N = self.N
        n = len(bias)
        NB = G.ceil_div(n, N)
        pad = lambda v, fill: np.concatenate([np.asarray(v, np.int64), np.full(NB * N - n, fill, np.int64)])
        b, m, s = pad(bias, 0), pad(mult, 1 << 30), pad(shift, 31)
        base = self.pram_top
        self.pram_top += NB
        assert self.pram_top <= self.dev.pram_size, "PRAM full"
        for i in range(NB):
            self.dev.write_pram(base + i, b[i * N:(i + 1) * N], m[i * N:(i + 1) * N], s[i * N:(i + 1) * N])
        return QParams(np.asarray(bias, np.int64), np.asarray(mult, np.int64), np.asarray(shift, np.int64), base)

    # ---- unified buffer
    def reset_ub(self):
        self.ub_top = 0

    def _ub_alloc(self, M, cols):
        rows = G.ceil_div(cols, self.N) * M
        r = self.ub_top
        self.ub_top += rows
        assert self.ub_top <= self.dev.ub_rows, "UB full"
        return r

    def put(self, A):
        A = np.asarray(A, np.int8)
        M, K = A.shape
        t = Tensor(self._ub_alloc(M, K), M, K, A if self.check else None)
        self.dev.write_ub(t.row, G.act_blocks(A, self.N))
        return t

    def get(self, t):
        nb = G.ceil_div(t.cols, self.N)
        return G.unblock(self.dev.read_ub(t.row, nb * t.M), t.M, t.cols, self.N)

    # ---- programs
    def _load(self, key, instrs):
        if key is not None and key in self.progs:
            return self.progs[key]
        n = len(instrs)
        if key is not None and self.imem_top + n <= self.imem_static_end:
            pc = self.imem_top
            self.imem_top += n
            self.progs[key] = pc
        else:
            pc = self.imem_static_end
            assert pc + n <= self.dev.imem_size, "program too large"
        self.dev.write_imem(pc, instrs)
        return pc

    def gemm(self, x, w, q=None, relu=False, ncols=None, cache=True):
        N = self.N
        ncols = w.Nout if ncols is None else ncols
        NBu = G.ceil_div(ncols, N)
        KBu = G.ceil_div(x.cols, N)        # x may use only the first x.cols rows of w (KV caches)
        assert x.cols <= w.K
        self.macs += x.M * x.cols * ncols
        if q is not None:
            out = Tensor(self._ub_alloc(x.M, ncols), x.M, ncols)
            (instrs, _), = G.gemm_programs(N, self.dev.acc_rows, x.M, w.KB, w.NB, w.base, x.row,
                                           (out.row, q.base, relu), range(NBu), KBu)
            key = ("q", w.base, x.row, x.M, out.row, q.base, relu, NBu, KBu) if cache else None
            self.dev.run(self._load(key, instrs))
            if self.check:
                out.data = self.get(out)
                ref = golden.requant(golden.matmul(x.data, w.W[:x.cols, :ncols]), q.bias[:ncols], q.mult[:ncols],
                                     q.shift[:ncols], relu)
                assert np.array_equal(out.data, ref), "TPU int8 output mismatch"
            return out
        res = np.empty((x.M, NBu * N), np.int32)
        progs = G.gemm_programs(N, self.dev.acc_rows, x.M, w.KB, w.NB, w.base, x.row, None, range(NBu), KBu)
        for i, (instrs, blocks) in enumerate(progs):
            key = ("a", w.base, x.row, x.M, NBu, KBu, i) if cache else None
            self.dev.run(self._load(key, instrs))
            acc = self.dev.read_acc(0, len(blocks) * x.M)
            for j, nb in enumerate(blocks):
                res[:, nb * N:(nb + 1) * N] = acc[j * x.M:(j + 1) * x.M]
        res = res[:, :ncols]
        if self.check:
            ref = golden.matmul(x.data, w.W[:x.cols, :ncols]).astype(np.int32)
            assert np.array_equal(res, ref), "TPU int32 output mismatch"
        return res
