"""Tiling compiler: C[M x Nout] = A[M x K] @ W[K x Nout] on an N x N weight-stationary array.

Memory layouts (all rows are N bytes):
  DRAM weights : tile (kb, nb) is N consecutive rows at base + (nb*KB + kb)*N; tile row r = W[kb*N + r, nb*N:(nb+1)*N]
  UB activations: A row m, K-block kb lives at ub_base + kb*M + m     ("K-block major")
  UB outputs    : same layout, with output column block nb playing the role of kb -> feeds the next layer directly
"""
import numpy as np
from . import isa


def ceil_div(a, b):
    return -(-a // b)


def pad_to(x, rows, cols):
    out = np.zeros((rows, cols), dtype=x.dtype)
    out[: x.shape[0], : x.shape[1]] = x
    return out


def weight_tiles(W, N):
    """int8 [K, Nout] -> int8 [(NB*KB*N), N] DRAM image."""
    K, Nout = W.shape
    KB, NB = ceil_div(K, N), ceil_div(Nout, N)
    Wp = pad_to(np.asarray(W, np.int8), KB * N, NB * N)
    return Wp.reshape(KB, N, NB, N).transpose(2, 0, 1, 3).reshape(NB * KB * N, N), KB, NB


def act_blocks(A, N):
    """int8 [M, K] -> UB image [(KB*M), N] in K-block-major layout."""
    M, K = A.shape
    KB = ceil_div(K, N)
    Ap = pad_to(np.asarray(A, np.int8), M, KB * N)
    return Ap.reshape(M, KB, N).transpose(1, 0, 2).reshape(KB * M, N)


def unblock(img, M, ncols, N):
    """UB / accumulator image [(NB*M), N] -> [M, ncols]."""
    NB = ceil_div(ncols, N)
    return img.reshape(NB, M, N).transpose(1, 0, 2).reshape(M, NB * N)[:, :ncols]


def gemm_programs(N, acc_rows, M, KB, NB, w_base, ub_a, out_int8=None, nb_range=None, kb_used=None):
    """Returns a list of (instrs, acc_blocks): one program per pass over the accumulator.

    out_int8 = (ub_out, pram_base, relu): each output block is requantized by the ACT unit into UB
    (block nb -> ub_out + nb*M, params pram_base + nb) and everything fits in one program.
    out_int8 = None: raw int32; after each program the host reads acc rows [i*M, (i+1)*M) for each block
    in acc_blocks.
    """
    KBu = KB if kb_used is None else kb_used   # K-blocks actually multiplied (<= KB, the DRAM tile stride)
    assert 1 <= M <= acc_rows and 1 <= KBu <= KB
    per_pass = acc_rows // M
    nbs = list(nb_range if nb_range is not None else range(NB))
    progs, cur = [], []
    for p0 in range(0, len(nbs), per_pass):
        blocks = nbs[p0:p0 + per_pass]
        for i, nb in enumerate(blocks):
            for kb in range(KBu):
                cur.append(isa.load_w(w_base + (nb * KB + kb) * N))
                cur.append(isa.matmul(ub_a + kb * M, M, i * M, kb > 0))
        if out_int8 is not None:
            ub_out, pram_base, relu = out_int8
            for i, nb in enumerate(blocks):
                cur.append(isa.act(i * M, M, ub_out + nb * M, pram_base + nb, relu))
        else:
            cur.append(isa.halt())
            progs.append((cur, blocks))
            cur = []
    if out_int8 is not None:
        cur.append(isa.halt())
        progs.append((cur, nbs))
    return progs
