"""Bit-exact integer reference for the mini TPU.  The hardware must match these functions bit for bit.

Number format
  activations, weights : int8, symmetric (zero point 0)
  products / sums      : int32, wrapping (two's complement) like the hardware adders
  requantization       : out = clamp(relu?((s * M + 2^(sh-1)) >> sh), -128, 127)
                         s = acc + bias computed exactly (33-bit), M in [0, 2^31), sh in [1, 63],
                         ">>" is an arithmetic shift, i.e. round half towards +infinity.
"""
import numpy as np


def wrap32(x):
    """Reduce int64 values to int32 with two's complement wrap-around."""
    return ((np.asarray(x, dtype=np.int64) + (1 << 31)) % (1 << 32) - (1 << 31)).astype(np.int64)


def matmul(a, w):
    """a: int8 [M,K], w: int8 [K,N] -> int32 accumulators (as int64 array) [M,N]."""
    a = np.asarray(a, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)
    return wrap32(a @ w)


def requant(acc, bias, mult, shift, relu=False):
    """acc int32 [M,N]; bias int32 [N]; mult int [N] in [0,2^31); shift int [N] in [1,63] -> int8 [M,N]."""
    s = np.asarray(acc, dtype=np.int64) + np.asarray(bias, dtype=np.int64)  # 33-bit, exact
    mult = np.asarray(mult, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    # s * mult can need 64 bits; do it in Python ints via object arrays to stay exact.
    prod = s.astype(object) * mult.astype(object)
    rnd = np.left_shift(np.ones_like(shift, dtype=object), (shift - 1).astype(object))
    y = (prod + rnd) >> shift.astype(object)
    y = np.array(y, dtype=object)
    if relu:
        y = np.where(y < 0, 0, y)
    y = np.clip(y.astype(np.float64), -128, 127)  # values clipped before the cast loses nothing
    return y.astype(np.int8)


def quant_multiplier(real):
    """Real positive scale -> (mult, shift) with mult in [2^30, 2^31) so that real ~= mult / 2^shift."""
    real = float(real)
    assert real > 0
    shift = 0
    m = real
    while m < 0.5:
        m *= 2
        shift += 1
    while m >= 1.0:
        m /= 2
        shift -= 1
    mult = int(round(m * (1 << 31)))
    if mult == (1 << 31):
        mult //= 2
        shift -= 1
    shift += 31
    assert 1 <= shift <= 63, (real, shift)
    return mult, shift


def gemm(a, w, bias=None, mult=None, shift=None, relu=False):
    """Full TPU linear op: int8 out if mult given, else raw int32 accumulators."""
    acc = matmul(a, w)
    if mult is None:
        return acc
    n = w.shape[1]
    bias = np.zeros(n, np.int64) if bias is None else bias
    return requant(acc, bias, mult, shift, relu)
