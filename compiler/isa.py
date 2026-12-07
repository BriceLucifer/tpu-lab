"""Instruction encoding:  op[63:60] flags[59:56] f1[55:36] f2[35:24] f3[23:12] f4[11:0]"""
LOAD_W, MATMUL, ACT, HALT = 1, 2, 3, 15
F_ACCUM, F_RELU = 1, 2


def enc(op, flags=0, f1=0, f2=0, f3=0, f4=0):
    assert 0 <= f1 < 1 << 20 and 0 <= f2 < 1 << 12 and 0 <= f3 < 1 << 12 and 0 <= f4 < 1 << 12
    return (op << 60) | (flags << 56) | (f1 << 36) | (f2 << 24) | (f3 << 12) | f4


def load_w(dram_row):
    return enc(LOAD_W, f1=dram_row)


def matmul(ub_row, rows, acc_row, accumulate):
    return enc(MATMUL, F_ACCUM if accumulate else 0, ub_row, rows, acc_row)


def act(acc_row, rows, ub_row, pram, relu):
    return enc(ACT, F_RELU if relu else 0, ub_row, rows, acc_row, pram)


def halt():
    return enc(HALT)


def disasm(w):
    op, fl = w >> 60, (w >> 56) & 15
    f1, f2, f3, f4 = (w >> 36) & 0xFFFFF, (w >> 24) & 0xFFF, (w >> 12) & 0xFFF, w & 0xFFF
    if op == LOAD_W:
        return f"LOAD_W  dram={f1}"
    if op == MATMUL:
        return f"MATMUL  ub={f1} rows={f2} acc={f3}{' +=' if fl & F_ACCUM else ''}"
    if op == ACT:
        return f"ACT     acc={f3} rows={f2} -> ub={f1} pram={f4}{' relu' if fl & F_RELU else ''}"
    if op == HALT:
        return "HALT"
    return f"?? {w:016x}"
