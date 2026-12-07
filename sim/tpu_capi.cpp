// C API around the Verilated TPU so a host program (Python via ctypes) can drive it like a device.
#include "Vtpu.h"
#include "verilated.h"
#include <cstdint>

double sc_time_stamp() { return 0; }

struct Dev {
    VerilatedContext ctx;
    Vtpu* m;
    uint64_t total_cycles = 0;
};

static inline void tick(Dev* d) {
    d->m->clk = 0; d->m->eval();
    d->m->clk = 1; d->m->eval();
    d->total_cycles++;
}

extern "C" {

void* tpu_new() {
    Dev* d = new Dev();
    d->m = new Vtpu(&d->ctx);
    d->m->rst = 1; d->m->start = 0; d->m->host_en = 0;
    for (int i = 0; i < 4; i++) tick(d);
    d->m->rst = 0;
    tick(d);
    return d;
}

void tpu_free(void* h) { Dev* d = (Dev*)h; d->m->final(); delete d->m; delete d; }

void tpu_write(void* h, int sel, uint32_t addr, const uint32_t* data, uint32_t n) {
    Dev* d = (Dev*)h;
    d->m->host_en = 1; d->m->host_we = 1; d->m->host_sel = sel;
    for (uint32_t i = 0; i < n; i++) {
        d->m->host_addr = addr + i; d->m->host_wdata = data[i];
        tick(d);
    }
    d->m->host_en = 0; d->m->host_we = 0;
}

void tpu_read(void* h, int sel, uint32_t addr, uint32_t* out, uint32_t n) {
    Dev* d = (Dev*)h;
    d->m->host_we = 0; d->m->host_sel = sel;
    for (uint32_t i = 0; i < n; i++) {
        d->m->host_en = 1; d->m->host_addr = addr + i;
        tick(d);
        d->m->host_en = 0; d->m->eval();
        out[i] = d->m->host_rdata;
    }
}

// Runs from start_pc until HALT. Returns cycles spent, or -1 on timeout.
int64_t tpu_run(void* h, uint32_t pc, uint64_t max_cycles) {
    Dev* d = (Dev*)h;
    d->m->start_pc = pc; d->m->start = 1;
    tick(d);
    d->m->start = 0;
    uint64_t n = 0;
    while (d->m->busy) {
        tick(d);
        if (++n > max_cycles) return -1;
    }
    return (int64_t)d->m->perf_cycles;
}

void tpu_perf(void* h, uint64_t* out) {
    Dev* d = (Dev*)h;
    out[0] = d->m->perf_cycles; out[1] = d->m->perf_rows;
    out[2] = d->m->perf_tiles;  out[3] = d->m->perf_act_rows;
    out[4] = d->total_cycles;
}

}
