// Mini TPU top level.
//
//   IMEM  : 64-bit instructions
//   DRAM  : weight memory, one row = N int8 (a 16x16 weight tile = N consecutive rows, tile row 0 first)
//   UB    : unified buffer, one row = N int8 (one K-block of one activation row)
//   ACC   : accumulator, N columns x 2^AW rows of int32
//   PRAM  : requant parameters, one entry = N x {bias int32, mult uint31, shift 6b}
//
// Instruction format (64 bit):  op[63:60] flags[59:56] f1[55:36] f2[35:24] f3[23:12] f4[11:0]
//   1 LOAD_W  f1=dram row             shift a tile into the weight chain, then commit it to the free bank
//   2 MATMUL  f1=ub row, f2=rows, f3=acc row, flags[0]=accumulate
//   3 ACT     f1=ub row, f2=rows, f3=acc row, f4=pram entry, flags[1]=relu
//   15 HALT
//
// Host bus (only while idle): 32-bit words, sel: 0 IMEM (2 words/instr), 1 DRAM, 2 UB (N/4 words/row),
//   3 ACC (read only, N words/row), 4 PRAM (4N words/entry: bias[N], mult[N], shift[N], pad).
//   Read data appears on host_rdata the cycle after host_en.
module tpu #(
    parameter N   = 16,
    parameter DW  = (23 - $clog2(N) > 20) ? 20 : 23 - $clog2(N),   // DRAM rows = 2^DW: 8 MB, at most 2^20 rows (20-bit address field)
    parameter UW  = 18 - $clog2(N),   // UB rows   = 2^UW  (256 KB for any N)
    parameter AW  = 9,    // ACC rows  = 2^AW
    parameter IW  = 22 - 2 * $clog2(N),   // IMEM size = 2^IW (16K instr at N=16; tile count scales as 1/N^2)
    parameter PW  = 11    // PRAM entries = 2^PW
) (
    input  wire        clk,
    input  wire        rst,
    // host bus
    input  wire        host_en,
    input  wire        host_we,
    input  wire [2:0]  host_sel,
    input  wire [27:0] host_addr,
    input  wire [31:0] host_wdata,
    output reg  [31:0] host_rdata,
    // control
    input  wire        start,
    input  wire [IW-1:0] start_pc,
    output wire        busy,
    // perf counters (reset on start)
    output reg  [63:0] perf_cycles,
    output reg  [63:0] perf_rows,      // activation rows pushed through the array
    output reg  [63:0] perf_tiles,     // weight tiles loaded
    output reg  [63:0] perf_act_rows   // rows produced by the activation unit
);
    localparam WPR  = N / 4;          // 32-bit words per N-byte row (N is a power of two >= 4)
    localparam LWPR = $clog2(WPR);
    localparam LN   = $clog2(N);
    localparam DRAIN = 2 * N + 4;
    localparam BANKHOLD = 2 * N + 1;

    // ------------------------------------------------------------------ memories
    reg [63:0]    imem [0:(1<<IW)-1];
    reg [N*8-1:0] dram [0:(1<<DW)-1];
    reg [N*8-1:0] ub   [0:(1<<UW)-1];
    reg [N*32-1:0] pbias [0:(1<<PW)-1];
    reg [N*32-1:0] pmult [0:(1<<PW)-1];
    reg [N*8-1:0]  pshft [0:(1<<PW)-1];

    // ------------------------------------------------------------------ controller state
    reg           running;
    reg [IW-1:0]  pc;
    reg [63:0]    ir;
    reg           ir_ok;
    /* verilator lint_off UNUSEDSIGNAL */   // fields are wider than some instructions need
    wire [3:0]    op    = ir[63:60];
    wire [3:0]    flags = ir[59:56];
    wire [19:0]   f1    = ir[55:36];
    wire [11:0]   f2    = ir[35:24];
    wire [11:0]   f3    = ir[23:12];
    wire [11:0]   f4    = ir[11:0];
    /* verilator lint_on UNUSEDSIGNAL */

    // loader
    reg           ld_busy;      // issuing DRAM reads
    reg [7:0]     ld_cnt;
    reg [DW-1:0]  ld_addr;
    reg           ld_rv;        // DRAM read data valid this cycle -> shift
    reg           ld_pend;      // chain full, waiting to commit
    reg           bank_next, bank_cur;
    reg [7:0]     bank_hold [0:1];
    // feeder
    reg           fd_busy;
    reg [11:0]    fd_left;
    reg [UW-1:0]  fd_ub;
    reg [AW-1:0]  fd_acc;
    reg           fd_accum, fd_sel;
    reg           fp_v, fp_accum, fp_sel;     // UB read pipeline stage (data valid next cycle)
    reg [AW-1:0]  fp_acc;
    reg [7:0]     drain;
    // act
    wire          act_busy;
    reg           act_start;

    wire loader_idle = !ld_busy && !ld_rv && !ld_pend;
    wire fd_idle     = !fd_busy && !fp_v;
    wire bank_free   = (bank_hold[bank_next] == 0) &&
                       !((fd_busy || fp_v) && (fd_busy ? fd_sel : fp_sel) == bank_next);
    wire do_commit   = ld_pend && bank_free;

    wire can_issue =
        (op == 4'd1) ? (!ld_busy && !ld_rv && !ld_pend) :
        (op == 4'd2) ? (loader_idle && !fd_busy && !act_busy && !act_start) :
        (op == 4'd3) ? (fd_idle && drain == 0 && !act_busy && !act_start) :
        (op == 4'd15)? (loader_idle && fd_idle && drain == 0 && !act_busy && !act_start) :
                       1'b1;
    wire issue = running && ir_ok && can_issue;
    wire [IW-1:0] pc_n = issue ? pc + 1'b1 : pc;
    assign busy = running;

    // ------------------------------------------------------------------ datapath wires
    reg  [N*8-1:0]  dram_rd;
    reg  [N*8-1:0]  ub_rd;
    wire [N*32-1:0] p_bot;
    wire [N*32-1:0] acc_rd;
    reg  [N*32-1:0] prm_bias, prm_mult;
    reg  [N*8-1:0]  prm_shft;

    // systolic array
    systolic #(.N(N)) array (
        .clk(clk), .a_vec(fp_v ? ub_rd : {N*8{1'b0}}), .sel(fp_sel),
        .w_row(dram_rd), .shift_w(ld_rv), .commit(do_commit), .commit_bank(bank_next),
        .p_bot(p_bot)
    );

    // control token delay line: token presented with a_vec at cycle c is needed by column j at c+N+j
    localparam TW = AW + 2;
    reg  [TW-1:0] tok [0:2*N-2];
    wire [TW-1:0] tok_in = {fp_v, fp_accum, fp_acc};
    integer t;
    always @(posedge clk) begin
        tok[0] <= rst ? {TW{1'b0}} : tok_in;
        for (t = 1; t < 2*N-1; t = t + 1) tok[t] <= rst ? {TW{1'b0}} : tok[t-1];
    end
    wire [N-1:0]    mm_valid, mm_accum;
    wire [N*AW-1:0] mm_addr;
    genvar g;
    generate for (g = 0; g < N; g = g + 1) begin : tokmap
        assign mm_valid[g]          = tok[N-1+g][TW-1];
        assign mm_accum[g]          = tok[N-1+g][TW-2];
        assign mm_addr[g*AW +: AW]  = tok[N-1+g][AW-1:0];
    end endgenerate

    // accumulator; read port shared by ACT unit and host
    wire          act_rd_en;
    wire [AW-1:0] act_rd_addr;
    wire          host_acc_rd = host_en && !running && host_sel == 3'd3;
    wire [AW-1:0] host_acc_row = host_addr[AW+LN-1:LN];   // ACC host address = row * N + column
    accum #(.N(N), .AW(AW)) acc (
        .clk(clk), .mm_valid(mm_valid), .mm_addr(mm_addr), .mm_accum(mm_accum), .p_bot(p_bot),
        .rd_en(act_rd_en | host_acc_rd), .rd_addr(act_rd_en ? act_rd_addr : host_acc_row), .rd_data(acc_rd)
    );

    // activation unit
    wire          act_we;
    wire [UW-1:0] act_waddr;
    wire [N*8-1:0] act_wdata;
    reg  [AW-1:0] act_acc_q;
    reg  [11:0]   act_rows_q;
    reg  [UW-1:0] act_ub_q;
    reg           act_relu_q;
    act #(.N(N), .AW(AW), .UW(UW)) actu (
        .clk(clk), .rst(rst), .start(act_start), .acc_addr(act_acc_q), .rows(act_rows_q),
        .ub_addr(act_ub_q), .relu(act_relu_q), .bias(prm_bias), .mult(prm_mult), .shamt(prm_shft),
        .rd_en(act_rd_en), .rd_addr(act_rd_addr), .rd_data(acc_rd),
        .ub_we(act_we), .ub_waddr(act_waddr), .ub_wdata(act_wdata), .busy(act_busy)
    );

    // ------------------------------------------------------------------ host bus decode
    wire hw = host_en && host_we && !running;
    wire hr = host_en && !host_we && !running;
    /* verilator lint_off UNUSEDSIGNAL */   // address bits above each memory's depth are ignored
    wire [27:0]   h_row   = host_addr >> LWPR;                 // DRAM / UB: row * WPR + word
    wire [7:0]    h_word  = 8'(host_addr & 28'(WPR - 1));
    wire [27:0]   p_entry = host_addr >> (LN + 2);             // PRAM: entry * 4N + group * N + column
    wire [1:0]    p_grp   = host_addr[LN+1:LN];
    wire [LN-1:0] p_col   = host_addr[LN-1:0];
    reg  [7:0]    hr_word;
    /* verilator lint_on UNUSEDSIGNAL */
    reg  [2:0]  hr_sel;
    reg  [N*8-1:0] h_dram_q, h_ub_q;
    reg  [63:0] h_imem_q;
    reg  [31:0] h_pram_q;

    always @(*) begin
        case (hr_sel)
            3'd0: host_rdata = hr_word[0] ? h_imem_q[63:32] : h_imem_q[31:0];
            3'd1: host_rdata = h_dram_q[hr_word[4:0]*32 +: 32];
            3'd2: host_rdata = h_ub_q[hr_word[4:0]*32 +: 32];
            3'd3: host_rdata = acc_rd[hr_word[5:0]*32 +: 32];
            default: host_rdata = h_pram_q;
        endcase
    end

    // ------------------------------------------------------------------ sequential
    always @(posedge clk) begin
        // ---------------- host access
        if (hr) begin
            hr_sel <= host_sel;
            hr_word <= (host_sel == 3'd0) ? {7'd0, host_addr[0]} :
                       (host_sel == 3'd3) ? 8'(p_col) : h_word;
            if (host_sel == 3'd0) h_imem_q <= imem[host_addr[IW:1]];
            if (host_sel == 3'd1) h_dram_q <= dram[h_row[DW-1:0]];
            if (host_sel == 3'd2) h_ub_q   <= ub[h_row[UW-1:0]];
            if (host_sel == 3'd4) begin
                case (p_grp)
                    2'd0: h_pram_q <= pbias[p_entry[PW-1:0]][p_col*32 +: 32];
                    2'd1: h_pram_q <= pmult[p_entry[PW-1:0]][p_col*32 +: 32];
                    default: h_pram_q <= {24'd0, pshft[p_entry[PW-1:0]][p_col*8 +: 8]};
                endcase
            end
        end
        if (hw) begin
            case (host_sel)
                3'd0: if (host_addr[0]) imem[host_addr[IW:1]][63:32] <= host_wdata;
                      else              imem[host_addr[IW:1]][31:0]  <= host_wdata;
                3'd1: dram[h_row[DW-1:0]][h_word*32 +: 32] <= host_wdata;
                3'd2: ub[h_row[UW-1:0]][h_word*32 +: 32]   <= host_wdata;
                3'd4: case (p_grp)
                          2'd0: pbias[p_entry[PW-1:0]][p_col*32 +: 32] <= host_wdata;
                          2'd1: pmult[p_entry[PW-1:0]][p_col*32 +: 32] <= host_wdata;
                          2'd2: pshft[p_entry[PW-1:0]][p_col*8 +: 8]   <= host_wdata[7:0];
                          default: ;
                      endcase
                default: ;
            endcase
        end

        // ---------------- instruction fetch / issue
        ir <= imem[pc_n];
        act_start <= 1'b0;
        if (rst) begin
            running <= 0; ir_ok <= 0;
        end else if (start && !running) begin
            running <= 1; pc <= start_pc; ir_ok <= 0;
            perf_cycles <= 0; perf_rows <= 0; perf_tiles <= 0; perf_act_rows <= 0;
        end else if (running) begin
            pc <= pc_n;
            ir_ok <= 1;
            perf_cycles <= perf_cycles + 1;
            if (issue) begin
                case (op)
                    4'd2: if (f2 != 0) begin
                        fd_busy <= 1; fd_left <= f2; fd_ub <= f1[UW-1:0]; fd_acc <= f3[AW-1:0];
                        fd_accum <= flags[0]; fd_sel <= bank_cur;
                    end
                    4'd3: begin
                        act_start <= 1'b1;
                        act_acc_q <= f3[AW-1:0]; act_rows_q <= f2; act_ub_q <= f1[UW-1:0]; act_relu_q <= flags[1];
                        prm_bias <= pbias[f4[PW-1:0]]; prm_mult <= pmult[f4[PW-1:0]]; prm_shft <= pshft[f4[PW-1:0]];
                    end
                    4'd15: running <= 0;
                    default: ;
                endcase
            end
        end

        // ---------------- weight loader: N DRAM reads (tile row N-1 first), shift, then commit
        if (rst) begin
            ld_busy <= 0; ld_rv <= 0; ld_pend <= 0; bank_next <= 0; bank_cur <= 1;
        end else begin
            ld_rv <= ld_busy;
            if (ld_busy) begin
                dram_rd <= dram[ld_addr];
                ld_addr <= ld_addr - 1'b1;
                ld_cnt  <= ld_cnt - 1'b1;
                if (ld_cnt == 1) ld_busy <= 0;
            end
            if (ld_rv && !ld_busy) ld_pend <= 1;
            if (do_commit) begin
                ld_pend <= 0; bank_cur <= bank_next; bank_next <= ~bank_next;
            end
            if (issue && op == 4'd1) begin
                ld_busy <= 1; ld_cnt <= N[7:0]; ld_addr <= f1[DW-1:0] + DW'(N - 1);
                perf_tiles <= perf_tiles + 1;
            end
        end

        // ---------------- feeder: one UB row per cycle into the array
        if (rst) begin
            fd_busy <= 0; fp_v <= 0; drain <= 0; bank_hold[0] <= 0; bank_hold[1] <= 0;
        end else begin
            fp_v <= fd_busy;
            if (fd_busy) begin
                ub_rd    <= ub[fd_ub];
                fp_accum <= fd_accum; fp_acc <= fd_acc; fp_sel <= fd_sel;
                fd_ub    <= fd_ub + 1'b1;
                fd_acc   <= fd_acc + 1'b1;
                fd_left  <= fd_left - 1'b1;
                if (fd_left == 1) fd_busy <= 0;
                perf_rows <= perf_rows + 1;
            end
            // a vector on the array input this cycle keeps its bank and the accumulator busy
            if (fp_v) begin
                drain <= DRAIN[7:0];
                bank_hold[fp_sel]  <= BANKHOLD[7:0];
                bank_hold[~fp_sel] <= (bank_hold[~fp_sel] != 0) ? bank_hold[~fp_sel] - 1'b1 : 8'd0;
            end else begin
                drain <= (drain != 0) ? drain - 1'b1 : 8'd0;
                bank_hold[0] <= (bank_hold[0] != 0) ? bank_hold[0] - 1'b1 : 8'd0;
                bank_hold[1] <= (bank_hold[1] != 0) ? bank_hold[1] - 1'b1 : 8'd0;
            end
        end

        // ---------------- UB write port (ACT unit)
        if (act_we) begin
            ub[act_waddr] <= act_wdata;
            perf_act_rows <= perf_act_rows + 1;
        end
    end
endmodule
