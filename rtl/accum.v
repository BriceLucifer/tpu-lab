// Accumulator: N independent int32 column memories, ROWS deep.
//   Matmul path: each column has its own (valid, addr, accumulate) token, already de-skewed by the caller.
//     stage 1: register psum, read old value;  stage 2: write  (accumulate ? old : 0) + psum.
//     A write-to-read bypass makes back-to-back updates of the same row correct.
//   Read path (ACT unit / host): rd_en reads row rd_addr of every column; data in rd_data next cycle.
//   The controller never uses both paths in the same cycle.
module accum #(parameter N = 16, parameter AW = 9) (
    input  wire            clk,
    input  wire [N-1:0]    mm_valid,
    input  wire [N*AW-1:0] mm_addr,
    input  wire [N-1:0]    mm_accum,
    input  wire [N*32-1:0] p_bot,
    input  wire            rd_en,
    input  wire [AW-1:0]   rd_addr,
    output wire [N*32-1:0] rd_data
);
    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : col
            reg [31:0]   mem [0:(1<<AW)-1];
            reg [31:0]   rd;
            reg          s1_v, s1_acc;
            reg [AW-1:0] s1_a;
            reg [31:0]   s1_p;
            wire [AW-1:0] a_in = mm_addr[j*AW +: AW];
            wire [31:0]   wdat = (s1_acc ? rd : 32'd0) + s1_p;
            wire [AW-1:0] ra   = rd_en ? rd_addr : a_in;
            always @(posedge clk) begin
                rd     <= (s1_v && s1_a == ra) ? wdat : mem[ra];
                s1_v   <= mm_valid[j];
                s1_a   <= a_in;
                s1_acc <= mm_accum[j];
                s1_p   <= p_bot[j*32 +: 32];
                if (s1_v) mem[s1_a] <= wdat;
            end
            assign rd_data[j*32 +: 32] = rd;
        end
    endgenerate
endmodule
