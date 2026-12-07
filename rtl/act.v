// Activation unit: accumulator rows -> + bias -> * mult -> rounding shift -> ReLU -> clamp int8 -> UB.
//   Per output column j: y = clamp(relu?(((acc + bias) * mult + 2^(sh-1)) >>> sh), -128, 127)
//   computed as q = prod >>> (sh-1); y = (q + 1) >>> 1   (identical result, stays within 64 bits)
// Pipeline per row: R (acc read) -> S1 (bias add) -> S2 (multiply) -> S3 (shift, clamp) -> UB write
module act #(parameter N = 16, parameter AW = 9, parameter UW = 14) (
    input  wire            clk,
    input  wire            rst,
    input  wire            start,       // one-cycle pulse; params must be valid on bias/mult/shamt from the next cycle
    input  wire [AW-1:0]   acc_addr,
    input  wire [11:0]     rows,
    input  wire [UW-1:0]   ub_addr,
    input  wire            relu,
    input  wire [N*32-1:0] bias,
    input  wire [N*32-1:0] mult,
    input  wire [N*8-1:0]  shamt,
    // accumulator read port
    output wire            rd_en,
    output wire [AW-1:0]   rd_addr,
    input  wire [N*32-1:0] rd_data,
    // UB write port
    output reg             ub_we,
    output reg  [UW-1:0]   ub_waddr,
    output reg  [N*8-1:0]  ub_wdata,
    output wire            busy
);
    reg          rd_act;     // issuing reads
    reg [11:0]   left;
    reg [AW-1:0] ra;
    reg [UW-1:0] wa;
    reg          relu_q;
    reg          v1, v2, v3;
    reg [UW-1:0] a1, a2, a3;
    reg          pend;        // start seen, waiting one cycle for params
    reg  [32:0]  s2 [0:N-1];  // bias added
    reg  [63:0]  p3 [0:N-1];  // product

    assign rd_en   = rd_act;
    assign rd_addr = ra;
    assign busy    = pend | rd_act | v1 | v2 | v3 | ub_we;

    integer j;
    always @(posedge clk) begin
        if (rst) begin
            rd_act <= 0; v1 <= 0; v2 <= 0; v3 <= 0; ub_we <= 0; pend <= 0;
        end else begin
            // issue reads
            if (start) begin
                pend <= 1; ra <= acc_addr; left <= rows; wa <= ub_addr; relu_q <= relu;
            end else if (pend) begin
                pend <= 0; rd_act <= (left != 0);
            end else if (rd_act) begin
                ra <= ra + 1'b1;
                left <= left - 1'b1;
                if (left == 1) rd_act <= 0;
            end
            // stage 1: read data arrives -> add bias
            v1 <= rd_act;
            if (rd_act) begin a1 <= wa; wa <= wa + 1'b1; end
            if (v1) for (j = 0; j < N; j = j + 1)
                s2[j] <= {rd_data[j*32+31], rd_data[j*32 +: 32]} + {bias[j*32+31], bias[j*32 +: 32]};
            v2 <= v1; a2 <= a1;
            // stage 2: multiply
            if (v2) for (j = 0; j < N; j = j + 1)
                p3[j] <= $signed({{31{s2[j][32]}}, s2[j]}) * $signed({32'd0, mult[j*32 +: 32]});
            v3 <= v2; a3 <= a2;
            // stage 3: rounding shift, relu, clamp
            ub_we <= v3; ub_waddr <= a3;
            if (v3) for (j = 0; j < N; j = j + 1)
                ub_wdata[j*8 +: 8] <= sat8(rshift_round(p3[j], shamt[j*8 +: 6]), relu_q);
        end
    end

    function [63:0] rshift_round(input [63:0] p, input [5:0] sh);
        reg signed [63:0] q;
        begin
            q = $signed(p) >>> (sh - 6'd1);
            rshift_round = (q + 64'sd1) >>> 1;
        end
    endfunction

    function [7:0] sat8(input [63:0] y, input r);
        reg signed [63:0] v;
        begin
            v = $signed(y);
            if (r && v < 0) v = 0;
            if (v > 127)       sat8 = 8'h7f;
            else if (v < -128) sat8 = 8'h80;
            else               sat8 = v[7:0];
        end
    endfunction
endmodule
