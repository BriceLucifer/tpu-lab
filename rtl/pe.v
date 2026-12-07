// Processing element of the weight-stationary systolic array.
//   - two weight banks (w0/w1) for double buffering; the bank select bit travels with each activation
//   - a weight shift chain (wc) runs down each column; `commit` copies the chain into one bank
//   - every cycle: a moves right, psum moves down:  p_out = p_in + a * w[sel]
module pe (
    input  wire              clk,
    input  wire signed [7:0] a_in,
    input  wire              sel_in,
    input  wire signed [31:0] p_in,
    input  wire        [7:0] wc_in,
    input  wire              shift_w,
    input  wire              commit,
    input  wire              commit_bank,
    output reg  signed [7:0] a_out,
    output reg               sel_out,
    output reg  signed [31:0] p_out,
    output reg         [7:0] wc_out
);
    reg signed [7:0] w0, w1;
    wire signed [7:0]  w    = sel_in ? w1 : w0;
    wire signed [15:0] prod = a_in * w;

    always @(posedge clk) begin
        a_out   <= a_in;
        sel_out <= sel_in;
        p_out   <= p_in + {{16{prod[15]}}, prod};
        if (shift_w) wc_out <= wc_in;
        if (commit) begin
            if (commit_bank) w1 <= wc_out;
            else             w0 <= wc_out;
        end
    end
endmodule
