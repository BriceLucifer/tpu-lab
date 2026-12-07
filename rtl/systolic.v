// N x N weight-stationary systolic array.
//   Row i of the array holds weight row k=i of the current 16x16 tile, column j holds output column n=j.
//   a_vec (one int8 per row) is presented un-skewed; row i is delayed i cycles here.
//   A vector presented at cycle c produces column j's dot product on p_bot[j] during cycle c + N + j.
//   Weights: shift N rows into the chain (feed tile row N-1 first), then pulse commit into a bank.
module systolic #(parameter N = 16) (
    input  wire             clk,
    input  wire [N*8-1:0]   a_vec,
    input  wire             sel,
    input  wire [N*8-1:0]   w_row,       // weight row entering the top of the chain
    input  wire             shift_w,
    input  wire             commit,
    input  wire             commit_bank,
    output wire [N*32-1:0]  p_bot
);
    wire [7:0]  a_h  [0:N-1][0:N];   // a_h[i][j] = activation entering PE(i,j)
    wire        s_h  [0:N-1][0:N];
    wire [31:0] p_v  [0:N][0:N-1];   // p_v[i][j] = psum entering PE(i,j) from above
    wire [7:0]  wc_v [0:N][0:N-1];

    genvar i, j;
    generate
        // input skew: row i delayed by i registers
        for (i = 0; i < N; i = i + 1) begin : skew
            if (i == 0) begin : d0
                assign a_h[0][0] = a_vec[7:0];
                assign s_h[0][0] = sel;
            end else begin : dn
                reg [7:0] ad [0:i-1];
                reg       sd [0:i-1];
                integer k;
                always @(posedge clk) begin
                    ad[0] <= a_vec[i*8 +: 8];
                    sd[0] <= sel;
                    for (k = 1; k < i; k = k + 1) begin
                        ad[k] <= ad[k-1];
                        sd[k] <= sd[k-1];
                    end
                end
                assign a_h[i][0] = ad[i-1];
                assign s_h[i][0] = sd[i-1];
            end
        end
        for (j = 0; j < N; j = j + 1) begin : top
            assign p_v[0][j]  = 32'd0;
            assign wc_v[0][j] = w_row[j*8 +: 8];
            assign p_bot[j*32 +: 32] = p_v[N][j];
        end
        for (i = 0; i < N; i = i + 1) begin : row
            for (j = 0; j < N; j = j + 1) begin : col
                pe u (
                    .clk(clk),
                    .a_in(a_h[i][j]), .sel_in(s_h[i][j]), .p_in(p_v[i][j]),
                    .wc_in(wc_v[i][j]), .shift_w(shift_w), .commit(commit), .commit_bank(commit_bank),
                    .a_out(a_h[i][j+1]), .sel_out(s_h[i][j+1]), .p_out(p_v[i+1][j]), .wc_out(wc_v[i+1][j])
                );
            end
        end
    endgenerate
endmodule
