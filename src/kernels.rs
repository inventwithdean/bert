use burn::{
    Tensor,
    backend::{
        Backend, Dispatch, Flex, backend_extension,
        tensor::{BoolTensor, FloatTensor},
    },
    tensor::TensorData,
};
use macerator::{Scalar, Simd, Vector, with_simd};
use rayon::prelude::*;

#[backend_extension(Flex)]
pub trait MyOps: Backend {
    fn fused_bias_gelu(
        hidden_states: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
    fn fused_bias_residual_layer_norm(
        hidden_states: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        epsilon: f64,
    ) -> FloatTensor<Self>;
    fn fused_qkv_attention(
        qkv: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        mask: BoolTensor<Self>,
        heads: usize,
    ) -> FloatTensor<Self>;
}

// Pointer to the output buffer that rayon tasks can share
// every task writes the columns of its own head, in every
// token row of its batch item, so no two tasks ever write to the same float
struct OutPtr(std::ptr::NonNull<std::mem::MaybeUninit<f32>>);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    // Pointer to the float at offset
    // the caller must keep the buffer alive and stay inside it
    unsafe fn at(&self, offset: usize) -> *mut f32 {
        // the caller guarantees offset is inside the buffer
        unsafe { self.0.as_ptr().add(offset).cast() }
    }
}

// Coefficients of the erf polynomial, highest power of v first
const ERF_COEFFS: [f32; 14] = [
    -0.00014655481,
    0.0004249422,
    -0.00069697801,
    0.0017062232,
    -0.0044149286,
    0.0093940496,
    -0.018088887,
    0.032437067,
    -0.053411767,
    0.080801994,
    -0.11388581,
    0.15433995,
    -0.21729559,
    0.4413344,
];

// SIMD gelu
#[inline(always)]
fn gelu<S: Simd>(x: Vector<S, f32>) -> Vector<S, f32> {
    let z = x * 0.70710678f32.splat::<S>();
    let z = z.max((-3.2f32).splat::<S>()).min(3.2f32.splat::<S>());
    let v = (z * z) * 0.1953125f32.splat::<S>() - 1.0f32.splat::<S>();
    let mut p = ERF_COEFFS[0].splat::<S>();
    for &c in &ERF_COEFFS[1..] {
        p = p.mul_add(v, c.splat::<S>());
    }
    let erf = (z * p).max((-1.0f32).splat::<S>()).min(1.0f32.splat::<S>());
    x * (erf + 1.0f32.splat::<S>()) * 0.5f32.splat::<S>()
}

// gelu for plain numbers, used for leftover elements
fn gelu_scalar(x: f32) -> f32 {
    let z = (x * std::f32::consts::FRAC_1_SQRT_2).clamp(-3.2, 3.2);
    let v = z * z * 0.1953125 - 1.0;
    let mut p = ERF_COEFFS[0];
    for &c in &ERF_COEFFS[1..] {
        p = p.mul_add(v, c);
    }
    let erf = (z * p).clamp(-1.0, 1.0);
    0.5 * x * (1.0 + erf)
}

// One row of gelu(hidden_states + bias)
#[with_simd]
fn bias_gelu_row<S: Simd>(row: &[f32], bias: &[f32], out: &mut [f32]) {
    // AVX2 has 8 lanes (256-bit SIMD)
    let lanes = f32::lanes::<S>();
    let chunks = row
        .chunks_exact(lanes)
        .zip(bias.chunks_exact(lanes))
        .zip(out.chunks_exact_mut(lanes));
    for ((r, b), o) in chunks {
        let x = Vector::<S, f32>::load(r) + Vector::<S, f32>::load(b);
        gelu(x).store(o);
    }
    // If row had 100 elements, then done would be 96, assuming 8 lanes.
    // to handle the 4 leftover elements (indices 96, 97, 98, 99)
    let done = row.len() / lanes * lanes;
    for i in done..row.len() {
        out[i] = gelu_scalar(row[i] + bias[i]);
    }
}

// One row of layer_norm(hidden_states + bias + residual) * gamma + beta
// each slice is hidden_size long
#[with_simd]
fn bias_residual_ln_row<S: Simd>(
    hidden_states: &[f32],
    bias: &[f32],
    residual: &[f32],
    gamma: &[f32],
    beta: &[f32],
    epsilon: f32,
    out: &mut [f32],
) {
    // Helper to calculate sum at every pass.
    #[inline(always)]
    fn lane_sum<S: Simd>(hidden_states: &[f32], bias: &[f32], residual: &[f32]) -> Vector<S, f32> {
        Vector::<S, f32>::load(hidden_states)
            + Vector::<S, f32>::load(bias)
            + Vector::<S, f32>::load(residual)
    }

    let lanes = f32::lanes::<S>();
    let done = hidden_states.len() / lanes * lanes;
    let n = hidden_states.len() as f32;

    // Pass 1: mean of x
    let mut acc = 0.0f32.splat::<S>();

    // For 8 lanes (avx2), acc[0] will have x[0] + x[8] + x[16] + ...
    // where x[i] is hidden_states[i] + bias[i] + residual[i]
    // and we will have total of 8 values in acc
    for i in (0..done).step_by(lanes) {
        acc += lane_sum::<S>(
            &hidden_states[i..i + lanes],
            &bias[i..i + lanes],
            &residual[i..i + lanes],
        );
    }
    // Sum all the results to get total including the leftovers if any
    let mut sum = acc.reduce_add();
    for i in done..hidden_states.len() {
        sum += hidden_states[i] + bias[i] + residual[i];
    }

    // final mean
    let mean = sum / n;

    // copy scalar mean into all 8 lanes
    let mean_v = mean.splat::<S>();

    // Pass 2: variance around the mean
    let mut acc = 0.0f32.splat::<S>();
    // here, acc[0] will have (x0 - mean)^2 + (x8 - mean)^2 + ...
    for i in (0..done).step_by(lanes) {
        let d = lane_sum::<S>(
            &hidden_states[i..i + lanes],
            &bias[i..i + lanes],
            &residual[i..i + lanes],
        ) - mean_v;
        acc = d.mul_add(d, acc);
    }

    // add everything to create numerator of variance handling any leftovers
    let mut summed_squares = acc.reduce_add();
    for i in done..hidden_states.len() {
        let d = hidden_states[i] + bias[i] + residual[i] - mean;
        summed_squares += d * d;
    }

    // Create 1 / sqrt(var + eps) directly
    let inv_std = 1.0 / (summed_squares / n + epsilon).sqrt();
    let inv_std_v = inv_std.splat::<S>();

    // Pass 3: (x - mean) * inv_std * gamma + beta
    for i in (0..done).step_by(lanes) {
        let v = lane_sum::<S>(
            &hidden_states[i..i + lanes],
            &bias[i..i + lanes],
            &residual[i..i + lanes],
        );
        let scale = inv_std_v * Vector::<S, f32>::load(&gamma[i..i + lanes]);
        let normed = (v - mean_v) * scale;
        (normed + Vector::<S, f32>::load(&beta[i..i + lanes])).store(&mut out[i..i + lanes]);
    }
    for i in done..hidden_states.len() {
        let v = hidden_states[i] + bias[i] + residual[i];
        out[i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

impl MyOps for Flex {
    fn fused_bias_gelu(
        hidden_states: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        // hidden states are result of matmul without bias added. We add bias, and compute gelu.
        // hidden_states: (batch_size, seq_len, intermediate_size)
        // bias: (intermediate_size)
        let hidden_states = hidden_states.to_contiguous();
        let [batch_size, seq_len, intermediate_size] = hidden_states.layout().shape().dims();
        let hidden_states = hidden_states
            .as_slice::<f32>()
            .expect("fused_bias_gelu: expected an f32 tensor");
        let bias = bias.to_contiguous();
        let bias = bias
            .as_slice::<f32>()
            .expect("fused_bias_gelu: expected an f32 tensor");

        assert_eq!(bias.len(), intermediate_size);
        // Avoid RAM write of 0s
        let mut out: Vec<f32> = Vec::with_capacity(hidden_states.len());
        let dst = out.spare_capacity_mut();

        // Cores handle batch_size * seq_len rows each of intermediate size
        hidden_states
            .par_chunks(intermediate_size)
            .zip(dst.par_chunks_mut(intermediate_size))
            .for_each(|(row, o)| {
                // Get view, unsafe because compiler is trusting that we write before read, which we do.
                let o = unsafe {
                    std::slice::from_raw_parts_mut(o.as_mut_ptr().cast::<f32>(), o.len())
                };
                bias_gelu_row(row, bias, o);
            });
        // Set length as we wrote all the results in out
        unsafe {
            out.set_len(hidden_states.len());
        }
        let data = TensorData::new(out, [batch_size, seq_len, intermediate_size]);
        FloatTensor::<Flex>::from_data(data)
    }

    fn fused_bias_residual_layer_norm(
        hidden_states: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        epsilon: f64,
    ) -> FloatTensor<Self> {
        // hidden_states: (batch_size, seq_len, hidden_size), matmul output without bias
        // residual: (batch_size, seq_len, hidden_size)
        // bias, gamma, beta: (hidden_size)
        let hidden_states = hidden_states.to_contiguous();
        let [batch_size, seq_len, hidden_size] = hidden_states.layout().shape().dims();

        let hidden_states = hidden_states
            .as_slice::<f32>()
            .expect("fused layer norm: expected an f32 tensor");
        let residual = residual.to_contiguous();
        let residual = residual
            .as_slice::<f32>()
            .expect("fused layer norm: expected an f32 tensor");
        let bias = bias.to_contiguous();
        let bias = bias
            .as_slice::<f32>()
            .expect("fused layer norm: expected an f32 tensor");
        let gamma = gamma.to_contiguous();
        let gamma = gamma
            .as_slice::<f32>()
            .expect("fused layer norm: expected an f32 tensor");
        let beta = beta.to_contiguous();
        let beta = beta
            .as_slice::<f32>()
            .expect("fused layer norm: expected an f32 tensor");

        assert_eq!(bias.len(), hidden_size);
        assert_eq!(gamma.len(), hidden_size);
        assert_eq!(beta.len(), hidden_size);
        assert_eq!(residual.len(), hidden_states.len());

        let mut out: Vec<f32> = Vec::with_capacity(hidden_states.len());
        let dst = &mut out.spare_capacity_mut()[..hidden_states.len()];

        hidden_states
            .par_chunks(hidden_size)
            .zip(residual.par_chunks(hidden_size))
            .zip(dst.par_chunks_mut(hidden_size))
            .for_each(|((h, r), o)| {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(o.as_mut_ptr().cast::<f32>(), o.len())
                };
                bias_residual_ln_row(h, bias, r, gamma, beta, epsilon as f32, o);
            });
        unsafe {
            out.set_len(hidden_states.len());
        }
        let data = TensorData::new(out, [batch_size, seq_len, hidden_size]);
        FloatTensor::<Flex>::from_data(data)
    }

    fn fused_qkv_attention(
        qkv: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        mask: BoolTensor<Self>,
        heads: usize,
    ) -> FloatTensor<Self> {
        // qkv: (batch_size, seq_len, 3 * hidden_size), one matmul output without bias.
        //      Each token row holds its query, then its key, then its value.
        // bias: (3 * hidden_size)
        // mask: (batch_size, 1, 1, seq_len), true where the token is padding
        let qkv = qkv.to_contiguous();
        let [batch_size, seq_len, three_hidden] = qkv.layout().shape().dims();

        let hidden_size = three_hidden / 3;
        let head_dim = hidden_size / heads;

        let qkv = qkv
            .as_slice::<f32>()
            .expect("fused attention: expected an f32 tensor");
        let bias = bias.to_contiguous();
        let bias = bias
            .as_slice::<f32>()
            .expect("fused attention: expected an f32 tensor");

        let mask = mask.to_contiguous();
        let [mask_batch, a, b, mask_len] = mask.layout().shape().dims();
        assert_eq!((mask_batch, a, b, mask_len), (batch_size, 1, 1, seq_len));
        // 0 at tokens to attend, 1 at tokens to pad
        let mask = mask.bytes();
        assert_eq!(mask.len(), batch_size * seq_len);

        // 1.0 for real tokens, 0.0 for padding and for the padding of each row to `stride`
        // PAD = 16,
        // so stride will be 32 if seq_len is 17 or 31,
        // and 16 for seq_len of 5 or 16
        let stride = seq_len.div_ceil(PAD) * PAD;
        // keep will be 1.0 where we have token to attend, 0.0 elsewhere
        let mut keep = vec![0.0f32; batch_size * stride];
        // inner zip will only work until seq_len, and will drop everything else, which is okay
        // since we only care about setting values to 1.0, where we have valid tokens to attend,
        // other values are already initialized to 0.0
        for (row, tokens) in keep.chunks_mut(stride).zip(mask.chunks(seq_len)) {
            for (k, &byte) in row.iter_mut().zip(tokens) {
                *k = if byte == 0 { 1.0 } else { 0.0 };
            }
        }

        assert_eq!(bias.len(), three_hidden);

        // attention's output: (batch_size, seq_len, hidden_size)
        let out_len = qkv.len() / 3;
        let mut out: Vec<f32> = Vec::with_capacity(out_len);
        let dst = OutPtr(
            std::ptr::NonNull::new(out.spare_capacity_mut().as_mut_ptr())
                .expect("fused attention: empty output"),
        );
        let out_rows = seq_len * hidden_size;
        let scale = (1.0 / (head_dim as f64).sqrt()) as f32;

        // One task per (batch item, head), the scratch buffers are reused by each rayon job
        // Tasks are split by batch item and head, because those are independent
        // But tokens are not, as ever query row needs the key and value of every token
        // so all seq_len tokens of one head stay inside one task
        (0..batch_size * heads)
            .into_par_iter()
            .for_each_init(Scratch::new, |scratch, index| {
                // tasks are like
                // batch 0, head 0
                // batch 0, head 1
                // ...
                // batch 0, head 11 (total 12 heads)
                // batch 1, head 0
                // ...
                // batch 15, head 11 (assuming batch_size of 16)
                let batch = index / heads;
                let head = index % heads;
                // First resize allocates the memory, and then its reused.
                scratch.resize(seq_len, stride, head_dim);
                let Scratch { k, v, scores } = scratch;
                // (seq_len, three_hidden)
                let item =
                    &qkv[batch * seq_len * three_hidden..(batch + 1) * seq_len * three_hidden];
                // (seq_len, hidden_size)
                let o =
                    unsafe { std::slice::from_raw_parts_mut(dst.at(batch * out_rows), out_rows) };

                attention_head(
                    item,
                    k,
                    v,
                    bias,
                    &keep[batch * stride..(batch + 1) * stride],
                    hidden_size,
                    head_dim,
                    head,
                    scale,
                    scores,
                    o,
                );
            });
        unsafe {
            out.set_len(out_len);
        }
        let data = TensorData::new(out, [batch_size, seq_len, hidden_size]);
        FloatTensor::<Flex>::from_data(data)
    }
}

pub fn fused_bias_gelu(hidden_states: Tensor<3>, bias: Tensor<1>) -> Tensor<3> {
    Tensor::<3>::from_dispatch(<Dispatch as MyOps>::fused_bias_gelu(
        hidden_states.into_dispatch(),
        bias.into_dispatch(),
    ))
}

pub fn fused_bias_residual_layer_norm(
    hidden_states: Tensor<3>,
    bias: Tensor<1>,
    residual: Tensor<3>,
    gamma: Tensor<1>,
    beta: Tensor<1>,
    epsilon: f64,
) -> Tensor<3> {
    Tensor::<3>::from_dispatch(<Dispatch as MyOps>::fused_bias_residual_layer_norm(
        hidden_states.into_dispatch(),
        bias.into_dispatch(),
        residual.into_dispatch(),
        gamma.into_dispatch(),
        beta.into_dispatch(),
        epsilon,
    ))
}

pub fn fused_qkv_attention(
    qkv: Tensor<3>,
    bias: Tensor<1>,
    mask: Tensor<4, burn::tensor::Bool>,
    heads: usize,
) -> Tensor<3> {
    Tensor::<3>::from_dispatch(<Dispatch as MyOps>::fused_qkv_attention(
        qkv.into_dispatch(),
        bias.into_dispatch(),
        mask.into_dispatch(),
        heads,
    ))
}

#[inline(always)]
fn exp_vec<S: Simd>(x: Vector<S, f32>) -> Vector<S, f32> {
    // Clamped at -87: exp(-87) is the smallest normal f32. Lower inputs would
    // produce denormals, which the CPU handles very slowly, and their weights
    // are far too small to change a normalised result
    let x = x.max((-87.0f32).splat::<S>()).min(89.0f32.splat::<S>());
    let n = (x * std::f32::consts::LOG2_E.splat::<S>()).round_to_int_unchecked();
    let nf = n.to_float();
    // ln 2 in two parts, so that `nf * high` is exact
    let r = x - nf * 0.693_359_4f32.splat::<S>() - nf * (-2.121_944_4e-4f32).splat::<S>();

    let mut p = 1.987_569_1e-4f32.splat::<S>();
    p = p.mul_add(r, 1.398_199_9e-3f32.splat::<S>());
    p = p.mul_add(r, 8.333_452e-3f32.splat::<S>());
    p = p.mul_add(r, 4.166_579_6e-2f32.splat::<S>());
    p = p.mul_add(r, 1.666_666_6e-1f32.splat::<S>());
    p = p.mul_add(r, 0.5f32.splat::<S>());
    let y = p.mul_add(r * r, r) + 1.0f32.splat::<S>();

    // 2^n, as two factors so that neither exponent field can overflow
    let n1 = n >> 1;
    let n2 = n - n1;
    let bias = 127i32.splat::<S>();
    let s1 = ((n1 + bias) << 23).reinterpret::<f32>();
    let s2 = ((n2 + bias) << 23).reinterpret::<f32>();
    y * s1 * s2
}

// The kernel handles ROWS query rows at a time, so that several
// independent multiply-adds are in flight on every clock
const ROWS: usize = 4;

// Rows of scores and keep are padded to a multiple of this, so the
// softmax only ever works on whole vectors. The padding holds -inf scores
// and a keep of 0, which contribute nothing
const PAD: usize = 16;

// Per-thread scratch space for the attention kernel
struct Scratch {
    // Keys of one head with the bias added: [seq_len, head_dim]
    k: Vec<f32>,
    // Values of one head with the bias added: [seq_len, head_dim]
    v: Vec<f32>,
    // Attention weights of ROWS rows: [ROWS, stride]
    scores: Vec<f32>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            scores: Vec::new(),
        }
    }

    // Sizes the buffers for seq_len tokens; stride is seq_len rounded up to PAD.
    fn resize(&mut self, seq_len: usize, stride: usize, head_dim: usize) {
        self.k.resize(seq_len * head_dim, 0.0);
        self.v.resize(seq_len * head_dim, 0.0);
        self.scores.resize(ROWS * stride, 0.0);
        for row in self.scores.chunks_mut(stride) {
            row[seq_len..].fill(f32::NEG_INFINITY);
        }
    }
}

// Attention for one head of one batch item
#[with_simd]
fn attention_head<S: Simd>(
    qkv: &[f32],   // (seq_len, 3 * hidden_size)
    k: &mut [f32], // (seq_len, head_dim)
    v: &mut [f32], // (seq_len, head_dim)
    bias: &[f32],  // (3 * hidden_size)
    keep: &[f32],  // (stride) 1.0 for real tokens, 0.0 for padding
    hidden_size: usize,
    head_dim: usize,
    head: usize,        // index of head (0-11 for 12 heads)
    scale: f32,         // 1 / sqrt(head_dim)
    scores: &mut [f32], // (ROWS, stride)
    out: &mut [f32],    // (seq_len, hidden_size), only this head's columns are written
) {
    // Let's assume avx2, so 8 lanes
    let lanes = f32::lanes::<S>();
    // 4 for head_dim = 32 (hidden_size=384, num_heads=12)
    let per_vec = head_dim / lanes;
    // 1152
    let row = 3 * hidden_size;
    let seq_len = k.len() / head_dim;
    let stride = keep.len();
    // qkv is structured as
    // [q_head0, q_head1, ... q_head11, k_head0, k_head1, ...k_head11, v_head0, v_head1, ...v_head11]
    let q_off = head * head_dim;
    let k_off = hidden_size + q_off;
    let v_off = 2 * hidden_size + q_off;

    // Keys and values of this head with the bias added, once per head
    // runs for 0, 1, ... seq_len - 1
    for (token, (kr, vr)) in k
        .chunks_exact_mut(head_dim)
        .zip(v.chunks_exact_mut(head_dim))
        .enumerate()
    {
        // start of current token, 0th token starts at 0, 1st starts at 1152
        let token_row = &qkv[token * row..];

        // Runs for 0, 1, 2 and 3
        for i in 0..per_vec {
            // d would be 0, 8, 16, 24 handling all the 32 numbers in 4 iterations
            let d = i * lanes;
            (Vector::<S, f32>::load(&token_row[k_off + d..])
                + Vector::<S, f32>::load(&bias[k_off + d..]))
            .store(&mut kr[d..]);
            (Vector::<S, f32>::load(&token_row[v_off + d..])
                + Vector::<S, f32>::load(&bias[v_off + d..]))
            .store(&mut vr[d..]);
        }
    }

    // Now k and v hold actual keys and values with bias added
    let mut s = 0;
    while s < seq_len {
        let rows = if s + ROWS <= seq_len { ROWS } else { 1 };
        // qkv from the block's first token row to the end of the batch item
        let qkv_rows = &qkv[s * row..];
        let out_rows = &mut out[s * hidden_size..(s + rows) * hidden_size];
        let scores = &mut scores[..rows * stride];

        // The queries are held in registers which need the width of a head at compile time
        // A head is 2, 4, 8 or 16 vectors wide on the usual SIMD widths and 32 without SIMD
        macro_rules! block {
            ($r:expr, $nv:literal) => {
                attention_rows::<S, $r, $nv>(
                    qkv_rows,
                    k,
                    v,
                    bias,
                    keep,
                    hidden_size,
                    head_dim,
                    head,
                    scale,
                    scores,
                    out_rows,
                )
            };
        }

        if rows == ROWS {
            match per_vec {
                2 => block!(ROWS, 2),
                4 => block!(ROWS, 4),
                8 => block!(ROWS, 8),
                16 => block!(ROWS, 16),
                32 => block!(ROWS, 32),
                n => panic!(
                    "fused attention: a head of {head_dim} numbers is {n} vectors wide here, which is not supported"
                ),
            }
        } else {
            match per_vec {
                2 => block!(1, 2),
                4 => block!(1, 4),
                8 => block!(1, 8),
                16 => block!(1, 16),
                32 => block!(1, 32),
                n => panic!(
                    "fused attention: a head of {head_dim} numbers is {n} vectors wide here, which is not supported"
                ),
            }
        }
        s += rows;
    }
}

// Replaces one padded row of scores with exp(score - max) for the real
// tokens and 0 everywhere else
// returns 1 / sum, so we can do full softmax later
#[inline(always)]
fn softmax_row<S: Simd>(scores: &mut [f32], keep: &[f32]) -> f32 {
    let lanes = f32::lanes::<S>();
    let mut max = f32::NEG_INFINITY;
    for c in (0..scores.len()).step_by(lanes) {
        max = max.max(Vector::<S, f32>::load(&scores[c..]).reduce_max());
    }
    // A row with no real token would give NaN
    // give it zeros instead
    if max == f32::NEG_INFINITY {
        scores.fill(0.0);
        return 1.0;
    }

    let max_v = max.splat::<S>();
    let mut acc = 0.0f32.splat::<S>();
    for c in (0..scores.len()).step_by(lanes) {
        let e = exp_vec(Vector::<S, f32>::load(&scores[c..]) - max_v)
            * Vector::<S, f32>::load(&keep[c..]);
        acc += e;
        e.store(&mut scores[c..]);
    }
    1.0 / acc.reduce_add()
}

// Attention for R consecutive query rows of one head
// Here, it calculates attention for 4 tokens or 1 in case of leftovers
#[inline(always)]
fn attention_rows<S: Simd, const R: usize, const NV: usize>(
    qkv: &[f32],  // from the block's first token row to the end of the batch item
    k: &[f32],    // (seq_len, head_dim)
    v: &[f32],    // (seq_len, head_dim)
    bias: &[f32], // (3 * hidden_size)
    keep: &[f32], // (stride)
    hidden_size: usize,
    head_dim: usize,
    head: usize, // head index
    scale: f32,
    scores: &mut [f32], // (R * stride), where stride is seq_len rounded up to a multiple of 16
    out: &mut [f32],    // (R * hidden_size)
) {
    // for avx2, it's 8
    let lanes = f32::lanes::<S>();
    // 1152 for hidden_size of 384
    let row = 3 * hidden_size;
    let stride = keep.len();

    let q_off = head * head_dim;

    // Queries of these rows with the bias added
    let q: [[Vector<S, f32>; NV]; R] = std::array::from_fn(|r| {
        // Runs for 0, 1, 2 and 3 for R = 4
        // Get the starting point of target token's qkv
        let s_row = &qkv[r * row..];
        std::array::from_fn(|i| {
            // Runs for 0, 1, 2 and 3 for NV = 4
            // d would be 0, 8, 16 and 24 covering every float of the head
            let d = i * lanes;
            Vector::<S, f32>::load(&s_row[q_off + d..]) + Vector::<S, f32>::load(&bias[q_off + d..])
        })
    });

    // scores[r, t] = q_r dot k_t * scale or -inf for padding
    // Runs for 0, 1, ..., seq_len - 1 (all the tokens) giving 32 floats as k_row (head_dim = 32)
    for (token, k_row) in k.chunks_exact(head_dim).enumerate() {
        let mut acc = std::array::from_fn::<Vector<S, f32>, R, _>(|_| 0.0f32.splat::<S>());
        // Runs for 0, 1, 2 and 3 giving 8 floats per iteration
        for (kv, i) in k_row.chunks_exact(lanes).zip(0..NV) {
            let kv = Vector::<S, f32>::load(kv);
            // Calculates dot product of all the R queries with this key
            for r in 0..R {
                acc[r] = q[r][i].mul_add(kv, acc[r]);
            }
        }
        for r in 0..R {
            scores[r * stride + token] = if keep[token] == 0.0 {
                f32::NEG_INFINITY
            } else {
                // dot product is reduced to actual float values and multiplied with scale
                acc[r].reduce_add() * scale
            };
        }
    }
    // Now every float upto seq_len in scores contain the attention score according to all the tokens

    // score loop handled everything upto seq_len
    // so filling the scores in columns seq_len..stride with negative infinity
    // as we earlier padded the whole thing to multiple of 16 for efficiency purposes (so we don't have to handle leftovers)
    let seq_len = k.len() / head_dim;
    for r in 0..R {
        scores[r * stride + seq_len..(r + 1) * stride].fill(f32::NEG_INFINITY);
    }

    // softmax of each row
    let mut inv_sum = [0.0f32; R];
    for r in 0..R {
        inv_sum[r] = softmax_row::<S>(&mut scores[r * stride..(r + 1) * stride], keep);
    }

    // out[r, head] = (sum over t of scores[r, t] * v_t) / sum
    // Runs for 0, 1, 2 and 3
    for i in 0..NV {
        // 0, 8, 16 and 24
        let d = i * lanes;
        // array of 4 vectors each with 8 floats
        let mut acc = std::array::from_fn::<Vector<S, f32>, R, _>(|_| 0.0f32.splat::<S>());
        // Runs for 0, 1, ..., seq_len - 1 passing 32 floats as v_row each iteration
        for (token, v_row) in v.chunks_exact(head_dim).enumerate() {
            // load 8 floats
            let vv = Vector::<S, f32>::load(&v_row[d..]);
            for r in 0..R {
                acc[r] = scores[r * stride + token].splat::<S>().mul_add(vv, acc[r]);
            }
        }
        for r in 0..R {
            (acc[r] * inv_sum[r].splat::<S>()).store(&mut out[r * hidden_size + q_off + d..]);
        }
    }
}
