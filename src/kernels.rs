use burn::{
    Tensor,
    backend::{Backend, Dispatch, Flex, backend_extension, tensor::FloatTensor},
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
}

/// Coefficients of the erf polynomial, highest power of v first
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

#[with_simd]
fn bias_gelu_row<S: Simd>(row: &[f32], bias: &[f32], out: &mut [f32]) {
    let lanes = f32::lanes::<S>();
    let chunks = row
        .chunks_exact(lanes)
        .zip(bias.chunks_exact(lanes))
        .zip(out.chunks_exact_mut(lanes));
    for ((r, b), o) in chunks {
        let x = Vector::<S, f32>::load(r) + Vector::<S, f32>::load(b);
        gelu(x).store(o);
    }
    let done = row.len() / lanes * lanes;
    for i in done..row.len() {
        out[i] = gelu_scalar(row[i] + bias[i]);
    }
}

impl MyOps for Flex {
    fn fused_bias_gelu(
        hidden_states: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        // hidden_states: (batch_size, seq_len, intermediate_size)
        // bias: (intermediate_size)
        let hidden_states = hidden_states.to_contiguous();
        let [batch_size, seq_len, intermediate_size] = hidden_states.layout().shape().dims();
        let hidden_states = hidden_states
            .as_slice::<f32>()
            .expect("double: expected an f32 tensor");
        let bias = bias.to_contiguous();
        let bias = bias
            .as_slice::<f32>()
            .expect("double: expected an f32 tensor");

        assert_eq!(bias.len(), intermediate_size);
        let mut out: Vec<f32> = Vec::with_capacity(hidden_states.len());
        let dst = out.spare_capacity_mut();

        hidden_states
            .par_chunks(intermediate_size)
            .zip(dst.par_chunks_mut(intermediate_size))
            .for_each(|(row, o)| {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(o.as_mut_ptr().cast::<f32>(), o.len())
                };
                bias_gelu_row(row, bias, o);
            });
        unsafe {
            out.set_len(hidden_states.len());
        }
        let data = TensorData::new(out, [batch_size, seq_len, intermediate_size]);
        FloatTensor::<Flex>::from_data(data)
    }
}

pub fn fused_bias_gelu(hidden_states: Tensor<3>, bias: Tensor<1>) -> Tensor<3> {
    Tensor::<3>::from_dispatch(<Dispatch as MyOps>::fused_bias_gelu(
        hidden_states.into_dispatch(),
        bias.into_dispatch(),
    ))
}
