#![doc = include_str!("../README.md")]

pub mod acts;
pub mod backend;
mod lanes;
pub mod matmul;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod ops;
pub mod packed;
mod portable;
pub mod q4;
pub mod q8;
pub mod reference;

pub use acts::{ActsView, QuantActs, quantize_group};
pub use backend::Backend;
pub use matmul::{
    matmul, matmul_gather, matmul_gather_par, matmul_panels, matmul_par, matmul_q8, matmul_q8_panels, matmul_q8_par,
};
pub use packed::{NR, PackedQ4};
pub use q4::{Q4Error, Q4Matrix, ScaleDtype, Scales};
pub use q8::{PackedQ8, Q8Rows};
