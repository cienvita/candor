//! Candor core: directions, weight edits and statistics.
//!
//! Pure maths, no I/O and no dependencies. Inputs and outputs are `f32`, the
//! type the weights and activations are stored in; arithmetic is done in `f64`.
//!
//! Conventions (DESIGN.md section 3): a weight matrix `W` writes to the
//! residual stream and has shape `d_out x d_in`, so a direction in the residual
//! stream has length `d_out`.
//!
//! Sources, cited again at each algorithm:
//! - Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single
//!   Direction", arXiv:2406.11717
//! - Lai 2025a, "Projected Abliteration",
//!   huggingface.co/blog/grimjim/projected-abliteration
//! - Lai 2025b, "Norm-Preserving Biprojected Abliteration",
//!   huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration

#![forbid(unsafe_code)]

pub mod direction;
pub mod edit;
mod error;
mod matrix;
pub mod stats;
mod vector;

pub use error::{Error, Result};
pub use matrix::Matrix;
pub use vector::Unit;
