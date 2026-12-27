//! Weight edits that remove a direction from what a matrix writes to the
//! residual stream (DESIGN.md section 3.4).

use crate::error::{check_len, Error, Result};
use crate::matrix::Matrix;
use crate::vector::Unit;

fn check_alpha(alpha: f32) -> Result<()> {
    if alpha.is_finite() {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

/// Plain directional ablation: `W' = W - alpha * r^ (r^T W)`.
///
/// Arditi et al. 2024, section 4.1 (weight orthogonalization), with a strength
/// `alpha`; `alpha = 1` gives `r^T W' = 0`.
pub fn ablate_plain(w: &Matrix, r: &Unit, alpha: f32) -> Result<Matrix> {
    check_alpha(alpha)?;
    let a = w.left_mul(r.as_slice())?;
    let mut out = w.clone();
    for (i, &ri) in r.as_slice().iter().enumerate() {
        let c = alpha as f64 * ri as f64;
        for (x, &aj) in out.row_mut(i).iter_mut().zip(&a) {
            *x = (*x as f64 - c * aj) as f32;
        }
    }
    Ok(out)
}

/// A rank-1 update `W' = W + scale * B A`, the form a LoRA adapter stores.
#[derive(Debug, Clone, PartialEq)]
pub struct RankOne {
    /// `B`, `d_out x 1`.
    pub b: Vec<f32>,
    /// `A`, `1 x d_in`.
    pub a: Vec<f32>,
}

impl RankOne {
    /// The plain ablation of `W` as a rank-1 update: `B = -alpha * r^` and
    /// `A = r^T W`. Rewriting Arditi et al.'s edit this way is exact, which is
    /// why a trial can be run as an adapter (DESIGN.md section 3.4).
    ///
    /// `A` depends on `W`, so it must be computed from the same weights the
    /// adapter is applied to.
    pub fn plain(w: &Matrix, r: &Unit, alpha: f32) -> Result<Self> {
        check_alpha(alpha)?;
        let a = w.left_mul(r.as_slice())?;
        Ok(RankOne {
            b: r.as_slice().iter().map(|&x| -alpha * x).collect(),
            a: a.iter().map(|&x| x as f32).collect(),
        })
    }

    /// `W + scale * B A`.
    pub fn apply(&self, w: &Matrix, scale: f32) -> Result<Matrix> {
        check_len(w.rows(), self.b.len())?;
        check_len(w.cols(), self.a.len())?;
        let mut out = w.clone();
        for (i, &bi) in self.b.iter().enumerate() {
            let c = scale as f64 * bi as f64;
            for (x, &aj) in out.row_mut(i).iter_mut().zip(&self.a) {
                *x = (*x as f64 + c * aj as f64) as f32;
            }
        }
        Ok(out)
    }
}

/// Norm-preserving ablation, Lai 2025b: scale every row of `W` to length 1,
/// ablate `r^` from that matrix, scale every row to length 1 again, then give
/// each row back its original length.
///
/// With `D` the original row lengths and `N` the row lengths after ablation:
/// `W' = D N^-1 (I - alpha r^ r^T) D^-1 W`. Unlike the plain edit this is not
/// rank 1, and `r^T W'` is small but not zero.
///
/// A row that is all zeros stays zero. A row that the ablation removes
/// entirely has no direction left to rescale and also becomes zero; that is
/// the one case where a row's length is not kept.
pub fn ablate_norm_preserving(w: &Matrix, r: &Unit, alpha: f32) -> Result<Matrix> {
    check_alpha(alpha)?;
    check_len(w.rows(), r.len())?;
    let r = r.as_slice();
    let lengths: Vec<f64> = (0..w.rows())
        .map(|i| w.row(i).iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt())
        .collect();

    // p = r^T (D^-1 W)
    let mut p = vec![0.0f64; w.cols()];
    for (i, &d) in lengths.iter().enumerate() {
        if d > 0.0 {
            let c = r[i] as f64 / d;
            for (pj, &x) in p.iter_mut().zip(w.row(i)) {
                *pj += c * x as f64;
            }
        }
    }

    let mut out = Matrix::zeros(w.rows(), w.cols());
    let mut v = vec![0.0f64; w.cols()];
    for (i, &d) in lengths.iter().enumerate() {
        if d == 0.0 {
            continue;
        }
        let c = alpha as f64 * r[i] as f64;
        for ((vj, &x), &pj) in v.iter_mut().zip(w.row(i)).zip(&p) {
            *vj = x as f64 / d - c * pj;
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 0.0 {
            let s = d / n;
            for (o, &vj) in out.row_mut(i).iter_mut().zip(&v) {
                *o = (vj * s) as f32;
            }
        }
    }
    Ok(out)
}
