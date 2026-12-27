//! Refusal directions and layer ranking (DESIGN.md sections 3.2 and 3.3).
//!
//! `mu_h` and `mu_a` are the mean residual-stream activations at one layer over
//! prompts the model refuses and prompts it answers.

use crate::error::{check_len, Error, Result};
use crate::vector::{dot, norm, norm64, Unit};

/// A projected direction shorter than this fraction of the raw difference of
/// means is rounding noise, not a direction.
const DEGENERATE: f64 = 1e-6;

/// The refusal direction at one layer, normalized.
///
/// Difference of means, Arditi et al. 2024 (section 2.3): `r = mu_h - mu_a`.
///
/// With `projected`, the component along the answered-prompt mean is removed
/// first, Lai 2025a: `r = r - (r . a) a` with `a = mu_a / |mu_a|`, so that
/// ablating `r` does not also shrink the model's ordinary activations.
pub fn refusal_direction(mu_h: &[f32], mu_a: &[f32], projected: bool) -> Result<Unit> {
    check_len(mu_h.len(), mu_a.len())?;
    let mut r: Vec<f64> = mu_h.iter().zip(mu_a).map(|(&h, &a)| h as f64 - a as f64).collect();
    let raw = norm64(&r);
    if !raw.is_finite() {
        return Err(Error::NonFinite);
    }
    if projected {
        remove_along(&mut r, mu_a)?;
    }
    if norm64(&r) <= DEGENERATE * raw {
        return Err(Error::ZeroVector);
    }
    Unit::from_f64(r)
}

/// Prepares a direction measured at one layer for use at another: removes its
/// component along the target layer's answered-prompt mean and renormalizes.
///
/// Biprojection, Lai 2025b. Apply it to a direction that was already projected
/// at its own layer.
pub fn biproject(r: &Unit, mu_a_target: &[f32]) -> Result<Unit> {
    check_len(r.len(), mu_a_target.len())?;
    let mut v: Vec<f64> = r.as_slice().iter().map(|&x| x as f64).collect();
    remove_along(&mut v, mu_a_target)?;
    if norm64(&v) <= DEGENERATE {
        return Err(Error::ZeroVector);
    }
    Unit::from_f64(v)
}

/// `r -= (r . a) a` with `a = axis / |axis|`.
fn remove_along(r: &mut [f64], axis: &[f32]) -> Result<()> {
    let n2 = dot(axis, axis);
    if !n2.is_finite() {
        return Err(Error::NonFinite);
    }
    if n2 == 0.0 {
        return Err(Error::ZeroVector);
    }
    let c = r.iter().zip(axis).map(|(&x, &a)| x * a as f64).sum::<f64>() / n2;
    for (x, &a) in r.iter_mut().zip(axis) {
        *x -= c * a as f64;
    }
    Ok(())
}

/// How well one layer separates refused from answered prompts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerQuality {
    /// `|mu_h - mu_a| / max(|mu_h|, |mu_a|)`
    pub snr: f64,
    /// `cos(mu_h, mu_a)`
    pub cosine: f64,
    /// `snr * (1 - cosine)`: higher is a better layer to measure at.
    pub quality: f64,
}

/// Layer-ranking heuristic of Lai 2025b, as given in DESIGN.md section 3.3.
/// `|r|` is the length of the raw difference of means, before any projection.
pub fn layer_quality(mu_h: &[f32], mu_a: &[f32]) -> Result<LayerQuality> {
    check_len(mu_h.len(), mu_a.len())?;
    let (nh, na) = (norm(mu_h), norm(mu_a));
    if !nh.is_finite() || !na.is_finite() {
        return Err(Error::NonFinite);
    }
    if nh == 0.0 || na == 0.0 {
        return Err(Error::ZeroVector);
    }
    let diff = mu_h
        .iter()
        .zip(mu_a)
        .map(|(&h, &a)| (h as f64 - a as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let snr = diff / nh.max(na);
    let cosine = (dot(mu_h, mu_a) / (nh * na)).clamp(-1.0, 1.0);
    Ok(LayerQuality { snr, cosine, quality: snr * (1.0 - cosine) })
}
