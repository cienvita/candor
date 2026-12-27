//! Statistics over activations (DESIGN.md section 3.1).

use crate::error::{check_len, Error, Result};

/// Running mean of activation vectors.
///
/// Uses the incremental update of Welford (1962), "Note on a method for
/// calculating corrected sums of squares and products": `mean += (x - mean) / n`.
/// It never forms a large sum, so precision does not fall as samples are added.
/// Lai 2025b reports that means accumulated in bf16 were not precise enough;
/// DESIGN.md asks for f32, and we keep the state in f64, which costs nothing
/// at this size, and return f32.
#[derive(Debug, Clone)]
pub struct RunningMean {
    n: u64,
    mean: Vec<f64>,
}

impl RunningMean {
    pub fn new(dim: usize) -> Self {
        RunningMean { n: 0, mean: vec![0.0; dim] }
    }

    /// Adds one sample. A sample holding NaN or infinity is rejected and
    /// leaves the mean unchanged.
    pub fn push(&mut self, x: &[f32]) -> Result<()> {
        check_len(self.mean.len(), x.len())?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.n += 1;
        let n = self.n as f64;
        for (m, &v) in self.mean.iter_mut().zip(x) {
            *m += (v as f64 - *m) / n;
        }
        Ok(())
    }

    pub fn count(&self) -> u64 {
        self.n
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// The mean so far; all zeros before the first sample.
    pub fn mean(&self) -> Vec<f32> {
        self.mean.iter().map(|&m| m as f32).collect()
    }
}

/// Winsorizes one activation vector in place: finds the `q` quantile of the
/// absolute values (linear interpolation between ranks) and clamps every
/// element to `[-t, t]`. Returns the threshold `t`.
///
/// Lai 2025b clips at `q = 0.995` before taking means, and needed it for
/// Gemma 3 but not for Mistral Nemo, so callers make it optional.
pub fn winsorize(x: &mut [f32], q: f64) -> Result<f32> {
    if !(q > 0.0 && q <= 1.0) {
        return Err(Error::InvalidParameter("winsorize quantile must be in (0, 1]"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    if x.is_empty() {
        return Ok(0.0);
    }
    let mut mags: Vec<f32> = x.iter().map(|v| v.abs()).collect();
    mags.sort_unstable_by(f32::total_cmp);
    let pos = q * (mags.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    let t = (mags[lo] as f64 + (mags[hi] as f64 - mags[lo] as f64) * frac) as f32;
    for v in x.iter_mut() {
        *v = v.clamp(-t, t);
    }
    Ok(t)
}
