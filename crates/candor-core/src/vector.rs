use crate::error::{Error, Result};

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

pub(crate) fn norm(a: &[f32]) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn norm64(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// A vector of length 1: the `r^` of DESIGN.md section 3.2.
#[derive(Debug, Clone, PartialEq)]
pub struct Unit(Vec<f32>);

impl Unit {
    /// Normalizes `v`. Fails if it is zero or not finite.
    pub fn new(v: &[f32]) -> Result<Self> {
        Self::from_f64(v.iter().map(|&x| x as f64).collect())
    }

    pub(crate) fn from_f64(v: Vec<f64>) -> Result<Self> {
        let n = norm64(&v);
        if !n.is_finite() {
            return Err(Error::NonFinite);
        }
        if n == 0.0 {
            return Err(Error::ZeroVector);
        }
        Ok(Unit(v.iter().map(|x| (x / n) as f32).collect()))
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
