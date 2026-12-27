use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Two inputs that must have the same length do not.
    DimensionMismatch { expected: usize, found: usize },
    /// A vector that must be normalized (or projected onto) has no length,
    /// for example a refusal direction when both means are equal.
    ZeroVector,
    /// An input holds NaN or infinity.
    NonFinite,
    /// A parameter is outside its allowed range.
    InvalidParameter(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Error::ZeroVector => write!(f, "vector has zero length"),
            Error::NonFinite => write!(f, "input holds NaN or infinity"),
            Error::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn check_len(expected: usize, found: usize) -> Result<()> {
    if expected == found {
        Ok(())
    } else {
        Err(Error::DimensionMismatch { expected, found })
    }
}
