#![forbid(unsafe_code)]
//! Immutable two-occasion cohort and fold-local access to the declared histories.
mod cohort;
mod factors;
pub mod multi_wave;
pub use cohort::*;
pub use factors::*;
pub use multi_wave::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataError(pub &'static str);
impl std::fmt::Display for DataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for DataError {}
type Result<T> = std::result::Result<T, DataError>;
