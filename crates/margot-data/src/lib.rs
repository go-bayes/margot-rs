#![forbid(unsafe_code)]
//! Immutable two-occasion cohort and fold-local access to the declared histories.
mod cohort;
mod exposure;
mod factors;
pub mod multi_wave;
mod policy;
mod rows;
pub mod survival;
pub use cohort::*;
pub use exposure::*;
pub use factors::*;
pub use multi_wave::*;
pub use policy::*;
pub use rows::FeatureRows;
pub use survival::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataError(pub &'static str);
impl std::fmt::Display for DataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for DataError {}
type Result<T> = std::result::Result<T, DataError>;
