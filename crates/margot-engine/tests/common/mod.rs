pub mod batch;
pub mod multi_wave;

use margot_engine::PipelineOptions;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

pub struct Directory(pub PathBuf);
impl Directory {
    pub fn create() -> Self {
        let path = std::env::temp_dir().join(format!(
            "margot-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    pub fn options(&self) -> PipelineOptions {
        PipelineOptions {
            checkpoint_dir: Some(self.0.clone()),
            ..Default::default()
        }
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
