use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cluely_core::pipeline::Pipeline;
use cluely_core::store::Store;
use cluely_core::transcribe::Transcriber;

pub struct ActiveSession {
    pub session_id: i64,
    pub pipeline: Pipeline,
}

pub struct AppState {
    pub store: Arc<Mutex<Store>>,
    pub models_dir: PathBuf,
    /// Loaded on the first Start and kept for the life of the app (loading takes a few seconds).
    pub transcriber: Mutex<Option<Arc<Mutex<dyn Transcriber>>>>,
    pub active: Mutex<Option<ActiveSession>>,
}
