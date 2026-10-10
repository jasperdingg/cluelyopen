//! Commands and events exposed to the UI.

use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};

use cluely_core::capture::CpalSource;
use cluely_core::lock;
use cluely_core::models::{self, WHISPER_MODEL};
use cluely_core::pipeline::{AudioSource, Pipeline, PipelineDeps, PipelineSink};
use cluely_core::transcribe::{Transcriber, WhisperTranscriber};
use cluely_core::types::{now_ms, Mode, Preview, Segment, Session, Source};
use cluely_core::vad::{SileroDetector, SpeechDetector};

use crate::state::{ActiveSession, AppState};
use crate::tray;

type CmdResult<T> = Result<T, String>;

fn to_msg(e: anyhow::Error) -> String {
    format!("{e:#}")
}

#[derive(Serialize, Clone)]
pub struct ModelStatus {
    pub installed: bool,
    pub file_name: String,
    pub size: u64,
}

#[derive(Serialize, Clone)]
pub struct RecordingState {
    pub session_id: Option<i64>,
    pub paused: bool,
}

/// Forwards pipeline output to the webview.
struct TauriSink {
    app: AppHandle,
}

impl PipelineSink for TauriSink {
    fn on_segment(&self, segment: &Segment) {
        let _ = self.app.emit("segment", segment);
    }

    fn on_removed(&self, ids: &[i64]) {
        let _ = self.app.emit("segments_removed", ids);
    }

    fn on_warning(&self, message: &str) {
        log::warn!("{message}");
        let _ = self.app.emit("capture_warning", message);
    }

    fn on_preview(&self, preview: &Preview) {
        let _ = self.app.emit("partial", preview);
    }
}

#[tauri::command]
pub fn model_status(state: State<'_, AppState>) -> ModelStatus {
    ModelStatus {
        installed: models::is_installed(&state.models_dir, &WHISPER_MODEL),
        file_name: WHISPER_MODEL.file_name.to_string(),
        size: WHISPER_MODEL.size,
    }
}

#[tauri::command]
pub async fn download_model(app: AppHandle) -> CmdResult<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let mut last_percent = u64::MAX;
        models::download(&state.models_dir, &WHISPER_MODEL, |downloaded, total| {
            // Emit once per percent, not once per 64 KB read.
            let percent = downloaded * 100 / total.max(1);
            if percent != last_percent {
                last_percent = percent;
                let _ = app.emit("model_progress", serde_json::json!({ "downloaded": downloaded, "total": total }));
            }
        })
        .map(|_| ())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(to_msg)
}

#[tauri::command]
pub async fn start_session(app: AppHandle, mode: Mode, in_person: bool) -> CmdResult<Session> {
    tauri::async_runtime::spawn_blocking(move || start_blocking(&app, mode, in_person))
        .await
        .map_err(|e| e.to_string())?
        .map_err(to_msg)
}

fn start_blocking(app: &AppHandle, mode: Mode, in_person: bool) -> Result<Session> {
    let state = app.state::<AppState>();
    let mut active = lock(&state.active);
    if active.is_some() {
        bail!("a session is already recording");
    }
    let transcriber = ensure_transcriber(&state)?;
    let session = lock(&state.store).create_session(mode, in_person, now_ms())?;

    let sources: Vec<Box<dyn AudioSource>> = if in_person {
        vec![Box::new(CpalSource::new(Source::Room))]
    } else {
        vec![Box::new(CpalSource::new(Source::Me)), Box::new(CpalSource::new(Source::Them))]
    };
    let deps = PipelineDeps {
        store: state.store.clone(),
        transcriber,
        detector_factory: Box::new(|| -> Result<Box<dyn SpeechDetector>> {
            Ok(Box::new(SileroDetector::new()?) as Box<dyn SpeechDetector>)
        }),
        sink: Arc::new(TauriSink { app: app.clone() }),
    };
    let pipeline = match Pipeline::start(session.id, sources, deps) {
        Ok(p) => p,
        Err(e) => {
            let _ = lock(&state.store).end_session(session.id, now_ms());
            return Err(e);
        }
    };
    *active = Some(ActiveSession { session_id: session.id, pipeline });
    drop(active);

    tray::set_recording(app, true);
    let _ = app.emit("recording_state", RecordingState { session_id: Some(session.id), paused: false });
    Ok(session)
}

fn ensure_transcriber(state: &AppState) -> Result<Arc<Mutex<dyn Transcriber>>> {
    let mut slot = lock(&state.transcriber);
    if let Some(t) = slot.as_ref() {
        return Ok(t.clone());
    }
    if !models::is_installed(&state.models_dir, &WHISPER_MODEL) {
        bail!("the speech model isn't downloaded yet");
    }
    let path = models::model_path(&state.models_dir, &WHISPER_MODEL);
    let loaded: Arc<Mutex<dyn Transcriber>> = Arc::new(Mutex::new(WhisperTranscriber::load(&path, "en")?));
    *slot = Some(loaded.clone());
    Ok(loaded)
}

#[tauri::command]
pub fn pause_session(app: AppHandle, state: State<'_, AppState>) -> CmdResult<()> {
    set_paused(&app, &state, true)
}

#[tauri::command]
pub fn resume_session(app: AppHandle, state: State<'_, AppState>) -> CmdResult<()> {
    set_paused(&app, &state, false)
}

fn set_paused(app: &AppHandle, state: &AppState, paused: bool) -> CmdResult<()> {
    let active = lock(&state.active);
    let Some(session) = active.as_ref() else {
        return Err("no session is recording".into());
    };
    if paused {
        session.pipeline.pause();
    } else {
        session.pipeline.resume();
    }
    let _ = app.emit("recording_state", RecordingState { session_id: Some(session.session_id), paused });
    Ok(())
}

#[tauri::command]
pub async fn stop_session(app: AppHandle) -> CmdResult<()> {
    tauri::async_runtime::spawn_blocking(move || stop_active(&app))
        .await
        .map_err(|e| e.to_string())?
        .map_err(to_msg)
}

/// Stops the recording session, if any, after its last chunks are transcribed. Also called on app exit.
pub fn stop_active(app: &AppHandle) -> Result<()> {
    let state = app.state::<AppState>();
    let Some(session) = lock(&state.active).take() else {
        return Ok(());
    };
    session.pipeline.stop();
    lock(&state.store).end_session(session.session_id, now_ms())?;
    tray::set_recording(app, false);
    let _ = app.emit("recording_state", RecordingState { session_id: None, paused: false });
    Ok(())
}

#[tauri::command]
pub fn recording_state(state: State<'_, AppState>) -> RecordingState {
    match lock(&state.active).as_ref() {
        Some(s) => RecordingState { session_id: Some(s.session_id), paused: s.pipeline.is_paused() },
        None => RecordingState { session_id: None, paused: false },
    }
}

#[tauri::command]
pub fn list_sessions(state: State<'_, AppState>) -> CmdResult<Vec<Session>> {
    lock(&state.store).list_sessions().map_err(to_msg)
}

#[tauri::command]
pub fn get_segments(state: State<'_, AppState>, session_id: i64) -> CmdResult<Vec<Segment>> {
    lock(&state.store).segments(session_id).map_err(to_msg)
}
