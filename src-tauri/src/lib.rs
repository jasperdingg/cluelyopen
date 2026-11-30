mod commands;
mod state;
mod tray;

use std::sync::{Arc, Mutex};

use tauri::Manager;

use cluely_core::store::Store;
use state::AppState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let data_dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&data_dir)?;
            let store = Store::open(&data_dir.join("app.db"))?;
            let closed = store.close_dangling_sessions()?;
            if closed > 0 {
                log::warn!("closed {closed} session(s) left open by a previous run");
            }
            app.manage(AppState {
                store: Arc::new(Mutex::new(store)),
                models_dir: data_dir.join("models"),
                transcriber: Mutex::new(None),
                active: Mutex::new(None),
            });
            tray::create(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::model_status,
            commands::download_model,
            commands::start_session,
            commands::pause_session,
            commands::resume_session,
            commands::stop_session,
            commands::recording_state,
            commands::list_sessions,
            commands::get_segments,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                // Finish and save the last phrase when the window is closed mid-recording.
                if let Err(e) = commands::stop_active(app) {
                    log::error!("failed to stop the session on exit: {e:#}");
                }
            }
        });
}
