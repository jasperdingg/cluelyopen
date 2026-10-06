# Phase 1: Capture, Transcription and Storage — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Tauri desktop app that records the mic and system audio, transcribes them live on the GPU with Whisper, labels lines Me/Them/Room, and stores every session in a local SQLite database that you can browse.

**Architecture:** Cargo workspace with two crates:
- `crates/core` (`cluely-core`): all logic, testable without Tauri. Audio capture, resampling, speech detection, Whisper, filters, model download and storage.
- `src-tauri` (`cluelyopen`): a thin Tauri 2 shell exposing commands and events to a React + TypeScript UI.

Each audio source runs its own thread pipeline: capture → resample to 16 kHz → Silero VAD chunking. All chunks then feed one Whisper worker that filters and saves segments and emits them to the UI.

**Tech Stack:**
- Rust (MSVC toolchain), Tauri 2
- `cpal` 0.18 (WASAPI + loopback), `voice_activity_detector` 0.2.1 (Silero), `whisper-rs` 0.16 (whisper.cpp, CUDA)
- `rusqlite` 0.40 (bundled SQLite + FTS5), `reqwest` 0.13, `sha2` 0.11, `strsim` 0.11, `crossbeam-channel` 0.5
- React 19 + TypeScript + Vite, Vitest

**Spec:** `docs/superpowers/specs/2026-10-05-cluelyopen-design.md` (Phase 1 = §10 item 1; details in §3, §5, §7).

**Pre-validated (2026-10-06, this machine, CPU build):** the code in Tasks 2–11 was extracted from this document and run:
- Core: compiles with no warnings; 45 unit tests pass.
- Tauri backend: compiles; the tray test passes.
- Frontend: `tsc` is clean; 14 Vitest tests pass.

Not yet exercised: the CUDA build, the Whisper integration tests and the real-device capture tests (Tasks 1, 6, 9 and 12).

## Global Constraints

- Platform: Windows 11 x64 only; Rust toolchain `stable-x86_64-pc-windows-msvc`.
- Tauri **2** (`tauri = "2"`, `@tauri-apps/api` `^2`). Do not use the Tauri 3 alpha.
- Crate versions: `whisper-rs = "0.16"`, `cpal = "0.18"`, `voice_activity_detector = "0.2.1"`, `rusqlite = "0.40"` with `bundled`, `reqwest = "0.13"` with `blocking`, `sha2 = "0.11"`, `strsim = "0.11"`, `crossbeam-channel = "0.5"`.
- Internal audio format: 16 kHz mono `f32`. VAD frames are 512 samples (32 ms).
- Speech model: `ggml-large-v3-turbo-q8_0.bin`, 874,188,075 bytes, SHA-256 `317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1`, from `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin`.
- Source labels: `Me` (mic), `Them` (system audio loopback), `Room` (mic when "In person").
- Chunking: close after 600 ms of silence, force-split at 20 s.
- Filters: drop segments with Whisper no-speech probability > 0.6; echo dedupe at normalized similarity ≥ 0.8.
- Storage: SQLite `app.db` in the Tauri app data dir, using the spec §7 schema. Phase 1 creates `sessions`, `segments` and `fts`.
- Privacy: in Phase 1 nothing leaves the machine except the one-time model download from huggingface.co. Raw audio is never written to disk.
- Repo path must stay short (`C:\Users\jaspe\Code\cluelyopen`). MSBuild's file tracker fails when build paths exceed Windows' 260-character limit.
- Documented deviations from the spec:
  - App data lives in `%APPDATA%\com.jaspe.cluelyopen` (Tauri's convention), not `%APPDATA%\cluelyopen`.
  - Silero VAD is embedded in the `voice_activity_detector` crate, so only the Whisper model is downloaded.
  - Phase 1 uses the default devices and English. Device pickers, the language setting and "Keep audio" are Phase 4.

**Out of scope for this plan:** overlay window, hotkeys, Claude calls, notes, search UI, device pickers, Keep audio, health panel, file logging.

## Review Focus

1. **The default audio device changes mid-session** (headphones plugged in or out, a Bluetooth headset connecting). Capture should continue on the new device within about a second, show a warning and keep recording. Pinned by the Task 8 gap-resync test and the Task 12 manual check.
2. **The app is closed or crashes while recording.** Closing normally should finish and save the last phrase. After a crash, the next launch should show the session as ended with all saved lines. Pinned by Task 2 `close_dangling_sessions` and the Task 10 exit hook.
3. **Very short utterances under 1 s** ("Yes.", "OK"). whisper.cpp silently returns nothing for input under 1 s, so these must still be transcribed. Pinned by the Task 6 padding test and the short-clip integration test.
4. **Long speech with no pauses** (a lecturer). Should split at 20 s with no audio lost between chunks. Pinned by the Task 4 contiguity test.
5. **One audio source unavailable** (mic blocked in Windows privacy settings, no output device). The session should still start with the other source and show a clear warning; Start fails with a message only if no source works. Pinned by the Task 8 failing-source tests.

---

## File Structure

```
Cargo.toml                         workspace (members: crates/core, src-tauri)
.cargo/config.toml                 build env for whisper.cpp (CUDA arch)
.gitignore                         + /target
scripts/make-fixtures.ps1          generates test WAVs with Windows TTS
scripts/get-test-model.ps1         downloads ggml-tiny.en.bin for integration tests
crates/core/
  Cargo.toml
  src/lib.rs                       module list + lock() helper
  src/types.rs                     Source, Mode, Session, Segment, NewSegment, SearchHit, now_ms
  src/store.rs                     SQLite: migrations, sessions, segments, FTS search
  src/resample.rs                  streaming any-rate → 16 kHz mono resampler
  src/vad.rs                       SpeechDetector trait, SileroDetector, Chunker
  src/filter.rs                    hallucination filter, EchoDeduper
  src/transcribe.rs                Transcriber trait, WhisperTranscriber, padding
  src/models.rs                    model spec, verified download
  src/pipeline.rs                  RawAudio, AudioSource, SourceProcessor, Pipeline
  src/capture.rs                   CpalSource (mic / loopback, device-change handling)
  tests/fixtures/hello.wav, yes.wav
  tests/whisper_fixture.rs         #[ignore] Whisper integration tests
  tests/capture_smoke.rs           #[ignore] real-device capture smoke test
src-tauri/
  Cargo.toml, tauri.conf.json, capabilities/default.json, build.rs (generated)
  src/main.rs                      entry
  src/lib.rs                       builder, setup, exit hook
  src/state.rs                     AppState, ActiveSession
  src/commands.rs                  Tauri commands + TauriSink
  src/tray.rs                      tray icon + recording dot
src/
  main.tsx (generated), App.tsx, App.css
  lib/types.ts, lib/api.ts, lib/format.ts, lib/transcript.ts
  lib/format.test.ts, lib/transcript.test.ts
  components/ModelSetup.tsx, SessionControls.tsx, SessionList.tsx, TranscriptView.tsx
docs/phase1-verification.md        manual test results + measured latency
```

---

### Task 0: Install build prerequisites (user action)

whisper.cpp's CUDA build needs the CUDA Toolkit. Everything else is already on this machine:
- Visual Studio Build Tools 2022 (MSVC 14.44, Windows SDK 26100)
- CMake
- LLVM 22 at `C:\Program Files\LLVM`, which provides the libclang that `whisper-rs-sys` uses to generate its bindings. Its bundled fallback bindings are Linux-only and fail to compile on Windows. Task 1 points `LIBCLANG_PATH` at LLVM in `.cargo/config.toml`.

**Files:** none

- [ ] **Step 1: Confirm LLVM is present**

Run in PowerShell: `Test-Path "C:\Program Files\LLVM\bin\libclang.dll"`
Expected: `True`. If `False`, run `winget install -e --id LLVM.LLVM`.

- [ ] **Step 2: Install CUDA Toolkit 12.9**

1. Download CUDA Toolkit 12.9 for Windows x86_64 (local installer) from https://developer.nvidia.com/cuda-12-9-0-download-archive.
2. Run it. Choose **Custom**, and make sure **Visual Studio Integration** is checked. CMake's Visual Studio generator needs it to find CUDA.
3. Keep your current driver (592.82) by unchecking the display driver component.

- [ ] **Step 3: Restart the terminal (or the Claude app) so the new environment variables load, then verify**

Run in PowerShell:

```powershell
nvcc --version
$env:CUDA_PATH
Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Microsoft\VC\v170\BuildCustomizations\CUDA 12.9.props"
```

Expected:
- `nvcc` reports `release 12.9`.
- `CUDA_PATH` is `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`.
- `Test-Path` prints `True`.

No commit for this task.

---

### Task 1: Scaffold the Tauri app and Cargo workspace

**Files:**
- Create (generated, then edited): `package.json`, `index.html`, `vite.config.ts`, `tsconfig*.json`, `src/*`, `src-tauri/*`
- Create: `Cargo.toml`, `.cargo/config.toml`, `crates/core/Cargo.toml`, `crates/core/src/lib.rs`
- Modify: `.gitignore`, `src-tauri/Cargo.toml`, `src-tauri/src/main.rs`, `src-tauri/tauri.conf.json`

**Interfaces:**
- Produces:
  - crate `cluely-core` (lib name `cluely_core`) with `pub fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T>`
  - crate `cluelyopen` (lib name `cluelyopen_lib`), with feature `cuda` on by default
  - npm scripts `dev`, `build`, `tauri`, `test`

- [ ] **Step 1: Generate the Tauri template next to the repo and copy it in**

```bash
cd /c/Users/jaspe/Code
npx --yes create-tauri-app@4 cluelyopen-scaffold -m npm -t react-ts --identifier com.jaspe.cluelyopen --tauri-version 2 -y
cp -r cluelyopen-scaffold/. cluelyopen/
rm -rf cluelyopen-scaffold
cd cluelyopen
```

Expected: `cluelyopen` now contains `package.json`, `src/`, `src-tauri/`, and still contains `docs/` and `.git/`.

- [ ] **Step 2: Rename the npm package**

In `package.json`, change `"name": "cluelyopen-scaffold"` to `"name": "cluelyopen"`, and add a `test` script so the scripts block reads:

```json
  "scripts": {
    "dev": "vite",
    "build": "tsc && vite build",
    "preview": "vite preview",
    "tauri": "tauri",
    "test": "vitest run"
  },
```

- [ ] **Step 3: Create the Cargo workspace root**

Create `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = ["crates/core", "src-tauri"]

[profile.release]
codegen-units = 1
lto = true
opt-level = 3
panic = "abort"
strip = true
```

Create `.cargo/config.toml`:

```toml
[env]
# whisper-rs-sys generates its bindings with bindgen, which loads libclang from LLVM.
LIBCLANG_PATH = 'C:\Program Files\LLVM\bin'
# Compile CUDA kernels only for the RTX 4060 (Ada, compute capability 8.9) to keep build times down.
CMAKE_CUDA_ARCHITECTURES = "89"
```

(Single quotes make this a TOML literal string, so the backslashes need no escaping.)

- [ ] **Step 4: Replace `src-tauri/Cargo.toml`**

```toml
[package]
name = "cluelyopen"
version = "0.1.0"
description = "Personal meeting and lecture assistant"
authors = ["you"]
edition = "2021"

[lib]
# The `_lib` suffix keeps the lib name distinct from the bin name (cargo issue 8519 on Windows).
name = "cluelyopen_lib"
crate-type = ["staticlib", "cdylib", "rlib"]

[features]
default = ["cuda"]
cuda = ["cluely-core/cuda"]

[build-dependencies]
tauri-build = { version = "2", features = [] }

[dependencies]
anyhow = "1"
cluely-core = { path = "../crates/core" }
env_logger = "0.11"
log = "0.4"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tauri = { version = "2", features = ["tray-icon"] }
tauri-plugin-opener = "2"
```

(The release profile now lives in the workspace root; it must not be repeated here.)

- [ ] **Step 5: Replace `src-tauri/src/main.rs`**

```rust
// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    cluelyopen_lib::run()
}
```

Replace the generated `src-tauri/src/lib.rs` with a temporary minimal version. Task 10 replaces it.

```rust
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
```

- [ ] **Step 6: Edit `src-tauri/tauri.conf.json`**

Set `"productName": "cluelyopen"` and replace the `app.windows` array with:

```json
    "windows": [
      {
        "label": "main",
        "title": "cluelyopen",
        "width": 1100,
        "height": 720,
        "minWidth": 720,
        "minHeight": 480
      }
    ],
```

- [ ] **Step 7: Create the core crate**

Create `crates/core/Cargo.toml`:

```toml
[package]
name = "cluely-core"
version = "0.1.0"
edition = "2021"

[features]
default = []
cuda = ["whisper-rs/cuda"]

[dependencies]
anyhow = "1"
cpal = "0.18"
crossbeam-channel = "0.5"
log = "0.4"
reqwest = { version = "0.13", features = ["blocking"] }
rusqlite = { version = "0.40", features = ["bundled"] }
serde = { version = "1", features = ["derive"] }
sha2 = "0.11"
strsim = "0.11"
voice_activity_detector = "0.2.1"
whisper-rs = "0.16"

[dev-dependencies]
hound = "3.5"
tempfile = "3"
```

Create `crates/core/src/lib.rs`:

```rust
//! Core logic for cluelyopen: audio capture, transcription and storage.

use std::sync::{Mutex, MutexGuard};

/// Locks a mutex, recovering the data if a previous holder panicked.
pub fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_recovers_after_a_panic() {
        let m = std::sync::Arc::new(Mutex::new(1));
        let m2 = m.clone();
        let _ = std::thread::spawn(move || {
            let _g = m2.lock().unwrap();
            panic!("poison it");
        })
        .join();
        assert_eq!(*lock(&m), 1);
    }
}
```

- [ ] **Step 8: Ignore build output**

Append to `.gitignore`:

```
# Rust workspace build output
/target
```

- [ ] **Step 9: Install npm deps and Vitest**

```bash
npm install
npm install -D vitest
```

Expected: both succeed without errors.

- [ ] **Step 10: Run the core tests (first build compiles whisper.cpp on the CPU; allow ~5 minutes)**

```bash
cargo test -p cluely-core
```

Expected: `test tests::lock_recovers_after_a_panic ... ok`, `1 passed`.

- [ ] **Step 11: Run the app (first build compiles whisper.cpp with CUDA; allow 10–20 minutes)**

```bash
npm run tauri dev
```

Expected: a window titled "cluelyopen" opens showing the template page. Close it.

- [ ] **Step 12: Commit**

```bash
git add -A
git commit -m "chore: scaffold Tauri 2 app with cluely-core workspace crate"
```

---

### Task 2: Types and SQLite store

**Files:**
- Create: `crates/core/src/types.rs`, `crates/core/src/store.rs`
- Modify: `crates/core/src/lib.rs`

**Interfaces:**
- Produces (`cluely_core::types`):
  - `enum Source { Me, Them, Room }` with `as_str() -> &'static str`, `parse(&str) -> Option<Source>`, `label() -> &'static str`
  - `enum Mode { Meeting, Lecture, Solo }` with `as_str`, `parse`
  - `struct Session { id: i64, mode: Mode, in_person: bool, title: Option<String>, started_at: i64, ended_at: Option<i64> }`
  - `struct Segment { id: i64, session_id: i64, source: Source, start_ms: i64, end_ms: i64, text: String }`
  - `struct NewSegment { session_id, source, start_ms, end_ms, text }`
  - `struct SearchHit { session_id: i64, kind: String, ref_id: i64, snippet: String }`
  - `fn now_ms() -> i64`
  - All serialize with serde. Enums serialize lowercase (`"me"`, `"meeting"`).
- Produces (`cluely_core::store::Store`):
  - `open(&Path) -> Result<Store>`, `open_in_memory() -> Result<Store>`
  - `create_session(Mode, in_person: bool, started_at: i64) -> Result<Session>`
  - `end_session(id: i64, ended_at: i64) -> Result<()>`
  - `get_session(id) -> Result<Option<Session>>`, `list_sessions() -> Result<Vec<Session>>` (newest first)
  - `insert_segment(&NewSegment) -> Result<Segment>`
  - `delete_segments(&[i64]) -> Result<()>`
  - `segments(session_id) -> Result<Vec<Segment>>` (by `start_ms`)
  - `search(&str) -> Result<Vec<SearchHit>>`
  - `close_dangling_sessions() -> Result<usize>`

- [ ] **Step 1: Create `crates/core/src/types.rs`**

```rust
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Where a piece of audio came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The user's microphone during an online session.
    Me,
    /// System audio (loopback) during an online session.
    Them,
    /// The microphone during an in-person session.
    Room,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Me => "me",
            Source::Them => "them",
            Source::Room => "room",
        }
    }

    pub fn parse(s: &str) -> Option<Source> {
        match s {
            "me" => Some(Source::Me),
            "them" => Some(Source::Them),
            "room" => Some(Source::Room),
            _ => None,
        }
    }

    /// Human-readable device name for warnings.
    pub fn label(self) -> &'static str {
        match self {
            Source::Me | Source::Room => "Microphone",
            Source::Them => "System audio",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Meeting,
    Lecture,
    Solo,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Meeting => "meeting",
            Mode::Lecture => "lecture",
            Mode::Solo => "solo",
        }
    }

    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "meeting" => Some(Mode::Meeting),
            "lecture" => Some(Mode::Lecture),
            "solo" => Some(Mode::Solo),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub id: i64,
    pub mode: Mode,
    pub in_person: bool,
    pub title: Option<String>,
    /// Unix milliseconds.
    pub started_at: i64,
    /// Unix milliseconds; `None` while recording.
    pub ended_at: Option<i64>,
}

/// One transcribed phrase. Times are milliseconds since the session started.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub id: i64,
    pub session_id: i64,
    pub source: Source,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewSegment {
    pub session_id: i64,
    pub source: Source,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub session_id: i64,
    /// "segment" in Phase 1; Phase 3 adds "note" and "ask".
    pub kind: String,
    pub ref_id: i64,
    pub snippet: String,
}

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
```

- [ ] **Step 2: Register the modules in `crates/core/src/lib.rs`**

Add below the doc comment:

```rust
pub mod store;
pub mod types;
```

- [ ] **Step 3: Write the failing store tests**

Create `crates/core/src/store.rs` containing only the test module for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Mode, NewSegment, Source};

    fn seg(session_id: i64, source: Source, start_ms: i64, end_ms: i64, text: &str) -> NewSegment {
        NewSegment { session_id, source, start_ms, end_ms, text: text.to_string() }
    }

    #[test]
    fn reopening_a_database_keeps_data_and_skips_applied_migrations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app.db");
        let id = Store::open(&path).unwrap().create_session(Mode::Meeting, false, 1_000).unwrap().id;
        let store = Store::open(&path).unwrap();
        assert_eq!(store.get_session(id).unwrap().unwrap().started_at, 1_000);
    }

    #[test]
    fn lists_sessions_newest_first() {
        let store = Store::open_in_memory().unwrap();
        store.create_session(Mode::Meeting, false, 1_000).unwrap();
        store.create_session(Mode::Lecture, true, 2_000).unwrap();
        let list = store.list_sessions().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].mode, Mode::Lecture);
        assert!(list[0].in_person);
        assert_eq!(list[0].ended_at, None);
    }

    #[test]
    fn end_session_sets_ended_at() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 1_000).unwrap();
        store.end_session(s.id, 9_000).unwrap();
        assert_eq!(store.get_session(s.id).unwrap().unwrap().ended_at, Some(9_000));
    }

    #[test]
    fn segments_come_back_in_time_order() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        store.insert_segment(&seg(s.id, Source::Them, 5_000, 6_000, "second")).unwrap();
        let first = store.insert_segment(&seg(s.id, Source::Me, 1_000, 2_000, "first")).unwrap();
        assert_eq!(first.text, "first");
        assert_eq!(first.source, Source::Me);
        let texts: Vec<String> = store.segments(s.id).unwrap().into_iter().map(|x| x.text).collect();
        assert_eq!(texts, vec!["first", "second"]);
    }

    #[test]
    fn search_finds_words_and_forgets_deleted_segments() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        let a = store.insert_segment(&seg(s.id, Source::Them, 0, 1_000, "the budget is approved")).unwrap();
        store.insert_segment(&seg(s.id, Source::Me, 1_000, 2_000, "great news")).unwrap();
        let hits = store.search("budget").unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].ref_id, a.id);
        assert_eq!(hits[0].kind, "segment");
        assert!(hits[0].snippet.contains("[budget]"), "{}", hits[0].snippet);
        store.delete_segments(&[a.id]).unwrap();
        assert!(store.search("budget").unwrap().is_empty());
        assert_eq!(store.segments(s.id).unwrap().len(), 1);
    }

    #[test]
    fn search_treats_punctuation_and_operators_literally() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        store.insert_segment(&seg(s.id, Source::Me, 0, 1_000, "don't ship AND wait")).unwrap();
        for q in ["don't", "\"", "AND", "ship*", "NEAR(", "  ", "wait -ship"] {
            assert!(store.search(q).is_ok(), "query {q:?} errored");
        }
        assert_eq!(store.search("don't").unwrap().len(), 1);
        assert!(store.search("\"").unwrap().is_empty());
    }

    #[test]
    fn close_dangling_sessions_ends_them_at_their_last_segment() {
        let store = Store::open_in_memory().unwrap();
        let open = store.create_session(Mode::Meeting, false, 10_000).unwrap();
        store.insert_segment(&seg(open.id, Source::Me, 1_000, 4_000, "hi")).unwrap();
        let empty = store.create_session(Mode::Lecture, false, 20_000).unwrap();
        let done = store.create_session(Mode::Meeting, false, 30_000).unwrap();
        store.end_session(done.id, 35_000).unwrap();

        assert_eq!(store.close_dangling_sessions().unwrap(), 2);
        assert_eq!(store.get_session(open.id).unwrap().unwrap().ended_at, Some(14_000));
        assert_eq!(store.get_session(empty.id).unwrap().unwrap().ended_at, Some(20_000));
        assert_eq!(store.get_session(done.id).unwrap().unwrap().ended_at, Some(35_000));
    }
}
```

- [ ] **Step 4: Run the tests to verify they fail**

Run: `cargo test -p cluely-core store::`
Expected: compile errors such as `cannot find type Store in this scope`.

- [ ] **Step 5: Implement the store above the test module in `crates/core/src/store.rs`**

```rust
//! SQLite persistence for sessions and transcript segments.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

use crate::types::{Mode, NewSegment, SearchHit, Segment, Session, Source};

/// Schema migrations, applied in order. `PRAGMA user_version` records how many have run.
const MIGRATIONS: &[&str] = &[
    // v1: sessions, transcript segments, and one full-text index shared by everything searchable.
    r#"
    CREATE TABLE sessions (
        id          INTEGER PRIMARY KEY,
        mode        TEXT    NOT NULL,
        in_person   INTEGER NOT NULL,
        title       TEXT,
        started_at  INTEGER NOT NULL,
        ended_at    INTEGER,
        audio_path  TEXT
    );
    CREATE TABLE segments (
        id          INTEGER PRIMARY KEY,
        session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        source      TEXT    NOT NULL,
        start_ms    INTEGER NOT NULL,
        end_ms      INTEGER NOT NULL,
        text        TEXT    NOT NULL
    );
    CREATE INDEX segments_by_session ON segments(session_id, start_ms);
    CREATE VIRTUAL TABLE fts USING fts5(
        content, kind UNINDEXED, session_id UNINDEXED, ref_id UNINDEXED
    );
    CREATE TRIGGER segments_fts_insert AFTER INSERT ON segments BEGIN
        INSERT INTO fts(content, kind, session_id, ref_id)
        VALUES (new.text, 'segment', new.session_id, new.id);
    END;
    CREATE TRIGGER segments_fts_delete AFTER DELETE ON segments BEGIN
        DELETE FROM fts WHERE kind = 'segment' AND ref_id = old.id;
    END;
    "#,
];

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        let conn = Connection::open(path)
            .with_context(|| format!("opening database {}", path.display()))?;
        Store::init(conn)
    }

    pub fn open_in_memory() -> Result<Store> {
        Store::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Store> {
        conn.pragma_update(None, "foreign_keys", true)?;
        // journal_mode returns the resulting mode as a row, so it has to be read with query_row.
        conn.query_row("PRAGMA journal_mode = WAL", [], |r| r.get::<_, String>(0))?;
        let applied: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        for (i, sql) in MIGRATIONS.iter().enumerate().skip(applied as usize) {
            let version = i + 1;
            conn.execute_batch(&format!("BEGIN;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;"))
                .with_context(|| format!("applying database migration {version}"))?;
        }
        Ok(Store { conn })
    }

    pub fn create_session(&self, mode: Mode, in_person: bool, started_at: i64) -> Result<Session> {
        self.conn.execute(
            "INSERT INTO sessions (mode, in_person, started_at) VALUES (?1, ?2, ?3)",
            params![mode.as_str(), in_person, started_at],
        )?;
        Ok(Session {
            id: self.conn.last_insert_rowid(),
            mode,
            in_person,
            title: None,
            started_at,
            ended_at: None,
        })
    }

    pub fn end_session(&self, id: i64, ended_at: i64) -> Result<()> {
        self.conn.execute("UPDATE sessions SET ended_at = ?2 WHERE id = ?1", params![id, ended_at])?;
        Ok(())
    }

    pub fn get_session(&self, id: i64) -> Result<Option<Session>> {
        let session = self
            .conn
            .query_row(
                "SELECT id, mode, in_person, title, started_at, ended_at FROM sessions WHERE id = ?1",
                params![id],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    pub fn list_sessions(&self) -> Result<Vec<Session>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, mode, in_person, title, started_at, ended_at
             FROM sessions ORDER BY started_at DESC, id DESC",
        )?;
        let rows = stmt.query_map([], row_to_session)?;
        let sessions = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(sessions)
    }

    pub fn insert_segment(&self, s: &NewSegment) -> Result<Segment> {
        self.conn.execute(
            "INSERT INTO segments (session_id, source, start_ms, end_ms, text) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![s.session_id, s.source.as_str(), s.start_ms, s.end_ms, s.text],
        )?;
        Ok(Segment {
            id: self.conn.last_insert_rowid(),
            session_id: s.session_id,
            source: s.source,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
            text: s.text.clone(),
        })
    }

    pub fn delete_segments(&self, ids: &[i64]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare("DELETE FROM segments WHERE id = ?1")?;
            for id in ids {
                stmt.execute(params![id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn segments(&self, session_id: i64) -> Result<Vec<Segment>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, session_id, source, start_ms, end_ms, text
             FROM segments WHERE session_id = ?1 ORDER BY start_ms, id",
        )?;
        let rows = stmt.query_map(params![session_id], row_to_segment)?;
        let segments = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(segments)
    }

    /// Full-text search. Every word in `query` is matched literally; FTS operators are not interpreted.
    pub fn search(&self, query: &str) -> Result<Vec<SearchHit>> {
        let Some(fts_query) = to_fts_query(query) else {
            return Ok(Vec::new());
        };
        let mut stmt = self.conn.prepare(
            "SELECT session_id, kind, ref_id, snippet(fts, 0, '[', ']', '…', 12)
             FROM fts WHERE fts MATCH ?1 ORDER BY rank LIMIT 200",
        )?;
        let rows = stmt.query_map(params![fts_query], |r| {
            Ok(SearchHit { session_id: r.get(0)?, kind: r.get(1)?, ref_id: r.get(2)?, snippet: r.get(3)? })
        })?;
        let hits = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(hits)
    }

    /// Ends sessions left open by a crash, at the time of their last saved segment.
    pub fn close_dangling_sessions(&self) -> Result<usize> {
        let n = self.conn.execute(
            "UPDATE sessions SET ended_at = started_at + COALESCE(
                 (SELECT MAX(end_ms) FROM segments WHERE segments.session_id = sessions.id), 0)
             WHERE ended_at IS NULL",
            [],
        )?;
        Ok(n)
    }
}

/// Quotes each word so FTS5 matches it as a phrase. Words with no letters or digits are dropped.
fn to_fts_query(input: &str) -> Option<String> {
    let terms: Vec<String> = input
        .split_whitespace()
        .filter(|t| t.chars().any(char::is_alphanumeric))
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    let mode: String = row.get(1)?;
    Ok(Session {
        id: row.get(0)?,
        mode: Mode::parse(&mode).ok_or_else(|| bad_value(1, &mode))?,
        in_person: row.get(2)?,
        title: row.get(3)?,
        started_at: row.get(4)?,
        ended_at: row.get(5)?,
    })
}

fn row_to_segment(row: &rusqlite::Row<'_>) -> rusqlite::Result<Segment> {
    let source: String = row.get(2)?;
    Ok(Segment {
        id: row.get(0)?,
        session_id: row.get(1)?,
        source: Source::parse(&source).ok_or_else(|| bad_value(2, &source))?,
        start_ms: row.get(3)?,
        end_ms: row.get(4)?,
        text: row.get(5)?,
    })
}

fn bad_value(column: usize, value: &str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        column,
        rusqlite::types::Type::Text,
        format!("unexpected value {value:?}").into(),
    )
}
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `cargo test -p cluely-core store::`
Expected: `7 passed`.

- [ ] **Step 7: Commit**

```bash
git add crates/core
git commit -m "feat(core): add session/segment types and SQLite store with FTS"
```

---

### Task 3: Streaming resampler

**Files:**
- Create: `crates/core/src/resample.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod resample;`)

**Interfaces:**
- Produces (`cluely_core::resample`):
  - `pub const TARGET_RATE: u32 = 16_000`
  - `Resampler::new(in_rate: u32, channels: u16) -> Resampler`
  - `Resampler::process(&mut self, interleaved: &[f32]) -> Vec<f32>`. Stateful: feed packets in order; it returns the 16 kHz mono samples available so far.

- [ ] **Step 1: Write the failing tests**

Create `crates/core/src/resample.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(rate: u32, channels: u16, freq: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        let mut v = Vec::with_capacity(n * channels as usize);
        for i in 0..n {
            let s = amp * (2.0 * PI * freq * i as f32 / rate as f32).sin();
            for _ in 0..channels {
                v.push(s);
            }
        }
        v
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    fn zero_crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count()
    }

    #[test]
    fn converts_48k_stereo_to_16k_mono_keeping_pitch() {
        let mut r = Resampler::new(48_000, 2);
        let out = r.process(&sine(48_000, 2, 440.0, 1.0, 0.5));
        assert!((15_900..=16_000).contains(&out.len()), "len {}", out.len());
        let zc = zero_crossings(&out);
        assert!((870..=890).contains(&zc), "zero crossings {zc}");
    }

    #[test]
    fn converts_44k1_mono() {
        let mut r = Resampler::new(44_100, 1);
        let out = r.process(&sine(44_100, 1, 440.0, 1.0, 0.5));
        assert!((15_900..=16_000).contains(&out.len()), "len {}", out.len());
    }

    #[test]
    fn keeps_speech_band_level() {
        let mut r = Resampler::new(48_000, 1);
        let input = sine(48_000, 1, 1_000.0, 1.0, 0.5);
        let out = r.process(&input);
        let ratio = rms(&out[100..15_800]) / rms(&input);
        assert!((0.95..=1.05).contains(&ratio), "ratio {ratio}");
    }

    #[test]
    fn removes_content_above_8khz_instead_of_aliasing() {
        let mut r = Resampler::new(48_000, 1);
        let out = r.process(&sine(48_000, 1, 12_000.0, 1.0, 0.5));
        let level = rms(&out[100..15_800]);
        assert!(level < 0.02, "rms {level}");
    }

    #[test]
    fn small_packets_give_the_same_output_as_one_big_block() {
        let input = sine(48_000, 2, 523.0, 0.5, 0.4);
        let whole = Resampler::new(48_000, 2).process(&input);
        let mut r = Resampler::new(48_000, 2);
        let mut pieces = Vec::new();
        for packet in input.chunks(74) {
            pieces.extend(r.process(packet));
        }
        assert_eq!(whole.len(), pieces.len());
        let max_diff = whole.iter().zip(&pieces).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "max diff {max_diff}");
    }
}
```

Add `pub mod resample;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p cluely-core resample::`
Expected: compile error `cannot find type Resampler`.

- [ ] **Step 3: Implement the resampler above the test module**

```rust
//! Converts captured audio (any rate, any channel count) to 16 kHz mono for VAD and Whisper.

use std::f64::consts::PI;

pub const TARGET_RATE: u32 = 16_000;

/// Low-pass filter length. Odd, so the filter has a center tap.
const TAPS: usize = 63;
const HALF: usize = TAPS / 2;

/// Windowed-sinc low-pass followed by linear interpolation. Stateful across packets.
pub struct Resampler {
    channels: usize,
    /// Input samples per output sample.
    step: f64,
    taps: Vec<f32>,
    /// Mono input not yet fully consumed. Starts with HALF zeros so output sample 0 lines up with input sample 0.
    hist: Vec<f32>,
    /// Position of the next output sample, in input samples, relative to `hist[0]`.
    pos: f64,
}

impl Resampler {
    pub fn new(in_rate: u32, channels: u16) -> Self {
        let step = in_rate as f64 / TARGET_RATE as f64;
        // Cut off at 90% of the output Nyquist (7.2 kHz), expressed in cycles per input sample.
        let cutoff = (0.45 * TARGET_RATE as f64 / in_rate as f64).min(0.45);
        let mut taps: Vec<f32> = (0..TAPS)
            .map(|i| {
                let n = i as f64 - HALF as f64;
                let sinc = if n == 0.0 { 2.0 * cutoff } else { (2.0 * PI * cutoff * n).sin() / (PI * n) };
                let hamming = 0.54 - 0.46 * (2.0 * PI * i as f64 / (TAPS - 1) as f64).cos();
                (sinc * hamming) as f32
            })
            .collect();
        let sum: f32 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Self { channels: channels.max(1) as usize, step, taps, hist: vec![0.0; HALF], pos: HALF as f64 }
    }

    /// Feeds interleaved samples and returns every 16 kHz mono sample that can now be produced.
    pub fn process(&mut self, interleaved: &[f32]) -> Vec<f32> {
        let ch = self.channels;
        self.hist.extend(interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));

        let mut out = Vec::new();
        loop {
            let i0 = self.pos.floor() as usize;
            if i0 + 1 + HALF >= self.hist.len() {
                break;
            }
            let frac = (self.pos - i0 as f64) as f32;
            let a = self.filtered_at(i0);
            let b = self.filtered_at(i0 + 1);
            out.push(a + (b - a) * frac);
            self.pos += self.step;
        }

        // Drop history the filter will never look at again.
        let keep_from = (self.pos.floor() as usize).saturating_sub(HALF);
        if keep_from > 0 {
            self.hist.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
        out
    }

    fn filtered_at(&self, center: usize) -> f32 {
        let start = center - HALF;
        self.hist[start..start + TAPS].iter().zip(&self.taps).map(|(x, t)| x * t).sum()
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p cluely-core resample::`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add crates/core
git commit -m "feat(core): add streaming 16 kHz mono resampler"
```

---

### Task 4: Speech detection and chunking (plus test fixtures)

**Files:**
- Create: `scripts/make-fixtures.ps1`, `crates/core/tests/fixtures/hello.wav`, `crates/core/tests/fixtures/yes.wav` (generated), `crates/core/src/vad.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod vad;`)

**Interfaces:**
- Consumes: `types::Source`
- Produces (`cluely_core::vad`):
  - `pub const FRAME: usize = 512`, `pub const FRAME_MS: u64 = 32`
  - `trait SpeechDetector: Send { fn speech_prob(&mut self, frame: &[f32]) -> f32; }`
  - `SileroDetector::new() -> anyhow::Result<SileroDetector>` (implements `SpeechDetector`)
  - `struct ChunkerConfig { threshold: f32, silence_ms: u64, max_chunk_ms: u64, pre_roll_frames: usize, min_speech_ms: u64, trailing_frames: usize }` with `Default`
  - `struct SpeechChunk { source: Source, start_ms: i64, samples: Vec<f32> }`
  - `Chunker::new(Source, ChunkerConfig)`, `push(&mut self, frame: &[f32], prob: f32, start_ms: i64) -> Option<SpeechChunk>`, `flush(&mut self) -> Option<SpeechChunk>`

- [ ] **Step 1: Create `scripts/make-fixtures.ps1`**

```powershell
# Generates the speech WAV fixtures used by cluely-core tests (16 kHz, 16-bit, mono) with Windows TTS.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$dir = Join-Path $PSScriptRoot "..\crates\core\tests\fixtures"
New-Item -ItemType Directory -Force $dir | Out-Null
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

function Save-Speech([string]$name, [scriptblock]$build) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SetOutputToWaveFile((Join-Path $dir $name), $format)
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder
    & $build $prompt
    $synth.Speak($prompt)
    $synth.Dispose()
}

# 1 s silence, sentence, 2 s silence, sentence, 1 s silence.
Save-Speech "hello.wav" {
    param($p)
    $p.AppendBreak([TimeSpan]::FromSeconds(1))
    $p.AppendText("Hello, this is a test of the transcription system.")
    $p.AppendBreak([TimeSpan]::FromSeconds(2))
    $p.AppendText("The quick brown fox jumps over the lazy dog.")
    $p.AppendBreak([TimeSpan]::FromSeconds(1))
}

# A single short word; tests trim the surrounding silence to get well under 1 s of audio.
Save-Speech "yes.wav" { param($p) $p.AppendText("Yes.") }

Get-ChildItem $dir | ForEach-Object { "{0}: {1} bytes" -f $_.Name, $_.Length }
```

- [ ] **Step 2: Generate the fixtures**

Run in PowerShell: `powershell -ExecutionPolicy Bypass -File scripts/make-fixtures.ps1`
Expected: prints `hello.wav` (~360 KB) and `yes.wav` (~40 KB).

- [ ] **Step 3: Write the failing tests**

Create `crates/core/src/vad.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds one frame per probability. Frame `i` is filled with the value `i` and starts at `i * 32` ms.
    fn feed(chunker: &mut Chunker, probs: &[f32]) -> Vec<SpeechChunk> {
        let mut out = Vec::new();
        for (i, &p) in probs.iter().enumerate() {
            let frame = vec![i as f32; FRAME];
            if let Some(c) = chunker.push(&frame, p, i as i64 * FRAME_MS as i64) {
                out.push(c);
            }
        }
        out
    }

    fn probs(parts: &[(usize, f32)]) -> Vec<f32> {
        parts.iter().flat_map(|&(n, p)| std::iter::repeat(p).take(n)).collect()
    }

    fn chunker() -> Chunker {
        Chunker::new(Source::Them, ChunkerConfig::default())
    }

    #[test]
    fn one_utterance_becomes_one_chunk_with_pre_roll_and_short_tail() {
        let chunks = feed(&mut chunker(), &probs(&[(10, 0.0), (20, 0.9), (30, 0.0)]));
        assert_eq!(chunks.len(), 1);
        let c = &chunks[0];
        assert_eq!(c.source, Source::Them);
        assert_eq!(c.start_ms, 7 * 32);
        assert_eq!(c.samples.len(), (3 + 20 + 2) * FRAME);
        assert_eq!(c.samples[0], 7.0);
        assert_eq!(*c.samples.last().unwrap(), 31.0);
    }

    #[test]
    fn blips_shorter_than_min_speech_are_dropped() {
        assert!(feed(&mut chunker(), &probs(&[(10, 0.0), (5, 0.9), (30, 0.0)])).is_empty());
    }

    #[test]
    fn short_pauses_stay_inside_one_chunk() {
        let chunks = feed(&mut chunker(), &probs(&[(10, 0.9), (10, 0.0), (10, 0.9), (30, 0.0)]));
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn speech_at_time_zero_starts_at_zero() {
        let chunks = feed(&mut chunker(), &probs(&[(20, 0.9), (30, 0.0)]));
        assert_eq!(chunks[0].start_ms, 0);
    }

    #[test]
    fn long_speech_is_split_at_20s_without_losing_audio() {
        let chunks = feed(&mut chunker(), &probs(&[(5, 0.0), (700, 0.9), (30, 0.0)]));
        assert_eq!(chunks.len(), 2);
        let (a, b) = (&chunks[0], &chunks[1]);
        assert_eq!(a.samples.len(), 625 * FRAME);
        assert_eq!(a.start_ms, 2 * 32);
        assert_eq!(b.start_ms, a.start_ms + 625 * 32);
        // Contiguous: chunk b begins with the frame right after chunk a's last frame.
        assert_eq!(b.samples[0], a.samples.last().unwrap() + 1.0);
        assert_eq!(b.samples.len(), (78 + 2) * FRAME);
    }

    #[test]
    fn flush_returns_the_open_chunk() {
        let mut c = chunker();
        assert!(feed(&mut c, &probs(&[(3, 0.0), (20, 0.9)])).is_empty());
        let chunk = c.flush().expect("open chunk");
        assert_eq!(chunk.samples.len(), (3 + 20) * FRAME);
        assert!(c.flush().is_none());
    }

    fn load_fixture(name: &str) -> Vec<f32> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
        hound::WavReader::open(path)
            .unwrap()
            .into_samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect()
    }

    #[test]
    fn silero_tells_speech_from_silence() {
        let audio = load_fixture("hello.wav");
        let mut det = SileroDetector::new().unwrap();
        let probs: Vec<f32> = audio.chunks_exact(FRAME).map(|f| det.speech_prob(f)).collect();
        let lead_in = &probs[..20]; // the first 640 ms are silent
        assert!(lead_in.iter().all(|&p| p < 0.3), "lead-in {lead_in:?}");
        assert!(probs.iter().any(|&p| p > 0.7), "no speech detected");
    }
}
```

Add `pub mod vad;` to `crates/core/src/lib.rs`.

- [ ] **Step 4: Run the tests to verify they fail**

Run: `cargo test -p cluely-core vad::`
Expected: compile errors (`Chunker`, `SileroDetector`, `FRAME` not found).

- [ ] **Step 5: Implement above the test module**

```rust
//! Voice activity detection and splitting audio into phrase-sized chunks for Whisper.

use std::collections::VecDeque;

use anyhow::Result;

use crate::types::Source;

/// Samples per detector frame: 32 ms at 16 kHz (the only frame size Silero accepts at this rate).
pub const FRAME: usize = 512;
pub const FRAME_MS: u64 = 32;

/// Scores one FRAME of 16 kHz mono audio with the probability that it contains speech.
pub trait SpeechDetector: Send {
    fn speech_prob(&mut self, frame: &[f32]) -> f32;
}

/// Silero VAD v5 (the ONNX model is embedded in the `voice_activity_detector` crate).
pub struct SileroDetector {
    vad: voice_activity_detector::VoiceActivityDetector,
}

impl SileroDetector {
    pub fn new() -> Result<Self> {
        let vad = voice_activity_detector::VoiceActivityDetector::builder()
            .sample_rate(16_000i64)
            .chunk_size(FRAME)
            .build()?;
        Ok(Self { vad })
    }
}

impl SpeechDetector for SileroDetector {
    fn speech_prob(&mut self, frame: &[f32]) -> f32 {
        self.vad.predict(frame.iter().copied())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    /// Probability at or above which a frame counts as speech.
    pub threshold: f32,
    /// Silence that closes a chunk.
    pub silence_ms: u64,
    /// Chunks are force-split at this length.
    pub max_chunk_ms: u64,
    /// Frames kept from before speech starts, so the first word isn't clipped.
    pub pre_roll_frames: usize,
    /// Chunks with less speech than this are discarded as noise.
    pub min_speech_ms: u64,
    /// Silent frames kept at the end of a chunk.
    pub trailing_frames: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            silence_ms: 600,
            max_chunk_ms: 20_000,
            pre_roll_frames: 3,
            min_speech_ms: 250,
            trailing_frames: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeechChunk {
    pub source: Source,
    /// Session time of the first sample, in milliseconds.
    pub start_ms: i64,
    pub samples: Vec<f32>,
}

struct Building {
    start_ms: i64,
    samples: Vec<f32>,
    speech_frames: usize,
    silent_run: usize,
}

/// Groups VAD-scored frames into chunks that each hold one phrase (or at most `max_chunk_ms` of speech).
pub struct Chunker {
    cfg: ChunkerConfig,
    source: Source,
    pre_roll: VecDeque<(i64, Vec<f32>)>,
    current: Option<Building>,
}

impl Chunker {
    pub fn new(source: Source, cfg: ChunkerConfig) -> Self {
        Self { cfg, source, pre_roll: VecDeque::new(), current: None }
    }

    /// Feeds one FRAME-sized frame that starts at `start_ms` on the session clock.
    pub fn push(&mut self, frame: &[f32], prob: f32, start_ms: i64) -> Option<SpeechChunk> {
        let is_speech = prob >= self.cfg.threshold;

        if self.current.is_none() {
            if !is_speech {
                self.pre_roll.push_back((start_ms, frame.to_vec()));
                if self.pre_roll.len() > self.cfg.pre_roll_frames {
                    self.pre_roll.pop_front();
                }
                return None;
            }
            let start = self.pre_roll.front().map_or(start_ms, |(t, _)| *t);
            let mut samples: Vec<f32> = self.pre_roll.drain(..).flat_map(|(_, f)| f).collect();
            samples.extend_from_slice(frame);
            self.current = Some(Building { start_ms: start, samples, speech_frames: 1, silent_run: 0 });
        } else {
            let silence_frames = self.silence_frames();
            let cur = self.current.as_mut().expect("checked above");
            cur.samples.extend_from_slice(frame);
            if is_speech {
                cur.speech_frames += 1;
                cur.silent_run = 0;
            } else {
                cur.silent_run += 1;
            }
            if cur.silent_run >= silence_frames {
                let done = self.current.take().expect("checked above");
                return self.finish(done);
            }
        }

        let full = self.current.as_ref().is_some_and(|c| c.samples.len() >= self.max_samples());
        if full {
            let done = self.current.take().expect("checked above");
            return self.finish(done);
        }
        None
    }

    /// Closes the open chunk, if any (end of stream, pause, or a gap in the audio).
    pub fn flush(&mut self) -> Option<SpeechChunk> {
        self.pre_roll.clear();
        let done = self.current.take()?;
        self.finish(done)
    }

    fn finish(&self, mut b: Building) -> Option<SpeechChunk> {
        let extra_silence = b.silent_run.saturating_sub(self.cfg.trailing_frames);
        b.samples.truncate(b.samples.len() - extra_silence * FRAME);
        if (b.speech_frames as u64) * FRAME_MS < self.cfg.min_speech_ms {
            return None;
        }
        Some(SpeechChunk { source: self.source, start_ms: b.start_ms, samples: b.samples })
    }

    fn silence_frames(&self) -> usize {
        self.cfg.silence_ms.div_ceil(FRAME_MS) as usize
    }

    fn max_samples(&self) -> usize {
        (self.cfg.max_chunk_ms * 16) as usize
    }
}
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `cargo test -p cluely-core vad::`
Expected: `7 passed`.

- [ ] **Step 7: Commit**

```bash
git add scripts/make-fixtures.ps1 crates/core
git commit -m "feat(core): add Silero speech detector and phrase chunker with TTS fixtures"
```

---

### Task 5: Hallucination filter and echo dedupe

**Files:**
- Create: `crates/core/src/filter.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod filter;`)

**Interfaces:**
- Consumes: `types::Source`
- Produces (`cluely_core::filter`):
  - `pub const NO_SPEECH_MAX: f32 = 0.6`
  - `fn normalize(&str) -> String`
  - `fn is_hallucination(&str) -> bool`
  - `enum EchoDecision { Keep { remove: Vec<i64> }, Drop }`
  - `EchoDeduper::default()`, `check(&mut self, source: Source, start_ms: i64, end_ms: i64, text: &str) -> EchoDecision`, `record(&mut self, id: i64, source: Source, start_ms: i64, end_ms: i64, text: &str)`

- [ ] **Step 1: Write the failing tests**

Create `crates/core/src/filter.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_classic_whisper_hallucinations() {
        for t in [
            "Thanks for watching!",
            " Thank you for watching. ",
            "[BLANK_AUDIO]",
            "(music)",
            "*sigh*",
            "...",
            "",
            "Subtitles by the Amara.org community",
            "You",
        ] {
            assert!(is_hallucination(t), "{t:?} should be flagged");
        }
    }

    #[test]
    fn keeps_real_speech() {
        for t in [
            "Thank you.",
            "Thanks for watching the demo earlier, it helped.",
            "The answer is 42.",
            "You should try it.",
        ] {
            assert!(!is_hallucination(t), "{t:?} should be kept");
        }
    }

    #[test]
    fn normalize_lowercases_and_strips_punctuation() {
        assert_eq!(normalize("  Hello,   World!! "), "hello world");
    }

    #[test]
    fn drops_my_mic_picking_up_their_speech() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Them, 1_000, 3_000, "We should ship on Friday.");
        assert_eq!(d.check(Source::Me, 1_200, 3_100, "we should ship on friday"), EchoDecision::Drop);
    }

    #[test]
    fn removes_an_earlier_echo_when_their_line_arrives_second() {
        let mut d = EchoDeduper::default();
        d.record(7, Source::Me, 1_200, 3_100, "we should ship on friday");
        assert_eq!(
            d.check(Source::Them, 1_000, 3_000, "We should ship on Friday."),
            EchoDecision::Keep { remove: vec![7] }
        );
    }

    #[test]
    fn keeps_lines_that_do_not_overlap_in_time() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Them, 1_000, 3_000, "we should ship on friday");
        assert_eq!(d.check(Source::Me, 9_000, 11_000, "we should ship on friday"), EchoDecision::Keep { remove: vec![] });
    }

    #[test]
    fn keeps_different_text() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Them, 1_000, 3_000, "we should ship on friday");
        assert_eq!(d.check(Source::Me, 1_000, 3_000, "I disagree completely"), EchoDecision::Keep { remove: vec![] });
    }

    #[test]
    fn never_dedupes_room_audio() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Room, 1_000, 3_000, "we should ship on friday");
        assert_eq!(d.check(Source::Room, 1_000, 3_000, "we should ship on friday"), EchoDecision::Keep { remove: vec![] });
    }

    #[test]
    fn forgets_lines_older_than_the_window() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Them, 0, 2_000, "we should ship on friday");
        assert_eq!(d.check(Source::Me, 40_000, 42_000, "we should ship on friday"), EchoDecision::Keep { remove: vec![] });
    }

    #[test]
    fn ignores_very_short_lines() {
        let mut d = EchoDeduper::default();
        d.record(1, Source::Them, 1_000, 2_000, "yeah");
        assert_eq!(d.check(Source::Me, 1_000, 2_000, "yeah"), EchoDecision::Keep { remove: vec![] });
    }
}
```

Add `pub mod filter;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p cluely-core filter::`
Expected: compile errors (`is_hallucination`, `EchoDeduper` not found).

- [ ] **Step 3: Implement above the test module**

```rust
//! Cleans Whisper output: drops known hallucinations and mic echo of system audio.

use std::collections::VecDeque;

use crate::types::Source;

/// Segments Whisper itself thinks are probably not speech are discarded above this.
pub const NO_SPEECH_MAX: f32 = 0.6;

/// Phrases Whisper emits on silence or noise, compared after `normalize`.
const EXACT: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "thank you so much for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "you",
];

/// Substrings (lowercase, punctuation kept) that only appear in hallucinated credits.
const CONTAINS: &[&str] = &["subtitles by", "amara.org", "transcribed by", "translated by", "like and subscribe", "www."];

/// Lowercase, letters and digits only, single spaces.
pub fn normalize(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn is_hallucination(text: &str) -> bool {
    let trimmed = text.trim();
    let bracketed = (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || (trimmed.len() > 1 && trimmed.starts_with('*') && trimmed.ends_with('*'));
    if bracketed {
        return true;
    }
    let norm = normalize(trimmed);
    if norm.is_empty() || EXACT.contains(&norm.as_str()) {
        return true;
    }
    let lower = trimmed.to_lowercase();
    CONTAINS.iter().any(|p| lower.contains(p))
}

/// Minimum normalized similarity for two lines to count as the same speech.
const ECHO_SIMILARITY: f64 = 0.8;
/// How far apart in time two lines can be and still be an echo of each other.
const ECHO_SLACK_MS: i64 = 1_000;
/// Lines older than this (relative to the newest) are forgotten.
const ECHO_WINDOW_MS: i64 = 30_000;
/// Very short lines ("yeah", "ok") are too ambiguous to dedupe.
const ECHO_MIN_CHARS: usize = 6;

#[derive(Debug, Clone, PartialEq)]
pub enum EchoDecision {
    /// Save the line; also delete these previously saved `Me` segments that echoed it.
    Keep { remove: Vec<i64> },
    /// The line is the mic picking up system audio; don't save it.
    Drop,
}

struct Seen {
    id: i64,
    source: Source,
    start_ms: i64,
    end_ms: i64,
    norm: String,
}

/// When speakers are used instead of headphones, the mic hears the other people too.
/// A `Me` line that matches an overlapping `Them` line is that echo.
#[derive(Default)]
pub struct EchoDeduper {
    recent: VecDeque<Seen>,
}

impl EchoDeduper {
    pub fn check(&mut self, source: Source, start_ms: i64, end_ms: i64, text: &str) -> EchoDecision {
        self.recent.retain(|s| s.end_ms >= end_ms - ECHO_WINDOW_MS);
        let counterpart = match source {
            Source::Me => Source::Them,
            Source::Them => Source::Me,
            Source::Room => return EchoDecision::Keep { remove: vec![] },
        };
        let norm = normalize(text);
        if norm.len() < ECHO_MIN_CHARS {
            return EchoDecision::Keep { remove: vec![] };
        }
        let matches: Vec<i64> = self
            .recent
            .iter()
            .filter(|s| {
                s.source == counterpart
                    && s.start_ms <= end_ms + ECHO_SLACK_MS
                    && start_ms <= s.end_ms + ECHO_SLACK_MS
                    && strsim::normalized_levenshtein(&s.norm, &norm) >= ECHO_SIMILARITY
            })
            .map(|s| s.id)
            .collect();
        match source {
            Source::Me if !matches.is_empty() => EchoDecision::Drop,
            Source::Them => {
                self.recent.retain(|s| !matches.contains(&s.id));
                EchoDecision::Keep { remove: matches }
            }
            _ => EchoDecision::Keep { remove: vec![] },
        }
    }

    /// Remembers a saved line so later lines can be compared with it.
    pub fn record(&mut self, id: i64, source: Source, start_ms: i64, end_ms: i64, text: &str) {
        if source != Source::Room {
            self.recent.push_back(Seen { id, source, start_ms, end_ms, norm: normalize(text) });
        }
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p cluely-core filter::`
Expected: `10 passed`.

- [ ] **Step 5: Commit**

```bash
git add crates/core
git commit -m "feat(core): add Whisper hallucination filter and mic echo dedupe"
```

---

### Task 6: Whisper transcriber

**Files:**
- Create: `crates/core/src/transcribe.rs`, `crates/core/tests/whisper_fixture.rs`, `scripts/get-test-model.ps1`
- Modify: `crates/core/src/lib.rs` (add `pub mod transcribe;`)

**Interfaces:**
- Produces (`cluely_core::transcribe`):
  - `pub const MIN_SAMPLES: usize = 17_600`
  - `fn pad_to_min(pcm: &[f32]) -> Cow<'_, [f32]>`
  - `struct RawSegment { start_ms: i64, end_ms: i64, text: String, no_speech_prob: f32 }` (times relative to the chunk)
  - `trait Transcriber: Send { fn transcribe(&mut self, pcm: &[f32]) -> anyhow::Result<Vec<RawSegment>>; }`
  - `WhisperTranscriber::load(model_path: &Path, language: &str) -> anyhow::Result<WhisperTranscriber>` (implements `Transcriber`)

- [ ] **Step 1: Write the failing unit tests**

Create `crates/core/src/transcribe.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_short_audio_with_trailing_silence() {
        let pcm = vec![0.5f32; 6_400]; // 0.4 s
        let padded = pad_to_min(&pcm);
        assert_eq!(padded.len(), MIN_SAMPLES);
        assert!(padded[..6_400].iter().all(|&s| s == 0.5));
        assert!(padded[6_400..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn leaves_long_audio_untouched() {
        let pcm = vec![0.1f32; 32_000];
        assert!(matches!(pad_to_min(&pcm), std::borrow::Cow::Borrowed(_)));
    }
}
```

Add `pub mod transcribe;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p cluely-core transcribe::`
Expected: compile error (`pad_to_min` not found).

- [ ] **Step 3: Implement above the test module**

```rust
//! Speech-to-text with whisper.cpp.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{Context, Result};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

/// whisper.cpp returns no segments for input shorter than 1 s, so shorter chunks are padded to 1.1 s.
pub const MIN_SAMPLES: usize = 17_600;

#[derive(Debug, Clone, PartialEq)]
pub struct RawSegment {
    /// Milliseconds from the start of the transcribed audio.
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
    pub no_speech_prob: f32,
}

pub trait Transcriber: Send {
    /// Transcribes 16 kHz mono audio.
    fn transcribe(&mut self, pcm: &[f32]) -> Result<Vec<RawSegment>>;
}

pub fn pad_to_min(pcm: &[f32]) -> Cow<'_, [f32]> {
    if pcm.len() >= MIN_SAMPLES {
        Cow::Borrowed(pcm)
    } else {
        let mut padded = pcm.to_vec();
        padded.resize(MIN_SAMPLES, 0.0);
        Cow::Owned(padded)
    }
}

pub struct WhisperTranscriber {
    _ctx: WhisperContext,
    state: WhisperState,
    language: String,
    threads: i32,
}

impl WhisperTranscriber {
    /// Loads a ggml model. Uses the GPU when the crate is built with the `cuda` feature.
    pub fn load(model_path: &Path, language: &str) -> Result<Self> {
        let mut params = WhisperContextParameters::default();
        params.flash_attn = true;
        let ctx = WhisperContext::new_with_params(model_path, params)
            .with_context(|| format!("loading Whisper model {}", model_path.display()))?;
        let state = ctx.create_state().context("creating Whisper state")?;
        let threads = std::thread::available_parallelism().map(|n| n.get().min(8) as i32).unwrap_or(4);
        Ok(Self { _ctx: ctx, state, language: language.to_string(), threads })
    }
}

impl Transcriber for WhisperTranscriber {
    fn transcribe(&mut self, pcm: &[f32]) -> Result<Vec<RawSegment>> {
        let audio = pad_to_min(pcm);
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(self.language.as_str()));
        params.set_n_threads(self.threads);
        // Each chunk stands alone: conditioning on earlier text causes repetition loops.
        params.set_no_context(true);
        params.set_suppress_nst(true);
        // No temperature fallback: retries add latency and tend to produce hallucinations.
        params.set_temperature_inc(0.0);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        self.state.full(params, &audio).context("running Whisper")?;

        let mut out = Vec::new();
        for segment in self.state.as_iter() {
            out.push(RawSegment {
                // whisper.cpp timestamps are in centiseconds.
                start_ms: segment.start_timestamp() * 10,
                end_ms: segment.end_timestamp() * 10,
                text: segment.to_str_lossy()?.trim().to_string(),
                no_speech_prob: segment.no_speech_probability(),
            });
        }
        Ok(out)
    }
}
```

- [ ] **Step 4: Run the unit tests to verify they pass**

Run: `cargo test -p cluely-core transcribe::`
Expected: `2 passed`.

- [ ] **Step 5: Create `scripts/get-test-model.ps1`**

```powershell
# Downloads the tiny English Whisper model used by the ignored integration tests.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$dir = Join-Path $PSScriptRoot "..\target\test-models"
New-Item -ItemType Directory -Force $dir | Out-Null
$dest = Join-Path $dir "ggml-tiny.en.bin"
$expected = "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f"
if (-not (Test-Path $dest)) {
    Invoke-WebRequest "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin" -OutFile $dest
}
$actual = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) {
    Remove-Item $dest
    throw "checksum mismatch: $actual"
}
"OK: $dest"
```

- [ ] **Step 6: Write the integration tests**

Create `crates/core/tests/whisper_fixture.rs`:

```rust
//! Runs real Whisper on the TTS fixtures. Needs `scripts/get-test-model.ps1` first:
//!     cargo test -p cluely-core --test whisper_fixture -- --ignored

use std::path::{Path, PathBuf};

use cluely_core::transcribe::{Transcriber, WhisperTranscriber};

fn model() -> PathBuf {
    std::env::var_os("CLUELY_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-models/ggml-tiny.en.bin"))
}

fn load(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    hound::WavReader::open(path)
        .unwrap()
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect()
}

/// Cuts leading and trailing samples quieter than -40 dBFS.
fn trim_silence(audio: &[f32]) -> &[f32] {
    let loud = |s: &&f32| s.abs() > 0.01;
    let start = audio.iter().position(|s| loud(&s)).unwrap_or(0);
    let end = audio.iter().rposition(|s| loud(&s)).map_or(start, |i| i + 1);
    &audio[start..end]
}

fn text_of(t: &mut WhisperTranscriber, audio: &[f32]) -> String {
    t.transcribe(audio).unwrap().iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ").to_lowercase()
}

#[test]
#[ignore = "needs a Whisper model; run scripts/get-test-model.ps1"]
fn transcribes_sentences() {
    let mut t = WhisperTranscriber::load(&model(), "en").unwrap();
    let text = text_of(&mut t, &load("hello.wav"));
    assert!(text.contains("quick brown fox"), "{text}");
}

#[test]
#[ignore = "needs a Whisper model; run scripts/get-test-model.ps1"]
fn transcribes_a_word_shorter_than_one_second() {
    let mut t = WhisperTranscriber::load(&model(), "en").unwrap();
    let audio = load("yes.wav");
    let word = trim_silence(&audio);
    assert!(word.len() < 16_000, "fixture word is {} samples; it must be under 1 s", word.len());
    let text = text_of(&mut t, word);
    assert!(text.contains("yes"), "{text:?}");
}
```

- [ ] **Step 7: Run the integration tests**

```bash
powershell -ExecutionPolicy Bypass -File scripts/get-test-model.ps1
cargo test -p cluely-core --test whisper_fixture -- --ignored
```

Expected: `OK: ...ggml-tiny.en.bin`, then `2 passed`. If `transcribes_a_word_shorter_than_one_second` fails with empty text, padding isn't being applied. Check that `transcribe` passes `&audio` (the padded copy), not `pcm`.

- [ ] **Step 8: Commit**

```bash
git add crates/core scripts/get-test-model.ps1
git commit -m "feat(core): add Whisper transcriber with short-input padding"
```

---

### Task 7: Verified model download

**Files:**
- Create: `crates/core/src/models.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod models;`)

**Interfaces:**
- Produces (`cluely_core::models`):
  - `struct ModelSpec { file_name: &'static str, url: &'static str, sha256: &'static str, size: u64 }`
  - `pub const WHISPER_MODEL: ModelSpec`
  - `fn model_path(dir: &Path, spec: &ModelSpec) -> PathBuf`
  - `fn is_installed(dir: &Path, spec: &ModelSpec) -> bool`
  - `fn write_verified(reader: impl Read, dest: &Path, sha256: &str, size: u64, progress: impl FnMut(u64, u64)) -> Result<()>`
  - `fn download(dir: &Path, spec: &ModelSpec, progress: impl FnMut(u64, u64)) -> Result<PathBuf>` (blocking)

- [ ] **Step 1: Write the failing tests**

Create `crates/core/src/models.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const HELLO_SHA: &str = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    #[test]
    fn writes_file_when_hash_and_size_match() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        let mut calls = Vec::new();
        write_verified(Cursor::new(b"hello world".to_vec()), &dest, HELLO_SHA, 11, |d, t| calls.push((d, t))).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world");
        assert_eq!(calls.last(), Some(&(11, 11)));
        assert!(!dest.with_extension("part").exists());
    }

    #[test]
    fn rejects_wrong_hash_and_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        let err = write_verified(Cursor::new(b"hello wOrld".to_vec()), &dest, HELLO_SHA, 11, |_, _| {}).unwrap_err();
        assert!(err.to_string().contains("corrupted"), "{err}");
        assert!(!dest.exists());
        assert!(!dest.with_extension("part").exists());
    }

    #[test]
    fn rejects_truncated_download() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        assert!(write_verified(Cursor::new(b"hello".to_vec()), &dest, HELLO_SHA, 11, |_, _| {}).is_err());
        assert!(!dest.exists());
    }

    #[test]
    fn is_installed_checks_the_size() {
        let dir = tempfile::tempdir().unwrap();
        let spec = ModelSpec { file_name: "m.bin", url: "", sha256: HELLO_SHA, size: 11 };
        assert!(!is_installed(dir.path(), &spec));
        std::fs::write(model_path(dir.path(), &spec), b"hello").unwrap();
        assert!(!is_installed(dir.path(), &spec));
        std::fs::write(model_path(dir.path(), &spec), b"hello world").unwrap();
        assert!(is_installed(dir.path(), &spec));
    }
}
```

Add `pub mod models;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p cluely-core models::`
Expected: compile errors (`write_verified`, `ModelSpec` not found).

- [ ] **Step 3: Implement above the test module**

```rust
//! First-run download of the Whisper model, verified by size and SHA-256.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub const WHISPER_MODEL: ModelSpec = ModelSpec {
    file_name: "ggml-large-v3-turbo-q8_0.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
    sha256: "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1",
    size: 874_188_075,
};

pub fn model_path(dir: &Path, spec: &ModelSpec) -> PathBuf {
    dir.join(spec.file_name)
}

/// True when the model file exists with the expected size. The hash is verified once, at download.
pub fn is_installed(dir: &Path, spec: &ModelSpec) -> bool {
    fs::metadata(model_path(dir, spec)).map(|m| m.len() == spec.size).unwrap_or(false)
}

/// Copies `reader` into `dest`, checking size and SHA-256. Data goes to a `.part` file first, renamed only when both match.
pub fn write_verified(
    mut reader: impl Read,
    dest: &Path,
    sha256: &str,
    size: u64,
    mut progress: impl FnMut(u64, u64),
) -> Result<()> {
    let part = dest.with_extension("part");
    let mut file = File::create(&part).with_context(|| format!("creating {}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut done: u64 = 0;
    loop {
        let n = reader.read(&mut buf).context("reading download")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        done += n as u64;
        progress(done, size);
    }
    file.flush()?;
    drop(file);

    let actual: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if done != size || actual != sha256 {
        let _ = fs::remove_file(&part);
        bail!("download corrupted: got {done} bytes with SHA-256 {actual}, expected {size} bytes with SHA-256 {sha256}");
    }
    fs::rename(&part, dest).with_context(|| format!("moving model into {}", dest.display()))?;
    Ok(())
}

/// Downloads `spec` into `dir`. Blocking; call it from a worker thread.
pub fn download(dir: &Path, spec: &ModelSpec, progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let client = reqwest::blocking::Client::builder().timeout(None::<std::time::Duration>).build()?;
    let response = client.get(spec.url).send()?.error_for_status()?;
    let dest = model_path(dir, spec);
    write_verified(response, &dest, spec.sha256, spec.size, progress)?;
    Ok(dest)
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p cluely-core models::`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add crates/core
git commit -m "feat(core): add verified Whisper model download"
```

---

### Task 8: Pipeline (per-source processing + transcription worker)

**Files:**
- Create: `crates/core/src/pipeline.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod pipeline;`)

**Interfaces:**
- Consumes:
  - `Resampler::new/process` (Task 3)
  - `Chunker`, `ChunkerConfig`, `SpeechChunk`, `SpeechDetector`, `FRAME`, `FRAME_MS` (Task 4)
  - `is_hallucination`, `NO_SPEECH_MAX`, `EchoDeduper`, `EchoDecision` (Task 5)
  - `Transcriber`, `RawSegment` (Task 6)
  - `Store::insert_segment`, `delete_segments` (Task 2)
  - `crate::lock` (Task 1)
- Produces (`cluely_core::pipeline`):
  - `struct RawAudio { source: Source, samples: Vec<f32>, channels: u16, rate: u32, captured_at_ms: i64 }`: interleaved device audio; `captured_at_ms` is session time when the packet arrived (its end)
  - `struct SessionClock` (`Copy`) with `start() -> SessionClock`, `now_ms(&self) -> i64`
  - `struct SourceContext { tx: Sender<RawAudio>, clock: SessionClock, paused: Arc<AtomicBool>, warnings: Sender<String> }` (`Clone`)
  - `trait AudioSource: Send { fn source(&self) -> Source; fn start(&mut self, ctx: SourceContext) -> Result<()>; fn stop(&mut self); }`
  - `trait PipelineSink: Send + Sync { fn on_segment(&self, &Segment); fn on_removed(&self, &[i64]); fn on_warning(&self, &str); }`
  - `struct PipelineDeps { store: Arc<Mutex<Store>>, transcriber: Arc<Mutex<dyn Transcriber>>, detector_factory: Box<dyn Fn() -> Result<Box<dyn SpeechDetector>> + Send>, sink: Arc<dyn PipelineSink> }`
  - `Pipeline::start(session_id: i64, sources: Vec<Box<dyn AudioSource>>, deps: PipelineDeps) -> Result<Pipeline>`; `pause(&self)`, `resume(&self)`, `is_paused(&self) -> bool`, `stop(self)`
  - `SourceProcessor::new(Source)`, `push(&mut self, &RawAudio, &mut dyn SpeechDetector) -> Vec<SpeechChunk>`, `flush(&mut self) -> Option<SpeechChunk>`

- [ ] **Step 1: Write the failing tests**

Create `crates/core/src/pipeline.rs` with:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::RawSegment;
    use crate::types::Mode;
    use std::f32::consts::PI;

    /// Speech iff the frame is louder than -40 dBFS. Deterministic stand-in for Silero.
    struct EnergyDetector;
    impl SpeechDetector for EnergyDetector {
        fn speech_prob(&mut self, frame: &[f32]) -> f32 {
            let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            if rms > 0.01 { 1.0 } else { 0.0 }
        }
    }

    /// 10 ms packets of a 440 Hz tone; `plan` is (seconds, amplitude) where amplitude 0 is silence.
    fn tone_packets(source: Source, rate: u32, channels: u16, plan: &[(f32, f32)], start_ms: f64) -> Vec<RawAudio> {
        let per_packet = (rate / 100) as usize;
        let mut out = Vec::new();
        let mut t = start_ms;
        let mut n = 0usize;
        for &(secs, amp) in plan {
            for _ in 0..(secs * 100.0).round() as usize {
                let mut samples = Vec::with_capacity(per_packet * channels as usize);
                for _ in 0..per_packet {
                    let s = amp * (2.0 * PI * 440.0 * n as f32 / rate as f32).sin();
                    n += 1;
                    for _ in 0..channels {
                        samples.push(s);
                    }
                }
                t += 10.0;
                out.push(RawAudio { source, samples, channels, rate, captured_at_ms: t.round() as i64 });
            }
        }
        out
    }

    fn run_processor(packets: &[RawAudio]) -> Vec<SpeechChunk> {
        let mut p = SourceProcessor::new(packets[0].source);
        let mut det = EnergyDetector;
        let mut out = Vec::new();
        for pkt in packets {
            out.extend(p.push(pkt, &mut det));
        }
        out.extend(p.flush());
        out
    }

    #[test]
    fn processor_turns_device_audio_into_a_timed_chunk() {
        let chunks = run_processor(&tone_packets(Source::Them, 48_000, 2, &[(1.0, 0.0), (1.0, 0.3), (1.5, 0.0)], 0.0));
        assert_eq!(chunks.len(), 1);
        assert!((850..=1_000).contains(&chunks[0].start_ms), "start {}", chunks[0].start_ms);
        assert!((16_000..=20_000).contains(&chunks[0].samples.len()), "len {}", chunks[0].samples.len());
    }

    #[test]
    fn processor_resyncs_after_a_gap_in_the_audio() {
        let mut packets = tone_packets(Source::Me, 48_000, 1, &[(0.5, 0.3)], 0.0);
        packets.extend(tone_packets(Source::Me, 48_000, 1, &[(0.5, 0.3), (1.0, 0.0)], 5_000.0));
        let chunks = run_processor(&packets);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].start_ms, 0);
        assert_eq!(chunks[1].start_ms, 5_000);
    }

    #[test]
    fn processor_survives_a_device_format_change() {
        let mut packets = tone_packets(Source::Them, 48_000, 2, &[(0.5, 0.3)], 0.0);
        packets.extend(tone_packets(Source::Them, 44_100, 1, &[(0.5, 0.3), (1.0, 0.0)], 500.0));
        let chunks = run_processor(&packets);
        assert_eq!(chunks.len(), 2);
        assert!((499..=501).contains(&chunks[1].start_ms), "start {}", chunks[1].start_ms);
    }

    struct ScriptedSource {
        source: Source,
        packets: Vec<RawAudio>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl ScriptedSource {
        fn new(source: Source, packets: Vec<RawAudio>) -> Self {
            Self { source, packets, thread: None }
        }
    }
    impl AudioSource for ScriptedSource {
        fn source(&self) -> Source {
            self.source
        }
        fn start(&mut self, ctx: SourceContext) -> Result<()> {
            let packets = std::mem::take(&mut self.packets);
            self.thread = Some(std::thread::spawn(move || {
                for p in packets {
                    let _ = ctx.tx.send(p);
                }
            }));
            Ok(())
        }
        fn stop(&mut self) {
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    struct FailingSource(Source);
    impl AudioSource for FailingSource {
        fn source(&self) -> Source {
            self.0
        }
        fn start(&mut self, _ctx: SourceContext) -> Result<()> {
            anyhow::bail!("device is blocked")
        }
        fn stop(&mut self) {}
    }

    struct FakeTranscriber {
        text: String,
    }
    impl Transcriber for FakeTranscriber {
        fn transcribe(&mut self, pcm: &[f32]) -> Result<Vec<RawSegment>> {
            Ok(vec![RawSegment { start_ms: 0, end_ms: (pcm.len() / 16) as i64, text: self.text.clone(), no_speech_prob: 0.0 }])
        }
    }

    #[derive(Default)]
    struct MemorySink {
        segments: Mutex<Vec<Segment>>,
        removed: Mutex<Vec<i64>>,
        warnings: Mutex<Vec<String>>,
    }
    impl PipelineSink for MemorySink {
        fn on_segment(&self, s: &Segment) {
            self.segments.lock().unwrap().push(s.clone());
        }
        fn on_removed(&self, ids: &[i64]) {
            self.removed.lock().unwrap().extend_from_slice(ids);
        }
        fn on_warning(&self, m: &str) {
            self.warnings.lock().unwrap().push(m.to_string());
        }
    }

    fn setup() -> (Arc<Mutex<Store>>, i64, Arc<MemorySink>) {
        let store = Store::open_in_memory().unwrap();
        let id = store.create_session(Mode::Meeting, false, 0).unwrap().id;
        (Arc::new(Mutex::new(store)), id, Arc::new(MemorySink::default()))
    }

    fn deps(store: &Arc<Mutex<Store>>, text: &str, sink: &Arc<MemorySink>) -> PipelineDeps {
        PipelineDeps {
            store: store.clone(),
            transcriber: Arc::new(Mutex::new(FakeTranscriber { text: text.to_string() })),
            detector_factory: Box::new(|| -> Result<Box<dyn SpeechDetector>> { Ok(Box::new(EnergyDetector) as Box<dyn SpeechDetector>) }),
            sink: sink.clone(),
        }
    }

    fn speech(source: Source) -> Vec<RawAudio> {
        tone_packets(source, 48_000, 2, &[(0.5, 0.0), (1.0, 0.3), (1.0, 0.0)], 0.0)
    }

    #[test]
    fn transcribes_saves_and_reports_a_segment() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![Box::new(ScriptedSource::new(Source::Them, speech(Source::Them)))];
        Pipeline::start(id, sources, deps(&store, "hello there everyone", &sink)).unwrap().stop();

        let saved = store.lock().unwrap().segments(id).unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].source, Source::Them);
        assert_eq!(saved[0].text, "hello there everyone");
        assert!((300..=500).contains(&saved[0].start_ms), "start {}", saved[0].start_ms);
        assert_eq!(sink.segments.lock().unwrap().len(), 1);
    }

    #[test]
    fn mic_echo_of_system_audio_is_not_kept() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![
            Box::new(ScriptedSource::new(Source::Me, speech(Source::Me))),
            Box::new(ScriptedSource::new(Source::Them, speech(Source::Them))),
        ];
        Pipeline::start(id, sources, deps(&store, "we should ship on friday", &sink)).unwrap().stop();

        let saved = store.lock().unwrap().segments(id).unwrap();
        assert_eq!(saved.len(), 1, "{saved:?}");
        assert_eq!(saved[0].source, Source::Them);
    }

    #[test]
    fn hallucinations_are_not_saved() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![Box::new(ScriptedSource::new(Source::Them, speech(Source::Them)))];
        Pipeline::start(id, sources, deps(&store, "Thanks for watching!", &sink)).unwrap().stop();
        assert!(store.lock().unwrap().segments(id).unwrap().is_empty());
    }

    #[test]
    fn a_blocked_source_warns_but_the_other_keeps_working() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![
            Box::new(FailingSource(Source::Me)),
            Box::new(ScriptedSource::new(Source::Them, speech(Source::Them))),
        ];
        Pipeline::start(id, sources, deps(&store, "hello there everyone", &sink)).unwrap().stop();

        let warnings = sink.warnings.lock().unwrap().clone();
        assert!(warnings.iter().any(|w| w.contains("Microphone") && w.contains("device is blocked")), "{warnings:?}");
        assert_eq!(store.lock().unwrap().segments(id).unwrap().len(), 1);
    }

    #[test]
    fn start_fails_when_no_source_works() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![Box::new(FailingSource(Source::Me)), Box::new(FailingSource(Source::Them))];
        let err = Pipeline::start(id, sources, deps(&store, "x", &sink)).err().expect("should fail");
        assert!(err.to_string().contains("no audio source"), "{err}");
    }

    #[test]
    fn pause_flag_is_shared_with_sources() {
        let (store, id, sink) = setup();
        let sources: Vec<Box<dyn AudioSource>> = vec![Box::new(ScriptedSource::new(Source::Them, Vec::new()))];
        let p = Pipeline::start(id, sources, deps(&store, "x", &sink)).unwrap();
        assert!(!p.is_paused());
        p.pause();
        assert!(p.is_paused());
        p.resume();
        assert!(!p.is_paused());
        p.stop();
    }
}
```

Add `pub mod pipeline;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p cluely-core pipeline::`
Expected: compile errors (`RawAudio`, `SourceProcessor`, `Pipeline` not found).

- [ ] **Step 3: Implement above the test module**

```rust
//! Wires capture → resample → VAD chunking (one thread per source) → Whisper → filters → store.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};

use crate::filter::{is_hallucination, EchoDecision, EchoDeduper, NO_SPEECH_MAX};
use crate::lock;
use crate::resample::Resampler;
use crate::store::Store;
use crate::transcribe::Transcriber;
use crate::types::{NewSegment, Segment, Source};
use crate::vad::{Chunker, ChunkerConfig, SpeechChunk, SpeechDetector, FRAME, FRAME_MS};

/// A packet of captured audio in the device's native format (interleaved).
#[derive(Debug, Clone)]
pub struct RawAudio {
    pub source: Source,
    pub samples: Vec<f32>,
    pub channels: u16,
    pub rate: u32,
    /// Session time when the packet arrived, i.e. the time of its last sample.
    pub captured_at_ms: i64,
}

/// Milliseconds since the session started, shared by every source.
#[derive(Debug, Clone, Copy)]
pub struct SessionClock {
    start: Instant,
}

impl SessionClock {
    pub fn start() -> Self {
        Self { start: Instant::now() }
    }

    pub fn now_ms(&self) -> i64 {
        self.start.elapsed().as_millis() as i64
    }
}

/// Everything a capture backend needs to deliver audio.
#[derive(Clone)]
pub struct SourceContext {
    pub tx: Sender<RawAudio>,
    pub clock: SessionClock,
    /// While set, sources drop audio instead of sending it.
    pub paused: Arc<AtomicBool>,
    pub warnings: Sender<String>,
}

/// One capture backend (mic, loopback, or a test double).
pub trait AudioSource: Send {
    fn source(&self) -> Source;
    /// Starts delivering audio. Errors if the device can't be opened at all; the source must then drop `ctx`.
    fn start(&mut self, ctx: SourceContext) -> Result<()>;
    /// Stops capture and drops every clone of the context's senders.
    fn stop(&mut self);
}

/// Receives pipeline output. The app implements it to forward events to the UI.
pub trait PipelineSink: Send + Sync {
    fn on_segment(&self, segment: &Segment);
    fn on_removed(&self, ids: &[i64]);
    fn on_warning(&self, message: &str);
}

pub struct PipelineDeps {
    pub store: Arc<Mutex<Store>>,
    pub transcriber: Arc<Mutex<dyn Transcriber>>,
    /// Called once per source; each source thread gets its own detector state.
    pub detector_factory: Box<dyn Fn() -> Result<Box<dyn SpeechDetector>> + Send>,
    pub sink: Arc<dyn PipelineSink>,
}

/// If the next packet starts this far from where the previous one ended, the stream restarted or was paused.
const GAP_RESYNC_MS: f64 = 500.0;
/// With no audio for this long, the open chunk is flushed (pause, silence on loopback, device loss).
const IDLE_FLUSH: Duration = Duration::from_millis(700);

/// Turns one source's raw packets into speech chunks. Pure and single-threaded, so it's testable without devices.
pub struct SourceProcessor {
    resampler: Option<(u32, u16, Resampler)>,
    /// 16 kHz samples not yet scored by the detector.
    pending: Vec<f32>,
    /// Session time of `pending[0]`.
    base_ms: f64,
    /// Where the next packet should start if the stream is contiguous.
    expected_next_ms: Option<f64>,
    chunker: Chunker,
}

impl SourceProcessor {
    pub fn new(source: Source) -> Self {
        Self {
            resampler: None,
            pending: Vec::new(),
            base_ms: 0.0,
            expected_next_ms: None,
            chunker: Chunker::new(source, ChunkerConfig::default()),
        }
    }

    pub fn push(&mut self, pkt: &RawAudio, detector: &mut dyn SpeechDetector) -> Vec<SpeechChunk> {
        let mut out = Vec::new();
        let frames = pkt.samples.len() / pkt.channels.max(1) as usize;
        let dur_ms = frames as f64 * 1000.0 / pkt.rate as f64;
        let start_ms = pkt.captured_at_ms as f64 - dur_ms;

        let same_format = matches!(&self.resampler, Some((rate, ch, _)) if *rate == pkt.rate && *ch == pkt.channels);
        let contiguous = self.expected_next_ms.is_some_and(|e| (start_ms - e).abs() <= GAP_RESYNC_MS);
        if !same_format || !contiguous {
            out.extend(self.chunker.flush());
            self.resampler = Some((pkt.rate, pkt.channels, Resampler::new(pkt.rate, pkt.channels)));
            self.pending.clear();
            self.base_ms = start_ms;
        }
        self.expected_next_ms = Some(start_ms + dur_ms);

        let (_, _, resampler) = self.resampler.as_mut().expect("set above");
        self.pending.extend(resampler.process(&pkt.samples));

        let mut used = 0;
        while self.pending.len() - used >= FRAME {
            let frame = &self.pending[used..used + FRAME];
            let prob = detector.speech_prob(frame);
            if let Some(chunk) = self.chunker.push(frame, prob, self.base_ms.round() as i64) {
                out.push(chunk);
            }
            used += FRAME;
            self.base_ms += FRAME_MS as f64;
        }
        self.pending.drain(..used);
        out
    }

    pub fn flush(&mut self) -> Option<SpeechChunk> {
        self.chunker.flush()
    }
}

pub struct Pipeline {
    sources: Vec<Box<dyn AudioSource>>,
    paused: Arc<AtomicBool>,
    processors: Vec<JoinHandle<()>>,
    worker: Option<JoinHandle<()>>,
    warn_forwarder: Option<JoinHandle<()>>,
}

impl Pipeline {
    /// Starts every source. Sources that fail are reported as warnings; fails only if none start.
    pub fn start(session_id: i64, mut sources: Vec<Box<dyn AudioSource>>, deps: PipelineDeps) -> Result<Pipeline> {
        let clock = SessionClock::start();
        let paused = Arc::new(AtomicBool::new(false));
        let (chunk_tx, chunk_rx) = unbounded::<SpeechChunk>();
        let (warn_tx, warn_rx) = unbounded::<String>();

        let mut processors = Vec::new();
        let mut started = 0;
        for src in sources.iter_mut() {
            let source = src.source();
            let (raw_tx, raw_rx) = unbounded::<RawAudio>();
            let detector = (deps.detector_factory)()?;
            let out = chunk_tx.clone();
            processors.push(
                std::thread::Builder::new()
                    .name(format!("audio-{}", source.as_str()))
                    .spawn(move || process_source(source, raw_rx, detector, out))?,
            );
            let ctx = SourceContext { tx: raw_tx, clock, paused: paused.clone(), warnings: warn_tx.clone() };
            match src.start(ctx) {
                Ok(()) => started += 1,
                Err(e) => deps.sink.on_warning(&format!("{} unavailable: {e:#}", source.label())),
            }
        }
        drop(chunk_tx);
        drop(warn_tx);

        if started == 0 {
            // Every source dropped its sender, so the processor threads exit on their own.
            for p in processors {
                let _ = p.join();
            }
            bail!("no audio source could be started");
        }

        let worker_sink = deps.sink.clone();
        let warn_sink = deps.sink.clone();
        let (store, transcriber) = (deps.store, deps.transcriber);
        let worker = std::thread::Builder::new()
            .name("transcribe".into())
            .spawn(move || transcribe_worker(session_id, chunk_rx, transcriber, store, worker_sink))?;
        let warn_forwarder = std::thread::Builder::new().name("capture-warnings".into()).spawn(move || {
            for message in warn_rx {
                warn_sink.on_warning(&message);
            }
        })?;

        Ok(Pipeline { sources, paused, processors, worker: Some(worker), warn_forwarder: Some(warn_forwarder) })
    }

    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    /// Stops capture and blocks until every pending chunk is transcribed and saved.
    pub fn stop(mut self) {
        for s in self.sources.iter_mut() {
            s.stop();
        }
        for p in self.processors.drain(..) {
            let _ = p.join();
        }
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        if let Some(f) = self.warn_forwarder.take() {
            let _ = f.join();
        }
    }
}

fn process_source(source: Source, rx: Receiver<RawAudio>, mut detector: Box<dyn SpeechDetector>, out: Sender<SpeechChunk>) {
    let mut processor = SourceProcessor::new(source);
    loop {
        match rx.recv_timeout(IDLE_FLUSH) {
            Ok(pkt) => {
                for chunk in processor.push(&pkt, detector.as_mut()) {
                    let _ = out.send(chunk);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(chunk) = processor.flush() {
                    let _ = out.send(chunk);
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                if let Some(chunk) = processor.flush() {
                    let _ = out.send(chunk);
                }
                return;
            }
        }
    }
}

fn transcribe_worker(
    session_id: i64,
    rx: Receiver<SpeechChunk>,
    transcriber: Arc<Mutex<dyn Transcriber>>,
    store: Arc<Mutex<Store>>,
    sink: Arc<dyn PipelineSink>,
) {
    let mut echoes = EchoDeduper::default();
    for chunk in rx {
        let started = Instant::now();
        let result = lock(&transcriber).transcribe(&chunk.samples);
        let chunk_ms = (chunk.samples.len() / 16) as i64;
        log::info!(
            "transcribed {chunk_ms} ms of {} audio in {} ms",
            chunk.source.as_str(),
            started.elapsed().as_millis()
        );
        let raw = match result {
            Ok(raw) => raw,
            Err(e) => {
                sink.on_warning(&format!("Transcription failed: {e:#}"));
                continue;
            }
        };

        for r in raw {
            let text = r.text.trim();
            if r.no_speech_prob > NO_SPEECH_MAX || is_hallucination(text) {
                continue;
            }
            // Clamp to the real chunk length; the padded tail added for short chunks isn't audio.
            let rel_start = r.start_ms.clamp(0, chunk_ms);
            let rel_end = r.end_ms.clamp(rel_start, chunk_ms);
            let (start_ms, end_ms) = (chunk.start_ms + rel_start, chunk.start_ms + rel_end);

            let remove = match echoes.check(chunk.source, start_ms, end_ms, text) {
                EchoDecision::Drop => continue,
                EchoDecision::Keep { remove } => remove,
            };
            let saved = {
                let store = lock(&store);
                if !remove.is_empty() {
                    if let Err(e) = store.delete_segments(&remove) {
                        log::warn!("could not delete echo segments: {e:#}");
                    }
                }
                store.insert_segment(&NewSegment { session_id, source: chunk.source, start_ms, end_ms, text: text.to_string() })
            };
            match saved {
                Ok(segment) => {
                    echoes.record(segment.id, segment.source, segment.start_ms, segment.end_ms, &segment.text);
                    if !remove.is_empty() {
                        sink.on_removed(&remove);
                    }
                    sink.on_segment(&segment);
                }
                Err(e) => sink.on_warning(&format!("Could not save transcript: {e:#}")),
            }
        }
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p cluely-core pipeline::`
Expected: `9 passed`.

- [ ] **Step 5: Run the whole core suite**

Run: `cargo test -p cluely-core`
Expected: all unit tests pass (`45 passed`); the 2 Whisper tests are listed as ignored.

- [ ] **Step 6: Commit**

```bash
git add crates/core
git commit -m "feat(core): add capture-to-store pipeline with per-source chunking and echo dedupe"
```

---

### Task 9: Real audio capture (mic + loopback)

**Files:**
- Create: `crates/core/src/capture.rs`, `crates/core/tests/capture_smoke.rs`
- Modify: `crates/core/src/lib.rs` (add `pub mod capture;`)

**Interfaces:**
- Consumes: `AudioSource`, `RawAudio`, `SourceContext` (Task 8); `Source::label` (Task 2)
- Produces: `cluely_core::capture::CpalSource::new(Source) -> CpalSource` (implements `AudioSource`). `Source::Them` = loopback of the default output device; `Me`/`Room` = default input device.

- [ ] **Step 1: Implement `crates/core/src/capture.rs`**

```rust
//! WASAPI capture through cpal: the default microphone, or loopback of the default output device.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SizedSample};

use crate::pipeline::{AudioSource, RawAudio, SourceContext};
use crate::types::Source;

/// Captures one source and reopens the stream when Windows switches the default device.
pub struct CpalSource {
    source: Source,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl CpalSource {
    pub fn new(source: Source) -> Self {
        Self { source, stop: Arc::new(AtomicBool::new(false)), thread: None }
    }
}

impl AudioSource for CpalSource {
    fn source(&self) -> Source {
        self.source
    }

    fn start(&mut self, ctx: SourceContext) -> Result<()> {
        // Open once up front so a missing or blocked device is reported to the caller.
        let first = open_stream(self.source, &ctx)?;
        let stop = self.stop.clone();
        let source = self.source;
        self.thread = Some(
            std::thread::Builder::new()
                .name(format!("capture-{}", source.as_str()))
                .spawn(move || supervise(source, ctx, first, stop))?,
        );
        Ok(())
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct OpenStream {
    _stream: cpal::Stream,
    /// Set by the error callback when the device went away or the default changed.
    invalidated: Arc<AtomicBool>,
}

/// Keeps a stream open until told to stop, reopening it after device changes.
fn supervise(source: Source, ctx: SourceContext, first: OpenStream, stop: Arc<AtomicBool>) {
    let mut current = Some(first);
    let mut reported_missing = false;
    while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(200));
        let needs_reopen = current.as_ref().map_or(true, |s| s.invalidated.load(Ordering::SeqCst));
        if !needs_reopen {
            continue;
        }
        if current.take().is_some() {
            let _ = ctx.warnings.send(format!("{} device changed. Reconnecting…", source.label()));
        }
        match open_stream(source, &ctx) {
            Ok(stream) => {
                current = Some(stream);
                reported_missing = false;
            }
            Err(e) => {
                if !reported_missing {
                    let _ = ctx.warnings.send(format!("{} unavailable: {e:#}. Retrying…", source.label()));
                    reported_missing = true;
                }
                std::thread::sleep(Duration::from_millis(800));
            }
        }
    }
    // Dropping the stream and `ctx` releases every sender, which lets the processor thread finish.
}

fn open_stream(source: Source, ctx: &SourceContext) -> Result<OpenStream> {
    let host = cpal::default_host();
    let (device, config) = match source {
        Source::Them => {
            let device = host.default_output_device().ok_or_else(|| anyhow!("no output device"))?;
            let config = device.default_output_config()?;
            (device, config)
        }
        Source::Me | Source::Room => {
            let device = host.default_input_device().ok_or_else(|| anyhow!("no microphone found"))?;
            let config = device
                .default_input_config()
                .context("check Settings → Privacy & security → Microphone")?;
            (device, config)
        }
    };

    let invalidated = Arc::new(AtomicBool::new(false));
    let format = config.sample_format();
    let stream_config: cpal::StreamConfig = config.into();
    // Building an input stream on an output device puts WASAPI into loopback mode.
    let stream = match format {
        cpal::SampleFormat::F32 => build::<f32>(&device, stream_config, source, ctx, &invalidated)?,
        cpal::SampleFormat::I16 => build::<i16>(&device, stream_config, source, ctx, &invalidated)?,
        cpal::SampleFormat::I32 => build::<i32>(&device, stream_config, source, ctx, &invalidated)?,
        other => bail!("unsupported sample format {other}"),
    };
    stream.play()?;
    Ok(OpenStream { _stream: stream, invalidated })
}

fn build<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    source: Source,
    ctx: &SourceContext,
    invalidated: &Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels;
    let rate = config.sample_rate;
    let tx = ctx.tx.clone();
    let clock = ctx.clock;
    let paused = ctx.paused.clone();
    let invalid = invalidated.clone();
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            if paused.load(Ordering::Relaxed) {
                return;
            }
            let samples = data.iter().map(|s| f32::from_sample(*s)).collect();
            let _ = tx.send(RawAudio { source, samples, channels, rate, captured_at_ms: clock.now_ms() });
        },
        move |err: cpal::Error| match err.kind() {
            cpal::ErrorKind::StreamInvalidated | cpal::ErrorKind::DeviceNotAvailable => {
                invalid.store(true, Ordering::SeqCst);
            }
            _ => log::warn!("audio stream error: {err}"),
        },
        None,
    )?;
    Ok(stream)
}
```

Add `pub mod capture;` to `crates/core/src/lib.rs`.

- [ ] **Step 2: Write the device smoke test**

Create `crates/core/tests/capture_smoke.rs`:

```rust
//! Opens the real default devices for 3 seconds. Play some audio (e.g. a YouTube video) while it runs:
//!     cargo test -p cluely-core --test capture_smoke -- --ignored --nocapture

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use cluely_core::capture::CpalSource;
use cluely_core::pipeline::{AudioSource, SessionClock, SourceContext};
use cluely_core::types::Source;

fn capture_for_3s(source: Source) -> (usize, usize) {
    let (tx, rx) = crossbeam_channel::unbounded();
    let (warn_tx, _warn_rx) = crossbeam_channel::unbounded();
    let ctx = SourceContext { tx, clock: SessionClock::start(), paused: Arc::new(AtomicBool::new(false)), warnings: warn_tx };
    let mut src = CpalSource::new(source);
    src.start(ctx).expect("device should open");
    std::thread::sleep(Duration::from_secs(3));
    src.stop();
    let packets: Vec<_> = rx.try_iter().collect();
    let samples = packets.iter().map(|p| p.samples.len()).sum();
    if let Some(p) = packets.first() {
        println!("{source:?}: {} Hz, {} ch, {} packets", p.rate, p.channels, packets.len());
    }
    (packets.len(), samples)
}

#[test]
#[ignore = "uses real audio devices"]
fn microphone_delivers_audio() {
    let (packets, samples) = capture_for_3s(Source::Me);
    assert!(packets > 50 && samples > 0, "mic delivered {packets} packets");
}

#[test]
#[ignore = "uses real audio devices; play audio while it runs"]
fn loopback_delivers_audio_while_something_plays() {
    let (packets, _) = capture_for_3s(Source::Them);
    assert!(packets > 50, "loopback delivered {packets} packets; is audio playing?");
}
```

Add `crossbeam-channel = "0.5"` to `[dev-dependencies]` in `crates/core/Cargo.toml`. Integration tests are a separate crate and can't use the normal dependency directly by path.

- [ ] **Step 3: Build and run the unit suite**

Run: `cargo test -p cluely-core`
Expected: compiles; all unit tests pass; 4 tests ignored.

- [ ] **Step 4: Run the smoke tests with a video playing**

Start any YouTube video with sound, then run:

```bash
cargo test -p cluely-core --test capture_smoke -- --ignored --nocapture
```

Expected: `2 passed`, plus lines such as `Me: 48000 Hz, 2 ch, 300 packets` and `Them: 48000 Hz, 2 ch, 300 packets`. If the mic test fails with "check Settings → Privacy & security → Microphone", turn on "Let desktop apps access your microphone".

- [ ] **Step 5: Commit**

```bash
git add crates/core
git commit -m "feat(core): add WASAPI mic and loopback capture with device-change recovery"
```

---

### Task 10: Tauri backend (state, commands, events, tray, exit handling)

**Files:**
- Create: `src-tauri/src/state.rs`, `src-tauri/src/commands.rs`, `src-tauri/src/tray.rs`
- Modify: `src-tauri/src/lib.rs` (replace)

**Interfaces:**
- Consumes:
  - `Store` (Task 2); `models::{WHISPER_MODEL, is_installed, model_path, download}` (Task 7)
  - `WhisperTranscriber::load`, `Transcriber` (Task 6); `SileroDetector`, `SpeechDetector` (Task 4)
  - `Pipeline`, `PipelineDeps`, `PipelineSink`, `AudioSource` (Task 8); `CpalSource` (Task 9)
  - `types::{Mode, Session, Segment, Source, now_ms}`
- Produces, for the UI (JS argument keys in camelCase):

| Command | Arguments | Returns |
|---|---|---|
| `model_status` | none | `{installed, file_name, size}` |
| `download_model` | none | `void` (emits `model_progress {downloaded, total}`) |
| `start_session` | `{mode, inPerson}` | `Session` |
| `pause_session`, `resume_session`, `stop_session` | none | `void` |
| `recording_state` | none | `{session_id, paused}` |
| `list_sessions` | none | `Session[]` |
| `get_segments` | `{sessionId}` | `Segment[]` |

  Events: `segment` (`Segment`), `segments_removed` (`number[]`), `recording_state` (`{session_id, paused}`), `capture_warning` (`string`), `model_progress`.

- [ ] **Step 1: Write the failing tray test**

Create `src-tauri/src/tray.rs` containing only:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_dot_is_red_in_the_middle_and_transparent_in_the_corner() {
        let px = red_dot(32);
        assert_eq!(px.len(), 32 * 32 * 4);
        let center = ((16 * 32 + 16) * 4) as usize;
        assert_eq!(&px[center..center + 4], &[220, 38, 38, 255]);
        assert_eq!(&px[0..4], &[0, 0, 0, 0]);
    }
}
```

Replace `src-tauri/src/lib.rs` temporarily with:

```rust
mod tray;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p cluelyopen tray::`
Expected: compile error (`red_dot` not found).

- [ ] **Step 3: Implement `src-tauri/src/tray.rs` above the test module**

```rust
//! System tray icon that turns into a red dot while recording.

use tauri::image::Image;
use tauri::tray::TrayIconBuilder;
use tauri::AppHandle;

const TRAY_ID: &str = "main";
const DOT_SIZE: u32 = 32;

pub fn create(app: &tauri::App) -> tauri::Result<()> {
    let mut builder = TrayIconBuilder::with_id(TRAY_ID).tooltip("cluelyopen");
    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    builder.build(app)?;
    Ok(())
}

pub fn set_recording(app: &AppHandle, recording: bool) {
    let Some(tray) = app.tray_by_id(TRAY_ID) else { return };
    if recording {
        let _ = tray.set_icon(Some(Image::new_owned(red_dot(DOT_SIZE), DOT_SIZE, DOT_SIZE)));
        let _ = tray.set_tooltip(Some("cluelyopen: recording"));
    } else {
        let _ = tray.set_icon(app.default_window_icon().cloned());
        let _ = tray.set_tooltip(Some("cluelyopen"));
    }
}

/// RGBA pixels of a filled red circle on a transparent background.
pub fn red_dot(size: u32) -> Vec<u8> {
    let mut px = vec![0u8; (size * size * 4) as usize];
    let center = (size as f32 - 1.0) / 2.0;
    let radius = size as f32 * 0.42;
    for y in 0..size {
        for x in 0..size {
            let d = ((x as f32 - center).powi(2) + (y as f32 - center).powi(2)).sqrt();
            if d <= radius {
                let i = ((y * size + x) * 4) as usize;
                px[i..i + 4].copy_from_slice(&[220, 38, 38, 255]);
            }
        }
    }
    px
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p cluelyopen tray::`
Expected: `1 passed`.

- [ ] **Step 5: Create `src-tauri/src/state.rs`**

```rust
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
```

- [ ] **Step 6: Create `src-tauri/src/commands.rs`**

```rust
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
use cluely_core::types::{now_ms, Mode, Segment, Session, Source};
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
```

- [ ] **Step 7: Replace `src-tauri/src/lib.rs`**

```rust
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
```

- [ ] **Step 8: Build and test the backend**

Run: `cargo test -p cluelyopen`
Expected: compiles; `1 passed` (tray test).

- [ ] **Step 9: Commit**

```bash
git add src-tauri
git commit -m "feat(app): add Tauri commands, events, tray indicator and exit handling"
```

---

### Task 11: React UI (model setup, controls, session list, live transcript)

**Files:**
- Create: `src/lib/types.ts`, `src/lib/api.ts`, `src/lib/format.ts`, `src/lib/transcript.ts`, `src/lib/format.test.ts`, `src/lib/transcript.test.ts`, `src/components/ModelSetup.tsx`, `src/components/SessionControls.tsx`, `src/components/SessionList.tsx`, `src/components/TranscriptView.tsx`
- Modify: `src/App.tsx` (replace), `src/App.css` (replace)

**Interfaces:**
- Consumes: the Task 10 commands and events.
- Produces:
  - `mergeSegment(list, seg)`, `removeSegments(list, ids)`
  - `formatOffset(ms)`, `formatBytes(n)`, `sessionLabel(session)`, `SOURCE_LABEL`

- [ ] **Step 1: Create `src/lib/types.ts`**

```ts
export type Mode = "meeting" | "lecture" | "solo";
export type Source = "me" | "them" | "room";

export interface Session {
  id: number;
  mode: Mode;
  in_person: boolean;
  title: string | null;
  started_at: number;
  ended_at: number | null;
}

export interface Segment {
  id: number;
  session_id: number;
  source: Source;
  start_ms: number;
  end_ms: number;
  text: string;
}

export interface RecordingState {
  session_id: number | null;
  paused: boolean;
}

export interface ModelStatus {
  installed: boolean;
  file_name: string;
  size: number;
}

export interface ModelProgress {
  downloaded: number;
  total: number;
}
```

- [ ] **Step 2: Write the failing tests**

Create `src/lib/transcript.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { mergeSegment, removeSegments } from "./transcript";
import type { Segment } from "./types";

const seg = (id: number, start_ms: number): Segment => ({
  id,
  session_id: 1,
  source: "them",
  start_ms,
  end_ms: start_ms + 1000,
  text: `line ${id}`,
});

describe("mergeSegment", () => {
  it("appends in-order segments", () => {
    expect(mergeSegment([seg(1, 0)], seg(2, 2000)).map((s) => s.id)).toEqual([1, 2]);
  });

  it("ignores a segment it already has", () => {
    const list = [seg(1, 0)];
    expect(mergeSegment(list, seg(1, 0))).toBe(list);
  });

  it("sorts a late-arriving earlier segment into place", () => {
    const list = [seg(1, 0), seg(2, 5000)];
    expect(mergeSegment(list, seg(3, 2000)).map((s) => s.id)).toEqual([1, 3, 2]);
  });
});

describe("removeSegments", () => {
  it("drops the given ids", () => {
    expect(removeSegments([seg(1, 0), seg(2, 1), seg(3, 2)], [2]).map((s) => s.id)).toEqual([1, 3]);
  });
});
```

Create `src/lib/format.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { formatBytes, formatOffset, sessionLabel } from "./format";
import type { Session } from "./types";

describe("formatOffset", () => {
  it.each([
    [0, "00:00"],
    [65_000, "01:05"],
    [3_725_000, "1:02:05"],
    [-500, "00:00"],
  ])("%i ms -> %s", (ms, text) => {
    expect(formatOffset(ms)).toBe(text);
  });
});

describe("formatBytes", () => {
  it.each([
    [512, "512 B"],
    [2048, "2 KB"],
    [874_188_075, "834 MB"],
    [1_610_612_736, "1.5 GB"],
  ])("%i -> %s", (n, text) => {
    expect(formatBytes(n)).toBe(text);
  });
});

describe("sessionLabel", () => {
  const base: Session = { id: 1, mode: "lecture", in_person: false, title: null, started_at: 0, ended_at: null };

  it("uses the title when there is one", () => {
    expect(sessionLabel({ ...base, title: "Linear algebra" })).toBe("Linear algebra");
  });

  it("falls back to mode and start time", () => {
    expect(sessionLabel(base).startsWith("Lecture · ")).toBe(true);
  });
});
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `npm test`
Expected: FAIL, with module-not-found errors for `./transcript` and `./format`.

- [ ] **Step 4: Implement `src/lib/transcript.ts` and `src/lib/format.ts`**

`src/lib/transcript.ts`:

```ts
import type { Segment } from "./types";

/** Adds a segment, ignoring duplicates and keeping the list ordered by start time. */
export function mergeSegment(list: Segment[], seg: Segment): Segment[] {
  if (list.some((s) => s.id === seg.id)) return list;
  const next = [...list, seg];
  // Segments from two sources can arrive slightly out of order; sort only when needed.
  if (list.length > 0 && list[list.length - 1].start_ms > seg.start_ms) {
    next.sort((a, b) => a.start_ms - b.start_ms || a.id - b.id);
  }
  return next;
}

export function removeSegments(list: Segment[], ids: number[]): Segment[] {
  const drop = new Set(ids);
  return list.filter((s) => !drop.has(s.id));
}
```

`src/lib/format.ts`:

```ts
import type { Session, Source } from "./types";

export const SOURCE_LABEL: Record<Source, string> = { me: "Me", them: "Them", room: "Room" };

/** Session offset as mm:ss, or h:mm:ss past an hour. */
export function formatOffset(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${Math.round(n / 1024)} KB`;
  if (n < 1024 ** 3) return `${Math.round(n / 1024 ** 2)} MB`;
  return `${(n / 1024 ** 3).toFixed(1)} GB`;
}

export function sessionLabel(s: Session): string {
  if (s.title) return s.title;
  const mode = s.mode.charAt(0).toUpperCase() + s.mode.slice(1);
  const when = new Date(s.started_at).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
  return `${mode} · ${when}`;
}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `npm test`
Expected: all tests in both files pass (`14 passed`).

- [ ] **Step 6: Create `src/lib/api.ts`**

```ts
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { Mode, ModelProgress, ModelStatus, RecordingState, Segment, Session } from "./types";

export const api = {
  modelStatus: () => invoke<ModelStatus>("model_status"),
  downloadModel: () => invoke<void>("download_model"),
  startSession: (mode: Mode, inPerson: boolean) => invoke<Session>("start_session", { mode, inPerson }),
  pauseSession: () => invoke<void>("pause_session"),
  resumeSession: () => invoke<void>("resume_session"),
  stopSession: () => invoke<void>("stop_session"),
  recordingState: () => invoke<RecordingState>("recording_state"),
  listSessions: () => invoke<Session[]>("list_sessions"),
  getSegments: (sessionId: number) => invoke<Segment[]>("get_segments", { sessionId }),
};

export const events = {
  onSegment: (cb: (s: Segment) => void) => listen<Segment>("segment", (e) => cb(e.payload)),
  onSegmentsRemoved: (cb: (ids: number[]) => void) => listen<number[]>("segments_removed", (e) => cb(e.payload)),
  onRecordingState: (cb: (s: RecordingState) => void) => listen<RecordingState>("recording_state", (e) => cb(e.payload)),
  onWarning: (cb: (m: string) => void) => listen<string>("capture_warning", (e) => cb(e.payload)),
  onModelProgress: (cb: (p: ModelProgress) => void) => listen<ModelProgress>("model_progress", (e) => cb(e.payload)),
};
```

- [ ] **Step 7: Create the components**

`src/components/ModelSetup.tsx`:

```tsx
import { useEffect, useState } from "react";
import { api, events } from "../lib/api";
import { formatBytes } from "../lib/format";
import type { ModelProgress, ModelStatus } from "../lib/types";

export function ModelSetup({ status, onInstalled }: { status: ModelStatus; onInstalled: () => void }) {
  const [progress, setProgress] = useState<ModelProgress | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const unlisten = events.onModelProgress(setProgress);
    return () => {
      unlisten.then((f) => f());
    };
  }, []);

  async function download() {
    setError(null);
    setProgress({ downloaded: 0, total: status.size });
    try {
      await api.downloadModel();
      onInstalled();
    } catch (e) {
      setError(String(e));
      setProgress(null);
    }
  }

  const percent = progress ? Math.floor((progress.downloaded / progress.total) * 100) : 0;
  return (
    <div className="setup">
      <h1>Speech model needed</h1>
      <p>
        cluelyopen transcribes on your GPU with Whisper large-v3-turbo. It's a one-time {formatBytes(status.size)}{" "}
        download from Hugging Face; after that, audio never leaves your laptop.
      </p>
      {progress ? (
        <>
          <progress max={100} value={percent} />
          <p className="muted">
            {percent}% · {formatBytes(progress.downloaded)} of {formatBytes(progress.total)}
          </p>
        </>
      ) : (
        <button className="primary" onClick={download}>
          Download model
        </button>
      )}
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
```

`src/components/SessionControls.tsx`:

```tsx
import { useState } from "react";
import type { Mode, RecordingState } from "../lib/types";

interface Props {
  recording: RecordingState;
  busy: "starting" | "stopping" | null;
  onStart: (mode: Mode, inPerson: boolean) => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
}

export function SessionControls({ recording, busy, onStart, onPause, onResume, onStop }: Props) {
  const [mode, setMode] = useState<Mode>("meeting");
  const [inPerson, setInPerson] = useState(false);

  if (busy === "starting") return <div className="controls muted">Loading speech model…</div>;
  if (busy === "stopping") return <div className="controls muted">Finishing transcript…</div>;

  if (recording.session_id === null) {
    return (
      <div className="controls">
        <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
          <option value="meeting">Meeting</option>
          <option value="lecture">Lecture</option>
        </select>
        <label className="check">
          <input type="checkbox" checked={inPerson} onChange={(e) => setInPerson(e.target.checked)} />
          In person
        </label>
        <button className="primary" onClick={() => onStart(mode, inPerson)}>
          Start
        </button>
      </div>
    );
  }

  return (
    <div className="controls">
      <span className={recording.paused ? "dot paused" : "dot live"} />
      <span>{recording.paused ? "Paused" : "Recording"}</span>
      {recording.paused ? <button onClick={onResume}>Resume</button> : <button onClick={onPause}>Pause</button>}
      <button className="danger" onClick={onStop}>
        Stop
      </button>
    </div>
  );
}
```

`src/components/SessionList.tsx`:

```tsx
import { sessionLabel } from "../lib/format";
import type { Session } from "../lib/types";

interface Props {
  sessions: Session[];
  selectedId: number | null;
  liveId: number | null;
  onSelect: (id: number) => void;
}

export function SessionList({ sessions, selectedId, liveId, onSelect }: Props) {
  return (
    <nav className="sessions">
      {sessions.length === 0 && <p className="muted pad">No sessions yet.</p>}
      {sessions.map((s) => (
        <button key={s.id} className={s.id === selectedId ? "session selected" : "session"} onClick={() => onSelect(s.id)}>
          {s.id === liveId && <span className="dot live" />}
          {sessionLabel(s)}
        </button>
      ))}
    </nav>
  );
}
```

`src/components/TranscriptView.tsx`:

```tsx
import { useEffect, useRef } from "react";
import { formatOffset, SOURCE_LABEL } from "../lib/format";
import type { Segment } from "../lib/types";

export function TranscriptView({ segments, live }: { segments: Segment[]; live: boolean }) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (live) endRef.current?.scrollIntoView({ block: "end" });
  }, [segments.length, live]);

  if (segments.length === 0) {
    return (
      <div className="transcript empty muted">
        {live ? "Listening… text appears a second or two after someone finishes a phrase." : "No transcript."}
      </div>
    );
  }

  return (
    <div className="transcript">
      {segments.map((s) => (
        <p key={s.id} className={`line ${s.source}`}>
          <span className="time">{formatOffset(s.start_ms)}</span>
          <span className="who">{SOURCE_LABEL[s.source]}</span>
          <span className="text">{s.text}</span>
        </p>
      ))}
      <div ref={endRef} />
    </div>
  );
}
```

- [ ] **Step 8: Replace `src/App.tsx`**

```tsx
import { useEffect, useRef, useState } from "react";
import "./App.css";
import { ModelSetup } from "./components/ModelSetup";
import { SessionControls } from "./components/SessionControls";
import { SessionList } from "./components/SessionList";
import { TranscriptView } from "./components/TranscriptView";
import { api, events } from "./lib/api";
import { mergeSegment, removeSegments } from "./lib/transcript";
import type { Mode, ModelStatus, RecordingState, Segment, Session } from "./lib/types";

export default function App() {
  const [model, setModel] = useState<ModelStatus | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [recording, setRecording] = useState<RecordingState>({ session_id: null, paused: false });
  const [busy, setBusy] = useState<"starting" | "stopping" | null>(null);
  const [warning, setWarning] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const selectedRef = useRef<number | null>(null);
  selectedRef.current = selectedId;

  useEffect(() => {
    api.modelStatus().then(setModel).catch((e) => setError(String(e)));
    api.listSessions().then(setSessions).catch((e) => setError(String(e)));
    api.recordingState().then((r) => {
      setRecording(r);
      if (r.session_id !== null) setSelectedId(r.session_id);
    });
  }, []);

  useEffect(() => {
    const subscriptions = [
      events.onSegment((seg) => {
        if (seg.session_id === selectedRef.current) setSegments((list) => mergeSegment(list, seg));
      }),
      events.onSegmentsRemoved((ids) => setSegments((list) => removeSegments(list, ids))),
      events.onRecordingState(setRecording),
      events.onWarning(setWarning),
    ];
    return () => {
      subscriptions.forEach((p) => p.then((unlisten) => unlisten()));
    };
  }, []);

  useEffect(() => {
    if (selectedId === null) {
      setSegments([]);
      return;
    }
    const id = selectedId;
    api
      .getSegments(id)
      // Keep any live segments that arrived while loading.
      .then((loaded) => setSegments((current) => current.filter((s) => s.session_id === id).reduce(mergeSegment, loaded)))
      .catch((e) => setError(String(e)));
  }, [selectedId]);

  async function start(mode: Mode, inPerson: boolean) {
    setError(null);
    setWarning(null);
    setBusy("starting");
    try {
      const session = await api.startSession(mode, inPerson);
      setSessions((list) => [session, ...list]);
      setSegments([]);
      setSelectedId(session.id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  }

  async function stop() {
    setBusy("stopping");
    try {
      await api.stopSession();
      setSessions(await api.listSessions());
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  }

  async function run(action: () => Promise<void>) {
    try {
      await action();
    } catch (e) {
      setError(String(e));
    }
  }

  if (!model) return null;
  if (!model.installed) {
    return <ModelSetup status={model} onInstalled={() => api.modelStatus().then(setModel)} />;
  }

  return (
    <div className="app">
      <header>
        <h1>cluelyopen</h1>
        <SessionControls
          recording={recording}
          busy={busy}
          onStart={start}
          onPause={() => run(api.pauseSession)}
          onResume={() => run(api.resumeSession)}
          onStop={stop}
        />
      </header>
      {warning && (
        <div className="banner warn" onClick={() => setWarning(null)}>
          {warning}
        </div>
      )}
      {error && (
        <div className="banner error" onClick={() => setError(null)}>
          {error}
        </div>
      )}
      <main>
        <SessionList sessions={sessions} selectedId={selectedId} liveId={recording.session_id} onSelect={setSelectedId} />
        <TranscriptView segments={segments} live={selectedId !== null && selectedId === recording.session_id} />
      </main>
    </div>
  );
}
```

- [ ] **Step 9: Replace `src/App.css`**

```css
:root {
  --bg: #f7f7f5;
  --panel: #ffffff;
  --text: #1c1c1a;
  --muted: #6b6b66;
  --border: #e3e3de;
  --accent: #2f6fde;
  --danger: #c93a3a;
  --warn-bg: #fff4d6;
  --error-bg: #fde4e4;
  --me: #2f6fde;
  --them: #8a4fd8;
  --room: #2b8a5e;
  font-family: "Segoe UI", system-ui, sans-serif;
  font-size: 14px;
  color: var(--text);
  background: var(--bg);
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #18181a;
    --panel: #212124;
    --text: #ececea;
    --muted: #9a9a95;
    --border: #333337;
    --warn-bg: #3d3416;
    --error-bg: #3f1d1d;
  }
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  background: var(--bg);
}

button,
select {
  font: inherit;
  color: inherit;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 12px;
  cursor: pointer;
}

button.primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}

button.danger {
  border-color: var(--danger);
  color: var(--danger);
}

.muted {
  color: var(--muted);
}

.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
}

header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--panel);
}

header h1 {
  font-size: 16px;
  margin: 0;
}

.controls {
  display: flex;
  align-items: center;
  gap: 10px;
}

.check {
  display: flex;
  align-items: center;
  gap: 4px;
}

.dot {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  margin-right: 6px;
}

.dot.live {
  background: var(--danger);
  animation: pulse 1.4s ease-in-out infinite;
}

.dot.paused {
  background: var(--muted);
}

@keyframes pulse {
  50% {
    opacity: 0.35;
  }
}

.banner {
  padding: 8px 16px;
  cursor: pointer;
}

.banner.warn {
  background: var(--warn-bg);
}

.banner.error {
  background: var(--error-bg);
}

main {
  flex: 1;
  display: grid;
  grid-template-columns: 260px 1fr;
  min-height: 0;
}

.sessions {
  border-right: 1px solid var(--border);
  overflow-y: auto;
  padding: 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.session {
  text-align: left;
  border: none;
  background: transparent;
  display: flex;
  align-items: center;
}

.session.selected {
  background: var(--panel);
  outline: 1px solid var(--border);
}

.pad {
  padding: 8px;
}

.transcript {
  overflow-y: auto;
  padding: 12px 20px;
}

.transcript.empty {
  display: flex;
  align-items: center;
  justify-content: center;
}

.line {
  display: grid;
  grid-template-columns: 56px 52px 1fr;
  gap: 8px;
  margin: 0 0 8px;
  line-height: 1.45;
}

.time {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

.who {
  font-weight: 600;
}

.line.me .who {
  color: var(--me);
}

.line.them .who {
  color: var(--them);
}

.line.room .who {
  color: var(--room);
}

.setup {
  max-width: 480px;
  margin: 15vh auto;
  padding: 24px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
}

.setup progress {
  width: 100%;
}

.error-text {
  color: var(--danger);
}
```

- [ ] **Step 10: Type-check, test and build the frontend**

Run: `npm test && npm run build`
Expected: tests pass; `tsc` reports no errors; Vite builds into `dist/`.

Delete the unused template assets: `src/assets/react.svg`, `public/vite.svg`, `public/tauri.svg`. Run `npm run build` again to confirm nothing references them.

- [ ] **Step 11: Commit**

```bash
git add -A src public package.json package-lock.json
git commit -m "feat(ui): add model setup, session controls, session list and live transcript"
```

---

### Task 12: End-to-end verification and measurements

**Files:**
- Create: `docs/phase1-verification.md`

- [ ] **Step 1: Run every automated check**

```bash
cargo test -p cluely-core
cargo test -p cluely-core --test whisper_fixture -- --ignored
cargo test -p cluelyopen
npm test
```

Expected: everything passes.

- [ ] **Step 2: Launch the app and download the model**

Run: `npm run tauri dev`
Expected: the "Speech model needed" screen appears. Click **Download model**. Progress reaches 100%, then the main screen appears.

- [ ] **Step 3: Online meeting check**

1. Start a **Meeting** (not in person).
2. Play a YouTube talk for 60 s; lines labeled **Them** should appear 1–2 s after each phrase.
3. Speak; lines labeled **Me** should appear.
4. While using laptop speakers (no headphones), confirm the video's speech is not duplicated as **Me** lines.
5. Check the terminal for `transcribed N ms of them audio in M ms` log lines and note typical values.

- [ ] **Step 4: Device change check (Review Focus 1)**

While recording, plug in or unplug headphones (or connect a Bluetooth headset).

Expected:
- A yellow "device changed. Reconnecting…" banner appears.
- New lines keep arriving within a few seconds.
- The session keeps recording.

- [ ] **Step 5: Pause, stop and persistence**

1. Pause. Talk for 10 s; nothing should be added.
2. Resume, say a sentence, then Stop. "Finishing transcript…" shows briefly, and the last sentence is present.
3. Restart the app. The session is listed with its transcript.

- [ ] **Step 6: Crash recovery (Review Focus 2)**

1. Start a session and say two sentences.
2. Kill the app in Task Manager (`cluelyopen.exe`).
3. Relaunch. The terminal should log `closed 1 session(s) left open by a previous run`. The session should show its saved lines and no live dot.

- [ ] **Step 7: In-person and short words (Review Focus 3)**

1. Start a **Lecture** with **In person** checked and read a paragraph aloud. Lines should be labeled **Room**.
2. Say just "Yes." and pause. It should appear.

- [ ] **Step 8: Long speech (Review Focus 4)**

Read continuously for over 40 s without pausing. Lines should arrive at least every 20 s, with no missing words at the boundaries beyond a word or two.

- [ ] **Step 9: Blocked mic (Review Focus 5)**

1. Turn off Settings → Privacy & security → Microphone → "Let desktop apps access your microphone".
2. Start a Meeting. A warning should mention the microphone and the privacy setting, and **Them** lines should still appear while a video plays.
3. Turn the setting back on.

- [ ] **Step 10: Write `docs/phase1-verification.md`**

Record:
- the date
- the commit hash (`git rev-parse --short HEAD`)
- pass/fail for Steps 3–9
- the median transcription time per chunk length from the logs (for example, "5 s chunk → 450 ms")
- anything that misbehaved

Use this template:

```markdown
# Phase 1 verification

- Date:
- Commit:
- GPU: RTX 4060 Laptop (CUDA 12.9), model ggml-large-v3-turbo-q8_0

| Check | Result | Notes |
|---|---|---|
| Online meeting (Me/Them labels, 1–2 s delay) | | |
| Speaker echo not duplicated | | |
| Device change recovers | | |
| Pause / stop / persistence | | |
| Crash recovery | | |
| In-person Room label | | |
| Short word ("Yes.") | | |
| Long speech split at 20 s | | |
| Blocked mic warning, Them still works | | |

## Transcription speed

| Chunk length | Transcribe time (median of 5) |
|---|---|
| ~2 s | |
| ~5 s | |
| ~15 s | |

## Issues found
```

- [ ] **Step 11: Commit**

```bash
git add docs/phase1-verification.md
git commit -m "docs: record Phase 1 verification results"
```
