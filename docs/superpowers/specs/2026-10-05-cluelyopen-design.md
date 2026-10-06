# cluelyopen — Design Spec

**Date:** 2026-10-05
**Status:** Draft for review

## 1. Goal

A personal, Windows-only clone of Cluely Pro: a desktop assistant that listens to meetings and lectures, sees the screen on demand, gives fast answers from Claude, and turns each session into stored, searchable notes. Single user, no accounts, no cloud storage.

### Use cases

- **Work/team meetings** (Zoom, Teams, Meet): live help on demand, then summary, decisions and action items.
- **Lectures/classes** (online or in person): live explanations, then study notes.
- **Solo screen help**: no audio; press a hotkey, ask about what's on screen.

### Success criteria

- An answer starts streaming within ~1 s of pressing a quick action (median, measured).
- Transcript text appears ~1–1.5 s after a phrase ends.
- A 2-hour session runs without memory growth, latency drift or silent capture loss.
- Notes are generated after every Meeting/Lecture session without manual steps.
- Everything except requests sent to Claude stays on the laptop.

### Non-goals

- macOS/Linux support.
- Models other than Claude for answers/notes (no Ollama, OpenAI, Gemini).
- Proactive/automatic suggestions (on-demand only).
- Speaker diarization within a single audio stream.
- Accounts, sync, sharing, cloud storage.
- Features for evading exam proctoring or interview anti-cheat software. (A "hide from screen capture" toggle is in scope as a privacy feature for screen sharing.)

### Assumptions

- Hardware: RTX 4060 Laptop (8 GB VRAM), i7-13700HX, 32 GB RAM.
- Audio is mostly English (auto-detect available).
- Raw audio is not kept by default; only transcripts.

## 2. Claude access (hybrid)

| Use | Route | Why |
|---|---|---|
| Live answers | Claude API, API key, official `@anthropic-ai/sdk` (TypeScript) | Sub-second time to first token, streaming, full control of caching and effort |
| After-session notes | User's Pro/Max subscription via the unmodified `claude` CLI in print mode (`claude -p`) | Covered by subscription; latency (~10–15 s measured) is acceptable for background work |

Constraint: the app never reads, stores or reuses Claude Code's OAuth credentials. It only invokes the unmodified `claude` binary. The API key is the user's own, stored in Windows Credential Manager.

Measured baseline: `claude -p "Reply with just the word: ok" --model haiku` took 13.9 s on this machine (default config, all plugins loaded).

### Model defaults (configurable)

- Live answers: `claude-sonnet-5-5`, effort `low`, streaming. Alternative for minimum latency: `claude-haiku-4-5`.
- Notes: `opus` alias via the CLI (Claude Opus 5.5).
- Refusal handling on the API route: server-side fallback (`fallbacks: "default"` with beta `server-side-fallback-2026-07-01`); the overlay shows a short note when a fallback answered.

## 3. Architecture

Tauri 2 app: Rust core plus React + TypeScript UI.

```
┌────────────────────── Tauri app ──────────────────────┐
│  React UI (TypeScript)                                │
│   ├─ Overlay window: always-on-top, see-through,      │
│   │   quick actions, question box, streamed answer    │
│   ├─ Main window: sessions, transcript, notes,        │
│   │   search, settings, health panel                  │
│   └─ live/ : Anthropic TS SDK client, request builder │
│                                                       │
│  Rust core                                            │
│   ├─ audio   : WASAPI mic + loopback capture          │
│   ├─ stt     : Silero VAD → whisper.cpp (CUDA)        │
│   ├─ capture : full-screen / region screenshots       │
│   ├─ store   : SQLite + FTS5                          │
│   ├─ notes   : `claude -p` runner + schema validation │
│   ├─ hotkeys : global shortcuts, overlay control      │
│   └─ secrets : Windows Credential Manager             │
└───────────────────────────────────────────────────────┘
```

Unit boundaries:

| Unit | Responsibility | Interface out | Depends on |
|---|---|---|---|
| `audio` | Capture mic and loopback, resample to 16 kHz mono f32, handle device changes | Stream of `AudioFrame { source, samples, t_ms }` | WASAPI |
| `stt` | VAD chunking, transcription, filtering, echo dedupe | Stream of `Segment { source, start_ms, end_ms, text }` | `audio`, whisper.cpp, Silero |
| `capture` | Screenshot full screen or a selected region, downscale, encode | `Screenshot { path, png_bytes, w, h }` | Windows Graphics Capture |
| `store` | Persist and query sessions, segments, asks, notes, action items; full-text search | Typed Rust API exposed as Tauri commands | SQLite |
| `notes` | Build the notes prompt, run the CLI, validate JSON, retry | `NotesResult` or typed error | `store`, `claude` CLI |
| `live` (TS) | Build append-only requests, stream answers, record asks | Async stream of text deltas | Anthropic TS SDK, `store` via Tauri commands |
| `hotkeys` / overlay | Register shortcuts, show/hide, click-through, capture exclusion | Tauri events | Tauri, Win32 |
| `secrets` | Store and fetch the API key | `get_api_key()` / `set_api_key()` | `keyring` |

The live-answer client runs in the webview because Anthropic ships an official TypeScript SDK and none for Rust. The SDK is constructed with `dangerouslyAllowBrowser: true`; the key is fetched from Rust at startup and held only in memory. This is acceptable because the app is local and single-user.

## 4. Live help

### Modes

Chosen when starting a session. Each mode has its own fixed system prompt and quick actions.

| Mode | Quick actions | Screenshot |
|---|---|---|
| Meeting | What should I say? · Explain that · Recap last 5 min · Ask… | Off by default, toggle per ask |
| Lecture | Explain that · Recap · Key terms · Ask… | Off by default, toggle per ask |
| Solo | Ask about screen · Ask… | Always attached; no audio capture |

"Explain that" scopes to the last ~60 s of transcript. "Recap last 5 min" scopes to the last 5 minutes.

### Hotkeys (defaults, rebindable)

- `Ctrl+Shift+Space`: show the overlay and focus the question box
- `Ctrl+Shift+S`: select a region and attach it
- `Ctrl+Shift+1…4`: quick actions 1–4
- `Ctrl+Shift+H`: hide or show the overlay

### Request shape (append-only)

One conversation per session thread:

```
system: [mode prompt]                               ← stable, cached
user: <transcript>all so far</transcript> + question 1 (+ image)
assistant: answer 1
user: <transcript_update>since last ask</transcript_update> + question 2
assistant: answer 2
```

Rules:

- Messages are never edited or removed. Only new messages are appended. This keeps the prompt cache hitting and satisfies preserved-thinking requirements.
- Each ask sends only the transcript segments added since the previous ask, with timestamps and `Me`/`Them`/`Room` labels.
- Prompt caching: a cache breakpoint on the last user message, so the whole prior conversation is read from cache.
- "New thread" starts a new conversation whose first user message contains the full transcript so far.
- Screenshots are downscaled to at most 1568 px on the long edge and sent as base64 PNG/JPEG image blocks.
- System prompts ask for short, direct answers, using bullet points when useful.
- Sonnet 5.5 requests use `thinking: {type: "adaptive"}` with `display` omitted and effort `low`. When Haiku 4.5 is selected, the `thinking` and `effort` parameters are omitted (Haiku doesn't support them).

### Errors

- Missing or invalid key, offline, 5xx: inline message in the overlay; the SDK retries 429/5xx.
- `stop_reason: "refusal"` after the fallback: show a "Claude declined" message.
- Quick action with an empty transcript: local message, no API call.

### Metrics

Each ask logs: hotkey timestamp, request-sent timestamp, first-token timestamp, completion timestamp, input/cached/output tokens. Settings shows the median time to first token.

## 5. Capture and transcription

### Audio

- WASAPI shared-mode capture of the default mic (`Me`) and loopback on the default render device (`Them`).
- Both are resampled to 16 kHz mono f32.
- The app listens for default-device change notifications and reopens streams without stopping the session. Gaps are logged.
- In-person mode (Lecture/Meeting toggle "In person"): mic only, labeled `Room`.
- Settings: device pickers, language (auto/English), "Keep audio" (off by default; on saves one compressed file per session).

### Speech to text

1. Silero VAD runs per stream. A chunk opens on speech, closes after 600 ms of silence, and is force-split at 20 s.
2. Chunks from both streams go to one FIFO queue feeding a single whisper.cpp worker (`whisper-rs`, CUDA) running quantized `large-v3-turbo` (~0.8 GB).
3. Each resulting segment is written to SQLite immediately and emitted to the UI as an event.

Expected cost: a 5 s chunk transcribes in about 0.5 s on the 4060. To be verified in Phase 1.

### Hallucination and quality guards

- Only VAD-positive audio reaches Whisper.
- Segments are dropped when the no-speech probability is above threshold or the text is empty or punctuation-only.
- A blocklist removes known Whisper hallucinations ("Thanks for watching!", "Subtitles by…", etc.).
- No conditioning on previous text (`no_context = true`), which prevents repetition loops.
- Echo dedupe: a `Me` segment is dropped when it overlaps in time with a `Them` segment and their normalized text similarity is ≥ 0.8.

### Indicators and first run

- A red dot on the overlay and tray icon whenever capture is active. Controls: Start / Pause / Resume / Stop.
- First run downloads the Whisper model and Silero VAD from Hugging Face, shows progress, verifies a checksum and stores them under `%APPDATA%\cluelyopen\models`.

## 6. After-session notes

On Stop (Meeting and Lecture modes), the notes job runs in the background:

```
claude -p --model opus --output-format json --json-schema <schema>
       --tools "" --strict-mcp-config --system-prompt <notes prompt>
       --settings '{"disableAllHooks": true}'
```

- The transcript is piped on stdin. The process runs in an empty temp working directory.
- **All tools are disabled.** The transcript is untrusted content and may contain injected instructions; with no tools, the worst case is bad notes.
- `--bare` cannot be used: it skips OAuth, so the subscription would not authenticate.
- The exact flag set is verified in Phase 3, including whether plugins can be skipped without `--bare`, and the resulting latency is measured.
- Output is validated against the schema. On invalid output the job retries once, then marks the notes failed.

### Notes schemas

- **Meeting:** `title`, `summary`, `key_points[]`, `decisions[]`, `action_items[{task, owner?, due?}]`, `open_questions[]`
- **Lecture:** `title`, `summary`, `key_concepts[{name, explanation}]`, `definitions[{term, definition}]`, `review_topics[]`
- **Solo:** no automatic notes; an optional "Summarize" of the session's questions and answers

### Failure handling

- CLI missing, signed out, usage limit reached, or invalid output after retry: notes show the error and a "Generate with API key instead" button. That path uses the same schema with structured outputs via the SDK.
- "Regenerate" reruns the job. Notes fields are editable, and action items are checkboxes.

## 7. Storage and search

SQLite at `%APPDATA%\cluelyopen\app.db`. Screenshots and optional audio are stored under `%APPDATA%\cluelyopen\media\<session_id>\`.

```
sessions(id, mode, in_person, title, started_at, ended_at, audio_path)
segments(id, session_id, source, start_ms, end_ms, text)
asks(id, session_id, thread_id, question, answer, screenshot_path, model,
     ttft_ms, input_tokens, cached_tokens, output_tokens, created_at)
notes(session_id, json, markdown, model, status, error, created_at)
action_items(id, session_id, task, owner, due, done)
fts(content, kind, session_id, ref_id)   -- FTS5 over segments, notes, asks
```

- **Search:** one box queries FTS5; results are grouped by session, and clicking one jumps to the timestamp.
- **Export:** a session becomes a Markdown file with the notes plus the full transcript.
- **Delete:** confirms first, then removes the rows and the media folder.

## 8. Health, errors and logging

- The settings health panel checks the mic, loopback capture, CUDA/whisper load, API key validity (a cheap models call) and the `claude` CLI (present and signed in).
- Structured logs go to `%APPDATA%\cluelyopen\logs\`, rotated daily.

## 9. Testing

- **Rust unit tests:**
  - VAD chunker on WAV fixtures
  - hallucination filter
  - echo dedupe
  - store queries and FTS
  - notes JSON validation
  - CLI argument building
- **Rust integration (`#[ignore]`, GPU):** a WAV fixture through `stt`; the transcript must contain the expected keywords.
- **TypeScript (Vitest):**
  - the request builder, including the append-only invariant and transcript delta selection
  - the streaming handler against a mocked SDK stream
- **Manual checklist:**
  - a real Meet/Zoom call
  - a YouTube lecture
  - an in-person recording
  - a headphone switch mid-session
  - a 2-hour soak test (memory, latency)
  - screen-share capture exclusion

## 10. Phases

Each phase gets its own implementation plan.

1. **Capture + transcription + storage.** Tauri shell, `audio`, `stt`, `store`, a minimal main window with a live transcript, the session list, first-run model download.
2. **Live overlay.** Overlay window, hotkeys, `capture`, `secrets`, the `live` client, modes and quick actions, TTFT metrics.
3. **Notes + search.** `notes` runner, schemas, API fallback, notes UI, FTS search, export, delete.
4. **Polish.** Health panel, capture-exclusion toggle, custom prompt presets per mode, settings for models, hotkeys and devices.

## 11. Legal and privacy notes

- Some jurisdictions (including California) require all-party consent to record conversations. The app shows a visible recording indicator; informing participants is the user's responsibility.
- Data sent off-device: transcript text, questions and screenshots go to the Claude API (live) or through the `claude` CLI (notes). Nothing else leaves the machine.
