import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { Mode, ModelProgress, ModelStatus, Preview, RecordingState, Segment, Session } from "./types";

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
  onPreview: (cb: (p: Preview) => void) => listen<Preview>("partial", (e) => cb(e.payload)),
  onModelProgress: (cb: (p: ModelProgress) => void) => listen<ModelProgress>("model_progress", (e) => cb(e.payload)),
};
