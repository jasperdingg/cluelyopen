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

/** A live, unsaved transcription of a phrase still being spoken. */
export interface Preview {
  session_id: number;
  source: Source;
  start_ms: number;
  text: string;
}
