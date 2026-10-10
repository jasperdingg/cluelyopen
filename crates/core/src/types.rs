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

/// A live, unsaved transcription of a phrase that is still being spoken.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preview {
    pub session_id: i64,
    pub source: Source,
    /// Session time of the phrase's first sample, in milliseconds.
    pub start_ms: i64,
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
