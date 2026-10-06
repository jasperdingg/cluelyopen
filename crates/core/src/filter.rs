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
