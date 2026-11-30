//! Voice activity detection and splitting audio into phrase-sized chunks for Whisper.

use std::collections::VecDeque;

use anyhow::Result;

use crate::types::Source;

/// Samples per detector frame: 32 ms at 16 kHz (the only frame size Silero accepts at this rate).
pub const FRAME: usize = 512;
pub const FRAME_MS: u64 = 32;

/// A live preview of the open phrase is offered after this much speech, and again after each further stretch of new audio.
pub const PREVIEW_EVERY_MS: u64 = 1_000;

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
    /// Length of `samples` when the last preview was taken.
    previewed_len: usize,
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
            self.current = Some(Building { start_ms: start, samples, speech_frames: 1, silent_run: 0, previewed_len: 0 });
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

    /// A copy of the phrase still being spoken, for a live preview. Offered once there is
    /// `PREVIEW_EVERY_MS` of speech, then again after each further `PREVIEW_EVERY_MS` of audio.
    pub fn preview(&mut self) -> Option<SpeechChunk> {
        let every = (PREVIEW_EVERY_MS * 16) as usize;
        let cur = self.current.as_mut()?;
        if (cur.speech_frames as u64) * FRAME_MS < PREVIEW_EVERY_MS || cur.samples.len() - cur.previewed_len < every {
            return None;
        }
        cur.previewed_len = cur.samples.len();
        Some(SpeechChunk { source: self.source, start_ms: cur.start_ms, samples: cur.samples.clone() })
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

    #[test]
    fn no_preview_without_an_open_chunk_or_before_one_second_of_speech() {
        let mut c = chunker();
        assert!(c.preview().is_none());
        feed(&mut c, &probs(&[(3, 0.0), (20, 0.9)])); // 640 ms of speech
        assert!(c.preview().is_none());
    }

    #[test]
    fn preview_returns_the_open_phrase_once_per_second_of_new_audio() {
        let mut c = chunker();
        feed(&mut c, &probs(&[(3, 0.0), (32, 0.9)])); // 1024 ms of speech
        let first = c.preview().expect("preview after 1 s of speech");
        assert_eq!(first.start_ms, 0);
        assert_eq!(first.samples.len(), (3 + 32) * FRAME);
        assert!(c.preview().is_none(), "nothing new yet");

        for i in 0..31 {
            c.push(&vec![0.0; FRAME], 0.9, (35 + i) * FRAME_MS as i64);
        }
        assert!(c.preview().is_none(), "less than 1 s of new audio");
        c.push(&vec![0.0; FRAME], 0.9, 66 * FRAME_MS as i64);
        let second = c.preview().expect("second preview");
        assert_eq!(second.samples.len(), (3 + 32 + 32) * FRAME);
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
