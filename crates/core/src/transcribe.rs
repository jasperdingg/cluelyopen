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
