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
