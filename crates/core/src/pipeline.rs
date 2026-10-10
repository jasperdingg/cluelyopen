//! Wires capture → resample → VAD chunking (one thread per source) → Whisper → filters → store.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use crossbeam_channel::{select, unbounded, Receiver, RecvTimeoutError, Sender, TryRecvError};

use crate::filter::{is_hallucination, EchoDecision, EchoDeduper, NO_SPEECH_MAX};
use crate::lock;
use crate::resample::Resampler;
use crate::store::Store;
use crate::transcribe::Transcriber;
use crate::types::{NewSegment, Preview, Segment, Source};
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
    /// A live, unsaved transcription of the phrase still being spoken; replaced by `on_segment` when it ends.
    fn on_preview(&self, preview: &Preview);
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

/// Transcription this far behind real time gets a warning…
const LAG_WARN_MS: i64 = 10_000;
/// …and a follow-up once it has caught back up.
const LAG_RECOVERED_MS: i64 = 3_000;

/// Tells the user when Whisper can't keep up (e.g. it fell back to the CPU) instead of letting latency drift silently.
#[derive(Default)]
struct LagTracker {
    behind: bool,
}

impl LagTracker {
    /// `lag_ms` is how long ago the chunk now being transcribed ended. Returns a message when the state changes.
    fn observe(&mut self, lag_ms: i64) -> Option<String> {
        if !self.behind && lag_ms > LAG_WARN_MS {
            self.behind = true;
            return Some(format!("Transcription is falling behind by {} s", lag_ms / 1000));
        }
        if self.behind && lag_ms < LAG_RECOVERED_MS {
            self.behind = false;
            return Some("Transcription caught up".to_string());
        }
        None
    }

    fn is_behind(&self) -> bool {
        self.behind
    }
}

/// One unit of work for the transcription thread.
enum Job {
    /// A finished phrase: transcribe, filter, save.
    Final(SpeechChunk),
    /// A phrase still being spoken: transcribe and show, never save.
    Preview(SpeechChunk),
}

/// Orders transcription work: finished phrases always first, then the newest preview per speaker.
#[derive(Default)]
struct WorkQueue {
    /// At most one preview per source, the newest, in arrival order.
    pending: Vec<SpeechChunk>,
    /// Start time of the last finished phrase per source; previews of it (or earlier) are stale.
    last_final_start: HashMap<Source, i64>,
}

impl WorkQueue {
    /// Blocks until there is work. Returns `None` once the finished-phrase channel has closed.
    fn next(&mut self, finals: &Receiver<SpeechChunk>, previews: &Receiver<SpeechChunk>, allow_previews: bool) -> Option<Job> {
        let mut previews_open = true;
        loop {
            match finals.try_recv() {
                Ok(chunk) => return Some(self.finish(chunk)),
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) => {}
            }
            for preview in previews.try_iter() {
                self.stash(preview);
            }
            if allow_previews && !self.pending.is_empty() {
                return Some(Job::Preview(self.pending.remove(0)));
            }
            if !previews_open {
                return finals.recv().ok().map(|chunk| self.finish(chunk));
            }
            select! {
                recv(finals) -> msg => match msg {
                    Ok(chunk) => return Some(self.finish(chunk)),
                    Err(_) => return None,
                },
                recv(previews) -> msg => match msg {
                    Ok(preview) => self.stash(preview),
                    Err(_) => previews_open = false,
                },
            }
        }
    }

    fn finish(&mut self, chunk: SpeechChunk) -> Job {
        self.last_final_start.insert(chunk.source, chunk.start_ms);
        self.pending.retain(|p| p.source != chunk.source);
        Job::Final(chunk)
    }

    fn stash(&mut self, preview: SpeechChunk) {
        let finished = self.last_final_start.get(&preview.source).is_some_and(|&t| preview.start_ms <= t);
        if finished {
            return;
        }
        match self.pending.iter_mut().find(|p| p.source == preview.source) {
            Some(slot) => *slot = preview,
            None => self.pending.push(preview),
        }
    }
}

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

    /// A snapshot of the phrase still being spoken, for a live preview (see `Chunker::preview`).
    pub fn preview(&mut self) -> Option<SpeechChunk> {
        self.chunker.preview()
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
        let (preview_tx, preview_rx) = unbounded::<SpeechChunk>();

        let mut processors = Vec::new();
        let mut started = 0;
        for src in sources.iter_mut() {
            let source = src.source();
            let (raw_tx, raw_rx) = unbounded::<RawAudio>();
            let detector = (deps.detector_factory)()?;
            let out = chunk_tx.clone();
            let previews = preview_tx.clone();
            processors.push(
                std::thread::Builder::new()
                    .name(format!("audio-{}", source.as_str()))
                    .spawn(move || process_source(source, raw_rx, detector, out, previews))?,
            );
            let ctx = SourceContext { tx: raw_tx, clock, paused: paused.clone(), warnings: warn_tx.clone() };
            match src.start(ctx) {
                Ok(()) => started += 1,
                Err(e) => deps.sink.on_warning(&format!("{} unavailable: {e:#}", source.label())),
            }
        }
        drop(chunk_tx);
        drop(preview_tx);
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
            .spawn(move || transcribe_worker(session_id, clock, chunk_rx, preview_rx, transcriber, store, worker_sink))?;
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

fn process_source(
    source: Source,
    rx: Receiver<RawAudio>,
    mut detector: Box<dyn SpeechDetector>,
    out: Sender<SpeechChunk>,
    previews: Sender<SpeechChunk>,
) {
    let mut processor = SourceProcessor::new(source);
    loop {
        match rx.recv_timeout(IDLE_FLUSH) {
            Ok(pkt) => {
                for chunk in processor.push(&pkt, detector.as_mut()) {
                    let _ = out.send(chunk);
                }
                if let Some(preview) = processor.preview() {
                    let _ = previews.send(preview);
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
    clock: SessionClock,
    rx: Receiver<SpeechChunk>,
    preview_rx: Receiver<SpeechChunk>,
    transcriber: Arc<Mutex<dyn Transcriber>>,
    store: Arc<Mutex<Store>>,
    sink: Arc<dyn PipelineSink>,
) {
    let mut echoes = EchoDeduper::default();
    let mut lag = LagTracker::default();
    let mut queue = WorkQueue::default();
    while let Some(job) = queue.next(&rx, &preview_rx, !lag.is_behind()) {
        let chunk = match job {
            Job::Final(chunk) => chunk,
            Job::Preview(chunk) => {
                transcribe_preview(session_id, &chunk, &transcriber, sink.as_ref());
                continue;
            }
        };
        let chunk_ms = (chunk.samples.len() / 16) as i64;
        let lag_ms = clock.now_ms() - (chunk.start_ms + chunk_ms);
        if let Some(message) = lag.observe(lag_ms) {
            sink.on_warning(&message);
        }
        let started = Instant::now();
        let result = lock(&transcriber).transcribe(&chunk.samples);
        log::info!(
            "transcribed {chunk_ms} ms of {} audio in {} ms (queued {lag_ms} ms, {} chunks waiting)",
            chunk.source.as_str(),
            started.elapsed().as_millis(),
            rx.len()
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

/// Transcribes a phrase in progress and shows it. Nothing is saved; failures are silent because the finished phrase reports them.
fn transcribe_preview(session_id: i64, chunk: &SpeechChunk, transcriber: &Mutex<dyn Transcriber>, sink: &dyn PipelineSink) {
    let Ok(raw) = lock(transcriber).transcribe(&chunk.samples) else {
        return;
    };
    let text = raw
        .iter()
        .filter(|r| r.no_speech_prob <= NO_SPEECH_MAX && !is_hallucination(&r.text))
        .map(|r| r.text.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !text.is_empty() {
        sink.on_preview(&Preview { session_id, source: chunk.source, start_ms: chunk.start_ms, text });
    }
}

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

    #[test]
    fn processor_offers_previews_while_speech_continues() {
        let mut p = SourceProcessor::new(Source::Them);
        let mut det = EnergyDetector;
        let mut previews = Vec::new();
        for pkt in tone_packets(Source::Them, 48_000, 2, &[(0.2, 0.0), (2.5, 0.3)], 0.0) {
            p.push(&pkt, &mut det);
            previews.extend(p.preview());
        }
        assert_eq!(previews.len(), 2, "one preview per second of speech");
        assert!(previews.iter().all(|c| c.start_ms == previews[0].start_ms), "both preview the same open phrase");
        assert!(previews[1].samples.len() > previews[0].samples.len());
    }

    fn chunk(source: Source, start_ms: i64, len: usize) -> SpeechChunk {
        SpeechChunk { source, start_ms, samples: vec![0.1; len] }
    }

    #[test]
    fn finished_phrases_are_handled_before_previews() {
        let (ftx, frx) = unbounded();
        let (ptx, prx) = unbounded();
        ptx.send(chunk(Source::Them, 0, 16_000)).unwrap();
        ftx.send(chunk(Source::Me, 5_000, 16_000)).unwrap();
        let mut q = WorkQueue::default();
        assert!(matches!(q.next(&frx, &prx, true), Some(Job::Final(c)) if c.source == Source::Me));
        assert!(matches!(q.next(&frx, &prx, true), Some(Job::Preview(c)) if c.source == Source::Them));
    }

    #[test]
    fn only_the_newest_preview_per_speaker_is_kept() {
        let (ftx, frx) = unbounded::<SpeechChunk>();
        let (ptx, prx) = unbounded();
        ptx.send(chunk(Source::Them, 0, 16_000)).unwrap();
        ptx.send(chunk(Source::Them, 0, 32_000)).unwrap();
        let mut q = WorkQueue::default();
        assert!(matches!(q.next(&frx, &prx, true), Some(Job::Preview(c)) if c.samples.len() == 32_000));
        drop(ftx);
        assert!(q.next(&frx, &prx, true).is_none(), "the older preview was discarded");
    }

    #[test]
    fn previews_wait_while_transcription_is_behind() {
        let (ftx, frx) = unbounded();
        let (ptx, prx) = unbounded();
        ptx.send(chunk(Source::Them, 0, 16_000)).unwrap();
        ftx.send(chunk(Source::Me, 9_000, 16_000)).unwrap();
        let mut q = WorkQueue::default();
        assert!(matches!(q.next(&frx, &prx, false), Some(Job::Final(_))));
        drop(ftx);
        assert!(q.next(&frx, &prx, false).is_none());
    }

    #[test]
    fn a_preview_of_an_already_finished_phrase_is_dropped() {
        let (ftx, frx) = unbounded();
        let (ptx, prx) = unbounded();
        ftx.send(chunk(Source::Them, 0, 16_000)).unwrap();
        ptx.send(chunk(Source::Them, 0, 16_000)).unwrap();
        ptx.send(chunk(Source::Me, 3_000, 16_000)).unwrap();
        let mut q = WorkQueue::default();
        assert!(matches!(q.next(&frx, &prx, true), Some(Job::Final(c)) if c.source == Source::Them));
        assert!(matches!(q.next(&frx, &prx, true), Some(Job::Preview(c)) if c.source == Source::Me));
    }

    #[test]
    fn a_preview_is_shown_but_not_saved() {
        let (store, id, sink) = setup();
        let t: Arc<Mutex<dyn Transcriber>> = Arc::new(Mutex::new(FakeTranscriber { text: "so the plan is".into() }));
        transcribe_preview(id, &chunk(Source::Them, 2_000, 16_000), &t, sink.as_ref());
        let previews = sink.previews.lock().unwrap().clone();
        assert_eq!(previews.len(), 1);
        assert_eq!(previews[0], Preview { session_id: id, source: Source::Them, start_ms: 2_000, text: "so the plan is".into() });
        assert!(store.lock().unwrap().segments(id).unwrap().is_empty());
    }

    #[test]
    fn hallucinated_previews_are_not_shown() {
        let (_store, id, sink) = setup();
        let t: Arc<Mutex<dyn Transcriber>> = Arc::new(Mutex::new(FakeTranscriber { text: "Thanks for watching!".into() }));
        transcribe_preview(id, &chunk(Source::Them, 0, 16_000), &t, sink.as_ref());
        assert!(sink.previews.lock().unwrap().is_empty());
    }

    #[test]
    fn lag_tracker_exposes_whether_it_is_behind() {
        let mut lag = LagTracker::default();
        assert!(!lag.is_behind());
        lag.observe(15_000);
        assert!(lag.is_behind());
        lag.observe(1_000);
        assert!(!lag.is_behind());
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
        previews: Mutex<Vec<Preview>>,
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
        fn on_preview(&self, p: &Preview) {
            self.previews.lock().unwrap().push(p.clone());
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
    fn lag_tracker_warns_once_when_falling_behind() {
        let mut lag = LagTracker::default();
        assert_eq!(lag.observe(2_000), None);
        let warning = lag.observe(12_500).expect("should warn");
        assert!(warning.contains("falling behind") && warning.contains("12 s"), "{warning}");
        assert_eq!(lag.observe(20_000), None, "warn only once while behind");
    }

    #[test]
    fn lag_tracker_reports_when_it_catches_up() {
        let mut lag = LagTracker::default();
        lag.observe(15_000);
        assert_eq!(lag.observe(5_000), None, "still recovering");
        let message = lag.observe(1_000).expect("should report recovery");
        assert!(message.contains("caught up"), "{message}");
        assert_eq!(lag.observe(500), None);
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
