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
                log::info!("{} capture (re)opened", source.as_str());
                current = Some(stream);
                reported_missing = false;
            }
            Err(e) => {
                log::warn!("{} capture reopen failed: {e:#}", source.as_str());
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
        move |err: cpal::Error| {
            log::warn!("audio stream error: {err}");
            if needs_reopen(err.kind()) {
                invalid.store(true, Ordering::SeqCst);
            }
        },
        None,
    )?;
    Ok(stream)
}

/// cpal's WASAPI capture loop exits after every error except overruns and the
/// real-time priority warning, so any other error leaves a dead stream that must be reopened.
fn needs_reopen(kind: cpal::ErrorKind) -> bool {
    !matches!(kind, cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cpal::ErrorKind;

    #[test]
    fn every_error_that_ends_the_stream_triggers_a_reopen() {
        for kind in [
            ErrorKind::StreamInvalidated,
            ErrorKind::DeviceNotAvailable,
            ErrorKind::BackendError,
            ErrorKind::DeviceBusy,
            ErrorKind::HostUnavailable,
            ErrorKind::PermissionDenied,
            ErrorKind::Other,
        ] {
            assert!(needs_reopen(kind), "{kind:?} should reopen");
        }
    }

    #[test]
    fn overruns_and_priority_warnings_keep_the_stream() {
        assert!(!needs_reopen(ErrorKind::Xrun));
        assert!(!needs_reopen(ErrorKind::RealtimeDenied));
    }
}
