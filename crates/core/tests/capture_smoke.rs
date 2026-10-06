//! Opens the real default devices for 3 seconds. Play some audio (e.g. a YouTube video) while it runs:
//!     cargo test -p cluely-core --test capture_smoke -- --ignored --nocapture

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use cluely_core::capture::CpalSource;
use cluely_core::pipeline::{AudioSource, SessionClock, SourceContext};
use cluely_core::types::Source;

fn capture_for_3s(source: Source) -> (usize, usize) {
    let (tx, rx) = crossbeam_channel::unbounded();
    let (warn_tx, _warn_rx) = crossbeam_channel::unbounded();
    let ctx = SourceContext { tx, clock: SessionClock::start(), paused: Arc::new(AtomicBool::new(false)), warnings: warn_tx };
    let mut src = CpalSource::new(source);
    src.start(ctx).expect("device should open");
    std::thread::sleep(Duration::from_secs(3));
    src.stop();
    let packets: Vec<_> = rx.try_iter().collect();
    let samples = packets.iter().map(|p| p.samples.len()).sum();
    if let Some(p) = packets.first() {
        println!("{source:?}: {} Hz, {} ch, {} packets", p.rate, p.channels, packets.len());
    }
    (packets.len(), samples)
}

#[test]
#[ignore = "uses real audio devices"]
fn microphone_delivers_audio() {
    let (packets, samples) = capture_for_3s(Source::Me);
    assert!(packets > 50 && samples > 0, "mic delivered {packets} packets");
}

#[test]
#[ignore = "uses real audio devices; play audio while it runs"]
fn loopback_delivers_audio_while_something_plays() {
    let (packets, _) = capture_for_3s(Source::Them);
    assert!(packets > 50, "loopback delivered {packets} packets; is audio playing?");
}
