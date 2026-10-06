//! Converts captured audio (any rate, any channel count) to 16 kHz mono for VAD and Whisper.

use std::f64::consts::PI;

pub const TARGET_RATE: u32 = 16_000;

/// Low-pass filter length. Odd, so the filter has a center tap.
const TAPS: usize = 63;
const HALF: usize = TAPS / 2;

/// Windowed-sinc low-pass followed by linear interpolation. Stateful across packets.
pub struct Resampler {
    channels: usize,
    /// Input samples per output sample.
    step: f64,
    taps: Vec<f32>,
    /// Mono input not yet fully consumed. Starts with HALF zeros so output sample 0 lines up with input sample 0.
    hist: Vec<f32>,
    /// Position of the next output sample, in input samples, relative to `hist[0]`.
    pos: f64,
}

impl Resampler {
    pub fn new(in_rate: u32, channels: u16) -> Self {
        let step = in_rate as f64 / TARGET_RATE as f64;
        // Cut off at 90% of the output Nyquist (7.2 kHz), expressed in cycles per input sample.
        let cutoff = (0.45 * TARGET_RATE as f64 / in_rate as f64).min(0.45);
        let mut taps: Vec<f32> = (0..TAPS)
            .map(|i| {
                let n = i as f64 - HALF as f64;
                let sinc = if n == 0.0 { 2.0 * cutoff } else { (2.0 * PI * cutoff * n).sin() / (PI * n) };
                let hamming = 0.54 - 0.46 * (2.0 * PI * i as f64 / (TAPS - 1) as f64).cos();
                (sinc * hamming) as f32
            })
            .collect();
        let sum: f32 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Self { channels: channels.max(1) as usize, step, taps, hist: vec![0.0; HALF], pos: HALF as f64 }
    }

    /// Feeds interleaved samples and returns every 16 kHz mono sample that can now be produced.
    pub fn process(&mut self, interleaved: &[f32]) -> Vec<f32> {
        let ch = self.channels;
        self.hist.extend(interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));

        let mut out = Vec::new();
        loop {
            let i0 = self.pos.floor() as usize;
            if i0 + 1 + HALF >= self.hist.len() {
                break;
            }
            let frac = (self.pos - i0 as f64) as f32;
            let a = self.filtered_at(i0);
            let b = self.filtered_at(i0 + 1);
            out.push(a + (b - a) * frac);
            self.pos += self.step;
        }

        // Drop history the filter will never look at again.
        let keep_from = (self.pos.floor() as usize).saturating_sub(HALF);
        if keep_from > 0 {
            self.hist.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
        out
    }

    fn filtered_at(&self, center: usize) -> f32 {
        let start = center - HALF;
        self.hist[start..start + TAPS].iter().zip(&self.taps).map(|(x, t)| x * t).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(rate: u32, channels: u16, freq: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        let mut v = Vec::with_capacity(n * channels as usize);
        for i in 0..n {
            let s = amp * (2.0 * PI * freq * i as f32 / rate as f32).sin();
            for _ in 0..channels {
                v.push(s);
            }
        }
        v
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    fn zero_crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count()
    }

    #[test]
    fn converts_48k_stereo_to_16k_mono_keeping_pitch() {
        let mut r = Resampler::new(48_000, 2);
        let out = r.process(&sine(48_000, 2, 440.0, 1.0, 0.5));
        assert!((15_900..=16_000).contains(&out.len()), "len {}", out.len());
        let zc = zero_crossings(&out);
        assert!((870..=890).contains(&zc), "zero crossings {zc}");
    }

    #[test]
    fn converts_44k1_mono() {
        let mut r = Resampler::new(44_100, 1);
        let out = r.process(&sine(44_100, 1, 440.0, 1.0, 0.5));
        assert!((15_900..=16_000).contains(&out.len()), "len {}", out.len());
    }

    #[test]
    fn keeps_speech_band_level() {
        let mut r = Resampler::new(48_000, 1);
        let input = sine(48_000, 1, 1_000.0, 1.0, 0.5);
        let out = r.process(&input);
        let ratio = rms(&out[100..15_800]) / rms(&input);
        assert!((0.95..=1.05).contains(&ratio), "ratio {ratio}");
    }

    #[test]
    fn removes_content_above_8khz_instead_of_aliasing() {
        let mut r = Resampler::new(48_000, 1);
        let out = r.process(&sine(48_000, 1, 12_000.0, 1.0, 0.5));
        let level = rms(&out[100..15_800]);
        assert!(level < 0.02, "rms {level}");
    }

    #[test]
    fn small_packets_give_the_same_output_as_one_big_block() {
        let input = sine(48_000, 2, 523.0, 0.5, 0.4);
        let whole = Resampler::new(48_000, 2).process(&input);
        let mut r = Resampler::new(48_000, 2);
        let mut pieces = Vec::new();
        for packet in input.chunks(74) {
            pieces.extend(r.process(packet));
        }
        assert_eq!(whole.len(), pieces.len());
        let max_diff = whole.iter().zip(&pieces).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "max diff {max_diff}");
    }
}
