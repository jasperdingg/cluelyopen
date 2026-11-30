//! First-run download of the Whisper model, verified by size and SHA-256.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub const WHISPER_MODEL: ModelSpec = ModelSpec {
    file_name: "ggml-large-v3-turbo-q8_0.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
    sha256: "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1",
    size: 874_188_075,
};

pub fn model_path(dir: &Path, spec: &ModelSpec) -> PathBuf {
    dir.join(spec.file_name)
}

/// True when the model file exists with the expected size. The hash is verified once, at download.
pub fn is_installed(dir: &Path, spec: &ModelSpec) -> bool {
    fs::metadata(model_path(dir, spec)).map(|m| m.len() == spec.size).unwrap_or(false)
}

/// Copies `reader` into `dest`, checking size and SHA-256. Data goes to a `.part` file first, renamed only when both match.
pub fn write_verified(
    mut reader: impl Read,
    dest: &Path,
    sha256: &str,
    size: u64,
    mut progress: impl FnMut(u64, u64),
) -> Result<()> {
    let part = dest.with_extension("part");
    let mut file = File::create(&part).with_context(|| format!("creating {}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut done: u64 = 0;
    loop {
        let n = reader.read(&mut buf).context("reading download")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        done += n as u64;
        progress(done, size);
    }
    file.flush()?;
    drop(file);

    let actual: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if done != size || actual != sha256 {
        let _ = fs::remove_file(&part);
        bail!("download corrupted: got {done} bytes with SHA-256 {actual}, expected {size} bytes with SHA-256 {sha256}");
    }
    fs::rename(&part, dest).with_context(|| format!("moving model into {}", dest.display()))?;
    Ok(())
}

/// Downloads `spec` into `dir`. Blocking; call it from a worker thread.
pub fn download(dir: &Path, spec: &ModelSpec, progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let client = reqwest::blocking::Client::builder().timeout(None::<std::time::Duration>).build()?;
    let response = client.get(spec.url).send()?.error_for_status()?;
    let dest = model_path(dir, spec);
    write_verified(response, &dest, spec.sha256, spec.size, progress)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const HELLO_SHA: &str = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    #[test]
    fn writes_file_when_hash_and_size_match() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        let mut calls = Vec::new();
        write_verified(Cursor::new(b"hello world".to_vec()), &dest, HELLO_SHA, 11, |d, t| calls.push((d, t))).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world");
        assert_eq!(calls.last(), Some(&(11, 11)));
        assert!(!dest.with_extension("part").exists());
    }

    #[test]
    fn rejects_wrong_hash_and_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        let err = write_verified(Cursor::new(b"hello wOrld".to_vec()), &dest, HELLO_SHA, 11, |_, _| {}).unwrap_err();
        assert!(err.to_string().contains("corrupted"), "{err}");
        assert!(!dest.exists());
        assert!(!dest.with_extension("part").exists());
    }

    #[test]
    fn rejects_truncated_download() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.bin");
        assert!(write_verified(Cursor::new(b"hello".to_vec()), &dest, HELLO_SHA, 11, |_, _| {}).is_err());
        assert!(!dest.exists());
    }

    #[test]
    fn is_installed_checks_the_size() {
        let dir = tempfile::tempdir().unwrap();
        let spec = ModelSpec { file_name: "m.bin", url: "", sha256: HELLO_SHA, size: 11 };
        assert!(!is_installed(dir.path(), &spec));
        std::fs::write(model_path(dir.path(), &spec), b"hello").unwrap();
        assert!(!is_installed(dir.path(), &spec));
        std::fs::write(model_path(dir.path(), &spec), b"hello world").unwrap();
        assert!(is_installed(dir.path(), &spec));
    }
}
