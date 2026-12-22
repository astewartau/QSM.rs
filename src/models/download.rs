//! Native weight download and on-disk cache (`download` feature).
//!
//! Fetches a model's weight files over HTTP, verifies their SHA-256, and stores
//! them under [`super::cache_dir`]. This is the "download on use" path for native
//! hosts (e.g. QSMxT). It is not compiled for `wasm32-unknown-unknown`, where hosts fetch
//! weights themselves and hand them over with [`super::provide_weights`].

use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{cache_dir, cache_path, model_dir_path, sha256_hex, ModelSpec, WeightFile};

/// Error from resolving or downloading model weights.
#[derive(Debug)]
pub enum DownloadError {
    /// The model has no hosted URL yet (Pending) and no local copy was found.
    NotHosted { model: String, file: String },
    /// Network/transport failure.
    Http(String),
    /// Filesystem failure.
    Io(std::io::Error),
    /// Downloaded bytes did not match the expected SHA-256.
    ChecksumMismatch { file: String, expected: String, got: String },
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotHosted { model, file } => write!(
                f,
                "weights for '{model}' are not hosted yet (file '{file}'). \
                 Supply it locally via $QSM_MODEL_DIR."
            ),
            Self::Http(msg) => write!(f, "download failed: {msg}"),
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::ChecksumMismatch { file, expected, got } => write!(
                f,
                "checksum mismatch for '{file}': expected {expected}, got {got}"
            ),
        }
    }
}

impl std::error::Error for DownloadError {}

impl From<std::io::Error> for DownloadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Ensure a single weight file is present locally, downloading it if needed, and
/// return its path. See [`ensure_file_with_progress`].
pub fn ensure_file(model_id: &str, file: &WeightFile) -> Result<PathBuf, DownloadError> {
    ensure_file_with_progress(model_id, file, &mut |_, _| {})
}

/// Like [`ensure_file`], but reports download progress via `on_progress(downloaded,
/// total)` (bytes). `total` is the registry-declared size ([`WeightFile::bytes`]),
/// falling back to the response `Content-Length`. Not called on a cache hit.
///
/// Resolution: a file in `$QSM_MODEL_DIR` is returned as it is (with a line on stderr when its
/// SHA-256 is not the registry's: the user chose it); a cache hit is returned when its SHA-256
/// matches; otherwise download from [`WeightFile::url`], verify, and cache.
pub fn ensure_file_with_progress(
    model_id: &str,
    file: &WeightFile,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf, DownloadError> {
    // 1. The user's own file, used as it is.
    if let Some(path) = model_dir_path(file) {
        if !file.sha256.is_empty() {
            let got = sha256_hex(&fs::read(&path)?);
            if got != file.sha256 {
                eprintln!(
                    "qsm-core: using {} from $QSM_MODEL_DIR for model '{model_id}'; its SHA-256 is \
                     {got}, not the registry's {}",
                    path.display(),
                    file.sha256
                );
            }
        }
        return Ok(path);
    }
    // 2. A good cache entry; one with the wrong hash is damaged or stale, so re-fetch it.
    let cached = cache_path(file);
    if cached.is_file() && (file.sha256.is_empty() || checksum_ok(&cached, file.sha256)?) {
        return Ok(cached);
    }

    // 3. Must have a URL to fetch.
    if file.url.is_empty() {
        return Err(DownloadError::NotHosted {
            model: model_id.to_string(),
            file: file.name.to_string(),
        });
    }

    let bytes = http_get(file.url, file.bytes, on_progress)?;

    // 4. Verify before trusting.
    if !file.sha256.is_empty() {
        let got = sha256_hex(&bytes);
        if got != file.sha256 {
            return Err(DownloadError::ChecksumMismatch {
                file: file.name.to_string(),
                expected: file.sha256.to_string(),
                got,
            });
        }
    }

    // 5. Write atomically into the cache.
    write_cached(file, &bytes)
}

/// Write `bytes` into the cache as `file`, atomically: a temp file unique to this writer,
/// then a rename over the final name.
///
/// The temp name must be unique per writer, not just per file. Several threads or processes
/// can fetch the same weights at once (a test binary runs its tests in parallel; CI jobs share
/// a cache), and with one shared `<name>.part` a second writer's `File::create` truncated the
/// first writer's temp file mid-write: the first then renamed a partial model into place
/// ("model proto does not contain a graph") and the second's rename found no temp file
/// ("No such file or directory"). With a unique temp file each rename installs a complete,
/// verified file; the last one wins, and all of them hold the same bytes.
fn write_cached(file: &WeightFile, bytes: &[u8]) -> Result<PathBuf, DownloadError> {
    let path = cache_path(file);
    write_atomically(&cache_dir(), &path, file.name, bytes)?;
    Ok(path)
}

fn write_atomically(dir: &std::path::Path, final_path: &std::path::Path, name: &str, bytes: &[u8]) -> Result<(), DownloadError> {
    static WRITER: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        "{}.{}.{}.part",
        name,
        std::process::id(),
        WRITER.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, final_path)
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}


/// Ensure every weight file for a model is present, returning their paths in
/// [`ModelSpec::files`] order.
pub fn ensure_model(spec: &ModelSpec) -> Result<Vec<PathBuf>, DownloadError> {
    spec.files.iter().map(|f| ensure_file(spec.id, f)).collect()
}

fn checksum_ok(path: &PathBuf, expected: &str) -> Result<bool, DownloadError> {
    let bytes = fs::read(path)?;
    Ok(sha256_hex(&bytes) == expected)
}

/// Max HTTP attempts for a single weight file (1 initial + 4 retries).
const MAX_ATTEMPTS: u32 = 5;

/// Fetch a URL with exponential-backoff retries, streaming the body and reporting
/// `on_progress(downloaded, total)` as it goes (`total` from `expected_total`, else the
/// response `Content-Length`, else 0 = unknown). Progress resets to 0 at the start of each
/// attempt (a retried download restarts from the beginning).
///
/// Weights are hosted on OSF, which throttles bursts of anonymous downloads with a
/// **403** (not 429) — so when many jobs fetch weights at once (e.g. the CI model matrix)
/// individual requests fail spuriously. We retry on 403/408/425/429/5xx and transport
/// errors with backoff (0.5s, 1s, 2s, 4s) plus URL-derived jitter so concurrent fetchers
/// of different files desynchronise. Permanent failures (404, 401, other 4xx) fail fast.
fn http_get(
    url: &str,
    expected_total: u64,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<Vec<u8>, DownloadError> {
    let mut attempt = 0;
    loop {
        attempt += 1;
        match http_get_once(url, expected_total, on_progress) {
            Ok(bytes) => return Ok(bytes),
            Err((msg, retryable)) => {
                if !retryable || attempt >= MAX_ATTEMPTS {
                    return Err(DownloadError::Http(format!("{msg} (after {attempt} attempt(s))")));
                }
                // Backoff: 0.5s · 2^(n-1), plus up to ~0.5s of URL-derived jitter.
                let base = 500u64 << (attempt - 1);
                let jitter = (url.bytes().map(u64::from).sum::<u64>() % 500) + u64::from(attempt) * 37;
                std::thread::sleep(std::time::Duration::from_millis(base + jitter));
            }
        }
    }
}

/// One HTTP GET, streamed in chunks. Returns `(message, retryable)` on failure.
fn http_get_once(
    url: &str,
    expected_total: u64,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<Vec<u8>, (String, bool)> {
    match ureq::get(url).call() {
        Ok(resp) => {
            let total = if expected_total > 0 {
                expected_total
            } else {
                resp.header("Content-Length").and_then(|s| s.parse().ok()).unwrap_or(0)
            };
            let mut reader = resp.into_reader();
            let mut bytes: Vec<u8> = Vec::with_capacity(total as usize);
            let mut buf = [0u8; 64 * 1024];
            on_progress(0, total);
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        bytes.extend_from_slice(&buf[..n]);
                        let done = bytes.len() as u64;
                        on_progress(done, total.max(done));
                    }
                    // A truncated body mid-stream is transient — worth retrying.
                    Err(e) => return Err((e.to_string(), true)),
                }
            }
            Ok(bytes)
        }
        // OSF signals throttling with 403; treat the usual transient statuses as retryable.
        Err(ureq::Error::Status(code, _)) => {
            let retryable = matches!(code, 403 | 408 | 425 | 429 | 500 | 502 | 503 | 504);
            Err((format!("status code {code}"), retryable))
        }
        // Connection resets / timeouts / DNS blips — retry.
        Err(e @ ureq::Error::Transport(_)) => Err((e.to_string(), true)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Concurrent writers of one cache entry must each succeed and leave a complete file:
    /// with a shared `<name>.part`, one writer truncated another's temp file mid-write.
    #[test]
    fn concurrent_writers_leave_a_complete_file() {
        let dir = std::env::temp_dir().join(format!("qsm-cache-race-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let final_path = dir.join("model.onnx");
        let payload: Vec<u8> = (0..4_000_000u32).map(|i| (i % 251) as u8).collect();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..5 {
                        write_atomically(&dir, &final_path, "model.onnx", &payload).unwrap();
                        assert_eq!(fs::read(&final_path).unwrap(), payload);
                    }
                });
            }
        });
        let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".part")).collect();
        assert!(leftovers.is_empty(), "temp files left behind: {leftovers:?}");
        fs::remove_dir_all(&dir).unwrap();
    }
}
