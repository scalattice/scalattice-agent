use super::{current_version, normalize_version};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Scalattice Cloud release channel (repo name is resolved server-side only).
pub(crate) const CLOUD_RELEASE_BASE: &str = "https://scalattice.cloud/api/v1/agent/release";

const MIN_RELEASE_BYTES: u64 = 512 * 1024;
const DOWNLOAD_ATTEMPTS: u32 = 8;

pub(crate) struct LatestRelease {
    pub tag: String,
    pub version: String,
    pub checksums: HashMap<String, String>,
    /// Compressed download sizes from Cloud/GitHub (bytes), keyed by asset name.
    pub sizes: HashMap<String, u64>,
}

pub(crate) async fn fetch_latest_release() -> Result<LatestRelease> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(45))
        .user_agent(format!("scalattice-agent/{}", current_version()))
        .build()
        .context("build HTTP client")?;

    let base = release_base();
    let response = client
        .get(format!("{base}/latest"))
        .header("Accept", "application/json")
        .send()
        .await
        .context("request Scalattice Cloud latest release")?
        .error_for_status()
        .context("Scalattice Cloud latest release request failed")?;

    let payload: serde_json::Value = response
        .json()
        .await
        .context("parse Scalattice Cloud release JSON")?;
    let tag = payload
        .get("tag")
        .and_then(|v| v.as_str())
        .context("release missing tag")?
        .to_string();
    let version = payload
        .get("version")
        .and_then(|v| v.as_str())
        .map(normalize_version)
        .unwrap_or_else(|| normalize_version(&tag));
    let mut checksums = HashMap::new();
    if let Some(obj) = payload.get("checksums").and_then(|v| v.as_object()) {
        for (name, value) in obj {
            if let Some(digest) = value.as_str() {
                let hex = digest
                    .trim()
                    .strip_prefix("sha256:")
                    .unwrap_or(digest.trim())
                    .to_ascii_lowercase();
                if !hex.is_empty() {
                    checksums.insert(name.clone(), hex);
                }
            }
        }
    }
    let mut sizes = HashMap::new();
    if let Some(obj) = payload.get("sizes").and_then(|v| v.as_object()) {
        for (name, value) in obj {
            if let Some(n) = value.as_u64() {
                if n > 0 {
                    sizes.insert(name.clone(), n);
                }
            } else if let Some(n) = value.as_f64() {
                if n > 0.0 && n.is_finite() {
                    sizes.insert(name.clone(), n as u64);
                }
            }
        }
    }
    // Prefer per-asset sizes from latestAssets when top-level sizes are missing.
    if let Some(obj) = payload.get("latestAssets").and_then(|v| v.as_object()) {
        for (name, value) in obj {
            if sizes.contains_key(name) {
                continue;
            }
            if let Some(n) = value.get("size").and_then(|v| v.as_u64()) {
                if n > 0 {
                    sizes.insert(name.clone(), n);
                }
            }
        }
    }
    Ok(LatestRelease {
        tag,
        version,
        checksums,
        sizes,
    })
}

pub(crate) fn release_base() -> String {
    crate::config::loopback_http_override("SCALATTICE_UPDATE_BASE")
        .unwrap_or_else(|| CLOUD_RELEASE_BASE.to_string())
}

pub(crate) fn release_download_url(tag: &str, asset_name: &str) -> String {
    format!(
        "{}/download/{}/{}",
        release_base(),
        urlencoding_path(tag),
        urlencoding_path(asset_name)
    )
}

fn urlencoding_path(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '_' | '.' | '~' => c.to_string(),
            _ => format!("%{:02X}", c as u8),
        })
        .collect()
}

/// HEAD (or ranged GET) the download URL to learn Content-Length when `/latest`
/// did not include `sizes`.
pub(crate) async fn probe_release_asset_size(tag: &str, asset_name: &str) -> Option<u64> {
    let url = release_download_url(tag, asset_name);
    let client = release_download_client().ok()?;
    let response = client.head(&url).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response
        .content_length()
        .filter(|n| *n >= MIN_RELEASE_BYTES)
}

fn is_retryable_release_error(err: &anyhow::Error) -> bool {
    let text = format!("{err:#}").to_ascii_lowercase();
    if text.contains("404")
        || text.contains("401")
        || text.contains("403")
        || text.contains("410")
        || text.contains("checksum mismatch")
        || text.contains("missing or invalid published sha-256")
    {
        return false;
    }
    text.contains("end of file")
        || text.contains("error decoding response body")
        || text.contains("error reading a body")
        || text.contains("error sending request")
        || text.contains("connection")
        || text.contains("timed out")
        || text.contains("timeout")
        || text.contains("reset")
        || text.contains("broken pipe")
        || text.contains("unexpected eof")
        || text.contains("stream error")
        || text.contains("internal error")
        || text.contains("temporarily")
        || text.contains("network is unreachable")
        || text.contains("502")
        || text.contains("503")
        || text.contains("504")
        || text.contains("429")
        || text.contains("incomplete download")
        || text.contains("truncated download")
}

fn content_range_total(value: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    let raw = value?.to_str().ok()?.trim();
    let total = raw.split('/').nth(1)?.trim();
    if total == "*" {
        return None;
    }
    total.parse().ok()
}

async fn part_len(path: &Path) -> u64 {
    tokio::fs::metadata(path)
        .await
        .ok()
        .map(|m| m.len())
        .unwrap_or(0)
}

async fn file_sha256_hex(path: &Path) -> Result<String> {
    use tokio::io::AsyncReadExt;
    let mut file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("open {} for checksum", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .await
            .with_context(|| format!("read {} for checksum", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub(crate) async fn download_release_asset(
    tag: &str,
    asset_name: &str,
    dest: &Path,
    expected_sha256: &str,
) -> Result<()> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("refusing to install {asset_name}: missing or invalid published SHA-256 checksum");
    }

    let url = release_download_url(tag, asset_name);
    let mut last_err = None;
    for attempt in 1..=DOWNLOAD_ATTEMPTS {
        match download_release_asset_once(&url, asset_name, dest, &expected).await {
            Ok(()) => return Ok(()),
            Err(err) => {
                let retryable = is_retryable_release_error(&err);
                if attempt < DOWNLOAD_ATTEMPTS && retryable {
                    eprintln!(
                        "Download failed (attempt {attempt}/{DOWNLOAD_ATTEMPTS}): {err:#}. Resuming…"
                    );
                    last_err = Some(err);
                    tokio::time::sleep(Duration::from_secs(u64::from(attempt) * 3)).await;
                    continue;
                }
                return Err(err);
            }
        }
    }
    Err(last_err.unwrap())
}

async fn download_release_asset_once(
    url: &str,
    asset_name: &str,
    dest: &Path,
    expected_sha256: &str,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .context("create download directory")?;
    }

    let tmp = dest.with_file_name(format!(
        "{}.part",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download")
    ));

    let client = release_download_client()?;
    let existing = part_len(&tmp).await;
    let mut request = client.get(url);
    if existing > 0 {
        request = request.header(RANGE, format!("bytes={existing}-"));
        eprintln!("Resuming {asset_name} from {existing} bytes…");
    }

    let response = request
        .send()
        .await
        .with_context(|| format!("download asset from {url}"))?;
    let status = response.status();

    if status == StatusCode::RANGE_NOT_SATISFIABLE && existing > 0 {
        // Already complete according to the server — fall through to checksum.
    } else if !status.is_success() {
        let code = status.as_u16();
        let body = response.text().await.unwrap_or_default();
        let snippet: String = body.chars().take(180).collect();
        bail!("asset download failed for {asset_name} (HTTP {code}) {snippet}");
    } else {
        let resume = existing > 0 && status == StatusCode::PARTIAL_CONTENT;
        if existing > 0 && !resume {
            eprintln!("Server ignored resume for {asset_name}; restarting from byte 0");
            let _ = tokio::fs::remove_file(&tmp).await;
        }
        let start_at = if resume { existing } else { 0 };
        let expected_total = if resume {
            content_range_total(response.headers().get(CONTENT_RANGE)).or_else(|| {
                response
                    .content_length()
                    .map(|n| start_at.saturating_add(n))
            })
        } else {
            response.content_length()
        };

        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(resume)
            .truncate(!resume)
            .open(&tmp)
            .await
            .with_context(|| format!("open {}", tmp.display()))?;
        let mut stream = response.bytes_stream();
        let mut written = start_at;
        let mut last_progress_mb = written / (1024 * 1024);

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("read release asset chunk")?;
            written = written.saturating_add(chunk.len() as u64);
            file.write_all(&chunk)
                .await
                .context("write release asset chunk")?;
            let mb = written / (1024 * 1024);
            if mb >= last_progress_mb + 5 {
                last_progress_mb = mb;
                if let Some(total) = expected_total {
                    eprintln!("  … {mb} / {} MB", total / (1024 * 1024));
                } else {
                    eprintln!("  … {mb} MB");
                }
            }
        }
        file.flush().await.context("flush release asset download")?;
        drop(file);

        if let Some(expected_len) = expected_total {
            if written < expected_len {
                bail!("incomplete download for {asset_name}: got {written} of {expected_len} bytes");
            }
            if written > expected_len {
                let _ = tokio::fs::remove_file(&tmp).await;
                bail!(
                    "download larger than expected for {asset_name}: got {written} of {expected_len} bytes"
                );
            }
        }
    }

    let downloaded = part_len(&tmp).await;
    if downloaded < MIN_RELEASE_BYTES {
        tokio::fs::remove_file(&tmp).await.ok();
        bail!("download for {asset_name} looks too small ({downloaded} bytes)");
    }

    let actual = file_sha256_hex(&tmp).await?;
    if actual != expected_sha256 {
        tokio::fs::remove_file(&tmp).await.ok();
        bail!("checksum mismatch for {asset_name}: expected {expected_sha256}, got {actual}");
    }

    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .context("recreate download directory before finalize")?;
    }
    if !tmp.exists() {
        bail!(
            "download temp {} vanished before install (another update may be running; stop the agent and retry)",
            tmp.display()
        );
    }
    tokio::fs::rename(&tmp, dest)
        .await
        .with_context(|| format!("finalize {}", dest.display()))?;
    Ok(())
}

fn release_download_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        // Long release tarballs routinely exceed HTTP/2 proxy idle limits; HTTP/1.1
        // plus resume is much more reliable through Cloud → GitHub.
        .http1_only()
        .connect_timeout(Duration::from_secs(60))
        .tcp_keepalive(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90))
        .user_agent(format!("scalattice-agent/{}", current_version()))
        .build()
        .context("build HTTP client")
}
