//! SHA-256 verification for catalog weight files.

use crate::protocol::ModelWeights;
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::io::AsyncReadExt;

/// Normalize catalog / Hub digests to lowercase 64-hex, or None if unknown/invalid.
pub fn normalize_sha256_hex(raw: &str) -> Option<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let hex = trimmed
        .strip_prefix("sha256:")
        .unwrap_or(trimmed.as_str())
        .trim();
    if hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(hex.to_string())
    } else {
        None
    }
}

/// Expected digest for a weight path listed in the catalog (primary or companion).
pub fn expected_sha_for_repo_path(weights: &ModelWeights, repo_path: &str) -> Option<String> {
    let want = repo_path.trim();
    if want.is_empty() {
        return None;
    }
    if weights.filename.trim() == want {
        return weights.sha256.as_deref().and_then(normalize_sha256_hex);
    }
    for (i, companion) in weights.companion_filenames.iter().enumerate() {
        if companion.trim() == want {
            let digest = weights.companion_sha256.get(i)?.as_str();
            return normalize_sha256_hex(digest);
        }
    }
    None
}

fn sha256_marker_path(weight_path: &Path) -> PathBuf {
    let mut name = weight_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("weights")
        .to_string();
    name.push_str(".sha256");
    weight_path.with_file_name(name)
}

async fn read_marker(path: &Path) -> Option<String> {
    let raw = tokio::fs::read_to_string(path).await.ok()?;
    normalize_sha256_hex(&raw)
}

async fn write_marker(path: &Path, digest: &str) {
    let _ = tokio::fs::write(path, digest.as_bytes()).await;
}

pub async fn file_sha256_hex(path: &Path) -> Result<String> {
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

/// When `expected` is a valid digest, hash `path` (or trust a matching sidecar) and
/// delete+error on mismatch. Unknown/empty expected digests are a no-op.
pub async fn verify_file_sha256(path: &Path, expected: Option<&str>) -> Result<()> {
    let Some(want) = expected.and_then(normalize_sha256_hex) else {
        return Ok(());
    };
    let marker = sha256_marker_path(path);
    if read_marker(&marker).await.as_deref() == Some(want.as_str()) {
        return Ok(());
    }
    let actual = file_sha256_hex(path).await?;
    if actual != want {
        let _ = tokio::fs::remove_file(path).await;
        let _ = tokio::fs::remove_file(&marker).await;
        bail!(
            "checksum mismatch for {}: expected {want}, got {actual}",
            path.display()
        );
    }
    write_marker(&marker, &want).await;
    Ok(())
}

/// Verify every catalog weight file that has a digest. Returns false if any
/// expected digest fails (file missing or mismatch after delete).
pub async fn catalog_weight_digests_ok(runtime_model: &str, weights: &ModelWeights) -> bool {
    use super::storage::{target_gguf_path, weight_filenames};
    for repo_path in weight_filenames(weights) {
        let Some(expected) = expected_sha_for_repo_path(weights, repo_path) else {
            continue;
        };
        let path = target_gguf_path(runtime_model, repo_path);
        if !path.is_file() {
            return false;
        }
        match verify_file_sha256(&path, Some(&expected)).await {
            Ok(()) => {}
            Err(err) => {
                tracing::warn!(
                    runtime_model = %runtime_model,
                    file = %repo_path,
                    error = %err,
                    "weight digest check failed"
                );
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_accepts_prefixed_and_plain() {
        let hex = "b".repeat(64);
        assert_eq!(
            normalize_sha256_hex(&format!("sha256:{hex}")).as_deref(),
            Some(hex.as_str())
        );
        assert_eq!(normalize_sha256_hex(&hex).as_deref(), Some(hex.as_str()));
        assert!(normalize_sha256_hex("deadbeef").is_none());
    }
}
