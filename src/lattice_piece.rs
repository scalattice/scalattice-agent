//! Lattice piece assignment + SHA-256 integrity before shard serve.
//!
//! Cloud placement (`placedPieces` on ready/pong) and catalog recipes both
//! feed this module. [`assign_from_catalog`] / [`assign_from_placement`] /
//! [`admit_for_invoke`] bind the on-disk GGUF to a shard id + expected SHA so a
//! ticket-bound invoke cannot silently run the wrong file.

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tracing::{info, warn};

#[derive(Debug, Clone)]
struct PieceAssignment {
    #[allow(dead_code)]
    model_id: String,
    shard_id: String,
    #[allow(dead_code)]
    expected_sha: String,
    path: PathBuf,
}

/// One machine-local Lattice slice from cloud `placedPieces`.
#[derive(Debug, Clone, Default)]
pub struct PlacedPieceSpec {
    pub model_id: String,
    pub shard_id: String,
    pub sha256: String,
    pub filename: String,
}

static ASSIGNED: Mutex<Option<PieceAssignment>> = Mutex::new(None);
static PLACED: Mutex<Vec<PlacedPieceSpec>> = Mutex::new(Vec::new());

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn assignment_matches(model_id: &str, shard_id: &str, expected_sha: &str, path: &Path) -> bool {
    let want = expected_sha.trim().to_ascii_lowercase();
    current_piece().is_some_and(|p| {
        p.model_id == model_id
            && p.shard_id == shard_id
            && p.path == path
            && !p.expected_sha.is_empty()
            && p.expected_sha == want
    })
}

/// Record the piece this agent is allowed to serve for Lattice pods.
/// Skips a full-file SHA when the same bind is already verified (policy pushes
/// used to re-hash multi-GB GGUFs on the WebSocket thread and stall the session).
pub fn assign_piece(model_id: &str, shard_id: &str, expected_sha: &str, path: PathBuf) -> Result<()> {
    if assignment_matches(model_id, shard_id, expected_sha, &path) {
        return Ok(());
    }
    let sha = verify_file_sha256(&path, expected_sha)?;
    let mut g = ASSIGNED.lock().unwrap();
    *g = Some(PieceAssignment {
        model_id: model_id.to_string(),
        shard_id: shard_id.to_string(),
        expected_sha: sha,
        path,
    });
    Ok(())
}

fn record_assignment(model_id: &str, shard_id: &str, expected_sha: String, path: PathBuf) {
    let mut g = ASSIGNED.lock().unwrap();
    *g = Some(PieceAssignment {
        model_id: model_id.to_string(),
        shard_id: shard_id.to_string(),
        expected_sha,
        path,
    });
}

#[allow(dead_code)] // Used when placement clears all binds without a path.
pub fn clear_piece() {
    *ASSIGNED.lock().unwrap() = None;
}

/// Drop the assignment when the bound file is purged.
pub fn clear_piece_if_path(path: &Path) {
    let mut g = ASSIGNED.lock().unwrap();
    if g.as_ref().is_some_and(|p| p.path == path) {
        *g = None;
    }
}

fn current_piece() -> Option<PieceAssignment> {
    ASSIGNED.lock().unwrap().clone()
}

fn placement_contains(model_id: &str, shard_id: &str) -> bool {
    let g = PLACED.lock().unwrap();
    g.iter().any(|p| p.model_id == model_id && p.shard_id == shard_id)
}

/// Replace cloud placement for this machine. Clears a stale bind when the
/// assigned model/shard is no longer in the list (including empty list).
pub fn set_placed_pieces(pieces: Vec<PlacedPieceSpec>) {
    {
        let mut g = PLACED.lock().unwrap();
        *g = pieces;
    }
    let still_ok = current_piece()
        .map(|p| placement_contains(&p.model_id, &p.shard_id))
        .unwrap_or(true);
    if !still_ok {
        clear_piece();
        info!("lattice piece cleared; no longer in cloud placedPieces");
    }
}

fn piece_for_model(model_id: &str) -> Option<PlacedPieceSpec> {
    let g = PLACED.lock().unwrap();
    g.iter().find(|p| p.model_id == model_id).cloned()
}

/// Refuse to serve when on-disk bytes do not match expectedSha.
pub fn verify_file_sha256(path: &Path, expected_sha: &str) -> Result<String> {
    let want = expected_sha.trim().to_ascii_lowercase();
    if want.is_empty() {
        bail!("lattice_piece_sha_required");
    }
    let mut f = File::open(path).with_context(|| format!("open piece {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let got = hex_encode(&hasher.finalize());
    if got != want {
        bail!("lattice_piece_sha_mismatch: expected {want}, got {got}");
    }
    Ok(got)
}

/// Bind from cloud placement when this model has a placed piece and GGUF on disk.
pub fn assign_from_placement(model_id: &str, runtime_model: &str) -> Result<()> {
    let Some(piece) = piece_for_model(model_id) else {
        return Ok(());
    };
    let shard_id = piece.shard_id.trim();
    if shard_id.is_empty() {
        return Ok(());
    }
    let runtime = if runtime_model.trim().is_empty() {
        model_id
    } else {
        runtime_model.trim()
    };
    let Some(path) = crate::models::resolve_model_gguf(runtime) else {
        return Ok(());
    };
    let sha = piece.sha256.trim();
    if !sha.is_empty() {
        assign_piece(model_id, shard_id, sha, path.clone())?;
        info!(
            model = %model_id,
            shard = %shard_id,
            path = %path.display(),
            "lattice piece assigned from placedPieces sha"
        );
        return Ok(());
    }
    let want_name = piece.filename.trim();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if !want_name.is_empty() && want_name != file_name {
        warn!(
            model = %model_id,
            shard = %shard_id,
            want = %want_name,
            got = %file_name,
            "placedPieces filename did not match on-disk weights"
        );
        return Ok(());
    }
    record_assignment(model_id, shard_id, String::new(), path.clone());
    info!(
        model = %model_id,
        shard = %shard_id,
        path = %path.display(),
        "lattice piece assigned from placedPieces (no sha yet)"
    );
    Ok(())
}

/// After a model install/cache hit, bind any catalog lattice piece whose SHA
/// matches the on-disk GGUF (or whose filename matches when SHA is empty).
/// Prefer cloud `placedPieces` when present for this model.
pub fn assign_from_catalog(model: &crate::protocol::CatalogModel) -> Result<()> {
    let runtime = if model.runtime_model.trim().is_empty() {
        model.model_id.as_str()
    } else {
        model.runtime_model.as_str()
    };
    if piece_for_model(&model.model_id).is_some() {
        return assign_from_placement(&model.model_id, runtime);
    }
    let pieces = &model.lattice_pieces;
    if pieces.is_empty() {
        return Ok(());
    }
    let Some(path) = crate::models::resolve_model_gguf(runtime) else {
        return Ok(());
    };
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    for piece in pieces {
        let shard_id = piece.shard_id.trim();
        if shard_id.is_empty() {
            continue;
        }
        let sha = piece.sha256.trim();
        if !sha.is_empty() {
            if assignment_matches(&model.model_id, shard_id, sha, &path) {
                return Ok(());
            }
            match verify_file_sha256(&path, sha) {
                Ok(got) => {
                    record_assignment(&model.model_id, shard_id, got, path.clone());
                    info!(
                        model = %model.model_id,
                        shard = %shard_id,
                        path = %path.display(),
                        "lattice piece assigned from catalog sha"
                    );
                    return Ok(());
                }
                Err(err) => {
                    warn!(
                        model = %model.model_id,
                        shard = %shard_id,
                        error = %format!("{err:#}"),
                        "catalog lattice piece sha did not match on-disk weights"
                    );
                    continue;
                }
            }
        }
        let want_name = piece.filename.trim();
        if !want_name.is_empty() && want_name == file_name {
            // Filename match without sha — still bind shard id; invoke admit
            // will require sha when the ticket carries one.
            record_assignment(
                &model.model_id,
                shard_id,
                String::new(),
                path.clone(),
            );
            info!(
                model = %model.model_id,
                shard = %shard_id,
                path = %path.display(),
                "lattice piece assigned from catalog filename"
            );
            return Ok(());
        }
    }
    Ok(())
}

/// Admission for a ticket-bound shard invoke: on-disk GGUF must match sha,
/// and the bound shard id must match when already assigned.
pub fn admit_for_invoke(
    model_id: &str,
    runtime_model: &str,
    shard_id: &str,
    expected_sha: &str,
) -> Result<()> {
    let shard_id = shard_id.trim();
    let expected_sha = expected_sha.trim();
    if shard_id.is_empty() {
        return Ok(());
    }
    if expected_sha.is_empty() {
        bail!("lattice_piece_sha_required");
    }
    let runtime = if runtime_model.trim().is_empty() {
        model_id
    } else {
        runtime_model.trim()
    };
    let path = crate::models::resolve_model_gguf(runtime)
        .with_context(|| format!("lattice_piece_missing_weights:{runtime}"))?;

    if let Some(p) = current_piece() {
        if p.shard_id != shard_id {
            bail!("lattice_piece_shard_mismatch");
        }
        if p.path != path {
            bail!("lattice_piece_path_mismatch");
        }
        let want = expected_sha.trim().to_ascii_lowercase();
        if !p.expected_sha.is_empty() && p.expected_sha == want {
            return Ok(());
        }
        verify_file_sha256(&path, expected_sha)?;
        return Ok(());
    }

    assign_piece(model_id, shard_id, expected_sha, path)?;
    Ok(())
}
