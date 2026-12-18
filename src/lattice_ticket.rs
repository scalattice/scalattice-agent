//! Short-lived Lattice admission tickets (HMAC-SHA256).
//!
//! Ticket binds modelId + optional shardId/expectedSha so a wrong piece cannot
//! quietly serve under another member's identity.
//!
//! Secret resolution (first match wins):
//! 1. Cloud-pushed value from ready/pong `agentRuntimePolicy.latticeTicketSecret`
//! 2. `SCALATTICE_LATTICE_TICKET_SECRET` / `LATTICE_TICKET_SECRET` env (lab)

use anyhow::{bail, Context, Result};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::env;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LatticeTicket {
    pub plan_id: String,
    pub model_id: String,
    pub members: Vec<String>,
    #[serde(default)]
    pub shard_id: String,
    #[serde(default)]
    pub expected_sha: String,
    /// Fabric relay claims (omit on legacy shard-admission tickets).
    #[serde(default)]
    pub coordinator_node_id: String,
    #[serde(default)]
    pub peer_node_id: String,
    #[serde(default)]
    pub slot_ids: Vec<String>,
    pub exp: i64,
}

fn cloud_secret_slot() -> &'static Mutex<Option<String>> {
    static SLOT: Mutex<Option<String>> = Mutex::new(None);
    &SLOT
}

/// Install the cloud-pushed ticket HMAC key (ready/pong). Empty clears it.
pub fn set_cloud_ticket_secret(secret: &str) {
    let trimmed = secret.trim();
    if let Ok(mut g) = cloud_secret_slot().lock() {
        *g = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
}

fn secret() -> Option<String> {
    if let Ok(g) = cloud_secret_slot().lock() {
        if let Some(s) = g.as_ref().filter(|s| !s.is_empty()) {
            return Some(s.clone());
        }
    }
    env::var("SCALATTICE_LATTICE_TICKET_SECRET")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            env::var("LATTICE_TICKET_SECRET")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

/// Verify a `payload.b64.sig.b64` ticket. Enforces expiry + optional shard bind.
pub fn verify_ticket(
    token: &str,
    want_model: &str,
    want_shard: &str,
    want_sha: &str,
) -> Result<LatticeTicket> {
    let secret = secret().context("lattice_ticket_secret_unset")?;
    let mut parts = token.split('.');
    let raw_b64 = parts.next().context("lattice_ticket_malformed")?;
    let sig_b64 = parts.next().context("lattice_ticket_malformed")?;
    if parts.next().is_some() {
        bail!("lattice_ticket_malformed");
    }
    let raw = b64url_decode(raw_b64)?;
    let sig = b64url_decode(sig_b64)?;
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())?;
    mac.update(&raw);
    mac.verify_slice(&sig)
        .map_err(|_| anyhow::anyhow!("lattice_ticket_bad_sig"))?;
    let ticket: LatticeTicket = serde_json::from_slice(&raw)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    if now > ticket.exp {
        bail!("lattice_ticket_expired");
    }
    if !want_model.is_empty() && !ticket.model_id.eq_ignore_ascii_case(want_model) {
        bail!("lattice_ticket_model_mismatch");
    }
    if !want_shard.is_empty() && ticket.shard_id != want_shard {
        bail!("lattice_ticket_shard_mismatch");
    }
    if !want_sha.is_empty() && !ticket.expected_sha.eq_ignore_ascii_case(want_sha) {
        bail!("lattice_ticket_sha_mismatch");
    }
    Ok(ticket)
}

fn b64url_decode(s: &str) -> Result<Vec<u8>> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(s)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(s))
        .context("lattice_ticket_malformed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use std::sync::Mutex;

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn ticket_secret_round_trip_and_cloud_override() {
        let _guard = test_lock();
        let prev_cloud = cloud_secret_slot().lock().ok().and_then(|g| g.clone());
        let prev_env = std::env::var("SCALATTICE_LATTICE_TICKET_SECRET").ok();

        set_cloud_ticket_secret("");
        std::env::set_var("SCALATTICE_LATTICE_TICKET_SECRET", "test-secret-roundtrip");
        let ticket = LatticeTicket {
            plan_id: "p1".into(),
            model_id: "m1".into(),
            members: vec!["a".into()],
            shard_id: "piece-0".into(),
            expected_sha: "deadbeef".into(),
            coordinator_node_id: String::new(),
            peer_node_id: String::new(),
            slot_ids: Vec::new(),
            exp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs() as i64
                + 60,
        };
        let raw = serde_json::to_vec(&ticket).unwrap();
        let mut mac = HmacSha256::new_from_slice(b"test-secret-roundtrip").unwrap();
        mac.update(&raw);
        let sig = mac.finalize().into_bytes();
        let tok = format!(
            "{}.{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&raw),
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&sig)
        );
        let got = verify_ticket(&tok, "m1", "piece-0", "deadbeef").unwrap();
        assert_eq!(got.plan_id, "p1");

        std::env::set_var("SCALATTICE_LATTICE_TICKET_SECRET", "env-secret");
        set_cloud_ticket_secret("cloud-secret");
        assert_eq!(secret().as_deref(), Some("cloud-secret"));
        set_cloud_ticket_secret("");
        assert_eq!(secret().as_deref(), Some("env-secret"));

        match prev_env {
            Some(v) => std::env::set_var("SCALATTICE_LATTICE_TICKET_SECRET", v),
            None => std::env::remove_var("SCALATTICE_LATTICE_TICKET_SECRET"),
        }
        match prev_cloud {
            Some(v) => set_cloud_ticket_secret(&v),
            None => set_cloud_ticket_secret(""),
        }
    }
}
