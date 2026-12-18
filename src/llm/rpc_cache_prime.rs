//! Pre-seed GGML-RPC `SET_TENSOR_HASH` disk cache from a local GGUF.
//!
//! Peers already download the full weight file. Priming writes FNV-1a hash files
//! that match llama.cpp ggml-rpc so the first cross-machine shard skips Wi-Fi
//! weight pushes for large tensors. VRAM is still allocated only for the job.

use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use tracing::{info, warn};

/// Must match vendored `ggml-rpc.cpp` HASH_THRESHOLD (1 MiB).
pub const HASH_THRESHOLD: u64 = 1024 * 1024;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";

fn priming_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn refs_dir() -> PathBuf {
    crate::paths::rpc_tensor_cache_dir().join("refs")
}

fn ref_path_for_runtime(runtime_model: &str) -> PathBuf {
    let key = runtime_model.replace('/', "__");
    refs_dir().join(format!("{key}.hashes"))
}

/// 64-bit FNV-1a matching ggml-rpc `fnv_hash`.
pub fn fnv_hash(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// (type_size, blck_size) for ggml types we prime. Unknown / exotic quants are skipped
/// (first job may still upload those; Q4_K_M / Q5_K_M / Q6_K are covered).
fn ggml_type_size_blck(type_id: u32) -> Option<(u64, u64)> {
    match type_id {
        0 => Some((4, 1)),      // F32
        1 => Some((2, 1)),      // F16
        2 => Some((18, 32)),    // Q4_0
        3 => Some((20, 32)),    // Q4_1
        6 => Some((22, 32)),    // Q5_0
        7 => Some((24, 32)),    // Q5_1
        8 => Some((34, 32)),    // Q8_0
        9 => Some((36, 32)),    // Q8_1
        10 => Some((84, 256)),  // Q2_K
        11 => Some((110, 256)), // Q3_K
        12 => Some((144, 256)), // Q4_K
        13 => Some((176, 256)), // Q5_K
        14 => Some((210, 256)), // Q6_K
        15 => Some((292, 256)), // Q8_K
        24 => Some((1, 1)),     // I8
        25 => Some((2, 1)),     // I16
        26 => Some((4, 1)),     // I32
        27 => Some((8, 1)),     // I64
        28 => Some((8, 1)),     // F64
        30 => Some((2, 1)),     // BF16
        _ => None,
    }
}

fn tensor_nbytes(dims: &[u64], type_id: u32) -> Option<u64> {
    let (type_size, blck) = ggml_type_size_blck(type_id)?;
    if blck == 0 {
        return None;
    }
    let mut nelems: u64 = 1;
    for &d in dims {
        nelems = nelems.saturating_mul(d.max(1));
    }
    if nelems % blck != 0 {
        return None;
    }
    Some(nelems / blck * type_size)
}

struct TensorInfo {
    offset: u64,
    size: u64,
}

fn parse_gguf_tensors(path: &Path) -> Result<(u64, Vec<TensorInfo>)> {
    let mut file = File::open(path).with_context(|| format!("open gguf {}", path.display()))?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if magic != GGUF_MAGIC {
        bail!("not a gguf: {}", path.display());
    }
    let version = read_u32(&mut file)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported gguf version {version}");
    }
    let n_tensors = read_u64(&mut file)?;
    let n_kv = read_u64(&mut file)?;
    for _ in 0..n_kv {
        let _key = read_string(&mut file)?;
        let value_type = read_u32(&mut file)?;
        skip_value(&mut file, value_type)?;
    }

    let mut infos = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let _name = read_string(&mut file)?;
        let n_dims = read_u32(&mut file)? as usize;
        if n_dims > 4 {
            bail!("gguf tensor dims {n_dims}");
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut file)?);
        }
        let type_id = read_u32(&mut file)?;
        let offset = read_u64(&mut file)?;
        if let Some(size) = tensor_nbytes(&dims, type_id) {
            infos.push(TensorInfo { offset, size });
        }
    }

    let data_start = file.stream_position()?;
    let align = 32u64;
    let data_start = data_start.div_ceil(align) * align;

    Ok((data_start, infos))
}

fn read_u32(file: &mut File) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(file: &mut File) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string(file: &mut File) -> std::io::Result<String> {
    let len = read_u64(file)?;
    if len > 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf string too large",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_value(file: &mut File, value_type: u32) -> std::io::Result<()> {
    match value_type {
        0 | 1 | 7 => {
            file.seek(SeekFrom::Current(1))?;
        }
        2 | 3 => {
            file.seek(SeekFrom::Current(2))?;
        }
        4 | 5 | 6 => {
            file.seek(SeekFrom::Current(4))?;
        }
        8 => {
            let len = read_u64(file)?;
            file.seek(SeekFrom::Current(len as i64))?;
        }
        9 => {
            let elem_type = read_u32(file)?;
            let count = read_u64(file)?;
            for _ in 0..count.min(10_000_000) {
                skip_value(file, elem_type)?;
            }
        }
        10 | 11 | 12 => {
            file.seek(SeekFrom::Current(8))?;
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unknown gguf value type",
            ));
        }
    }
    Ok(())
}

fn stream_prime(model_path: &Path, cache_dir: &Path) -> Result<(usize, u64, Vec<String>)> {
    let (data_start, infos) = parse_gguf_tensors(model_path)?;
    let mut file = File::open(model_path)?;
    let mut primed = 0usize;
    let mut bytes = 0u64;
    let mut hashes = Vec::new();

    for info in infos {
        if info.size <= HASH_THRESHOLD {
            continue;
        }
        let mut buf = vec![0u8; info.size as usize];
        file.seek(SeekFrom::Start(data_start + info.offset))?;
        if let Err(err) = file.read_exact(&mut buf) {
            warn!(
                path = %model_path.display(),
                offset = info.offset,
                size = info.size,
                error = %err,
                "rpc cache prime: skip unreadable tensor"
            );
            continue;
        }
        let hash = fnv_hash(&buf);
        let name = format!("{hash:016x}");
        hashes.push(name.clone());
        let target = cache_dir.join(&name);
        if target.is_file() {
            if let Ok(meta) = fs::metadata(&target) {
                if meta.len() == info.size {
                    primed += 1;
                    bytes += info.size;
                    continue;
                }
            }
        }
        let tmp = cache_dir.join(format!("{name}.part"));
        {
            let mut out =
                File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
            out.write_all(&buf)?;
            out.sync_all()?;
        }
        fs::rename(&tmp, &target).with_context(|| format!("rename {}", target.display()))?;
        primed += 1;
        bytes += info.size;
    }
    Ok((primed, bytes, hashes))
}

/// Stream-prime hash cache from `model_path`. Idempotent. One tensor at a time (low RAM).
#[allow(dead_code)]
pub fn prime_rpc_cache_from_gguf(model_path: &Path) -> Result<(usize, u64)> {
    let cache_dir = crate::paths::rpc_tensor_cache_dir();
    fs::create_dir_all(&cache_dir)
        .with_context(|| format!("create rpc cache {}", cache_dir.display()))?;
    let _guard = priming_lock().lock().unwrap_or_else(|e| e.into_inner());
    let (primed, bytes, _) = stream_prime(model_path, &cache_dir)?;
    info!(
        path = %model_path.display(),
        tensors = primed,
        mb = bytes / (1024 * 1024),
        cache = %cache_dir.display(),
        "rpc tensor hash cache primed from GGUF"
    );
    Ok((primed, bytes))
}

fn write_refs(runtime_model: &str, hashes: &[String]) -> Result<()> {
    fs::create_dir_all(refs_dir())?;
    let path = ref_path_for_runtime(runtime_model);
    fs::write(&path, hashes.join("\n")).with_context(|| format!("write refs {}", path.display()))?;
    Ok(())
}

/// Prime + write refs for a runtime model. Best-effort; logs on failure.
pub fn prime_runtime_model(runtime_model: &str, model_path: &Path) {
    let cache_dir = crate::paths::rpc_tensor_cache_dir();
    if let Err(err) = fs::create_dir_all(&cache_dir) {
        warn!(error = %err, "rpc cache dir create failed");
        return;
    }
    let _guard = priming_lock().lock().unwrap_or_else(|e| e.into_inner());
    match stream_prime(model_path, &cache_dir) {
        Ok((primed, bytes, hashes)) => {
            if let Err(err) = write_refs(runtime_model, &hashes) {
                warn!(
                    runtime_model = %runtime_model,
                    error = %format!("{err:#}"),
                    "rpc cache refs write failed"
                );
            }
            info!(
                runtime_model = %runtime_model,
                path = %model_path.display(),
                tensors = primed,
                mb = bytes / (1024 * 1024),
                "rpc tensor hash cache primed from GGUF"
            );
        }
        Err(err) => {
            warn!(
                runtime_model = %runtime_model,
                path = %model_path.display(),
                error = %format!("{err:#}"),
                "rpc cache prime failed"
            );
        }
    }
}

/// Drop hash files solely owned by this runtime model after weight purge.
pub fn prune_rpc_cache_for_runtime(runtime_model: &str) {
    let ref_path = ref_path_for_runtime(runtime_model);
    let Ok(body) = fs::read_to_string(&ref_path) else {
        let _ = fs::remove_file(&ref_path);
        return;
    };
    let ours: HashSet<String> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if ours.is_empty() {
        let _ = fs::remove_file(&ref_path);
        return;
    }

    let mut still_needed: HashSet<String> = HashSet::new();
    if let Ok(entries) = fs::read_dir(refs_dir()) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path == ref_path {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                for line in text.lines() {
                    let h = line.trim();
                    if ours.contains(h) {
                        still_needed.insert(h.to_string());
                    }
                }
            }
        }
    }

    let cache_dir = crate::paths::rpc_tensor_cache_dir();
    let mut removed = 0usize;
    for hash in &ours {
        if still_needed.contains(hash) {
            continue;
        }
        let file = cache_dir.join(hash);
        if fs::remove_file(&file).is_ok() {
            removed += 1;
        }
    }
    let _ = fs::remove_file(&ref_path);
    if removed > 0 {
        info!(
            runtime_model = %runtime_model,
            removed,
            "pruned rpc tensor hash cache after model delete"
        );
    }
}

/// Background prime after download / on startup.
pub fn spawn_prime_runtime_model(runtime_model: String, model_path: PathBuf) {
    std::thread::Builder::new()
        .name("rpc-cache-prime".into())
        .spawn(move || {
            prime_runtime_model(&runtime_model, &model_path);
        })
        .ok();
}

/// Block until this GGUF is primed (or prime now).
#[allow(dead_code)]
pub fn ensure_primed(model_path: &Path) -> Result<()> {
    prime_rpc_cache_from_gguf(model_path).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_matches_known_vector() {
        assert_eq!(fnv_hash(b""), 0xcbf29ce484222325);
        let a = fnv_hash(b"scalattice");
        let b = fnv_hash(b"scalattice");
        assert_eq!(a, b);
        assert_ne!(a, fnv_hash(b"scalattice!"));
    }

    #[test]
    fn q4_k_nbytes() {
        let n = tensor_nbytes(&[4096, 4096], 12).unwrap();
        assert_eq!(n, 16_777_216 / 256 * 144);
    }
}
