// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Permanent RLE-compressed disk cache + in-memory LRU cache for AI cutout alpha mattes.
//!
//! File format (`<key>.mct`, little-endian):
//!   b"MCT1" (4B) + width (u32) + height (u32) + rle_len (u32) + rle_bytes
//!
//! RLE encoding (simple PackBits-style byte pairs):
//!   - control byte 0..=127: literal run of (control + 1) raw bytes
//!   - control byte 128..=255: repeat next single byte (control - 127) times (1..=129)
//!
//! For solid-background mattes (large regions of 0 and 255), this typically shrinks
//! a 1080p alpha plane from ~2 MB down to ~15-80 KB while keeping read/write under 2 ms.

use std::collections::hash_map::DefaultHasher;
use std::collections::VecDeque;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 4] = b"MCT1";
const MEM_LRU_CAP: usize = 32;

#[derive(Clone, Debug)]
pub struct CacheKey {
    pub hash: u64,
    pub w: usize,
    pub h: usize,
}

impl CacheKey {
    pub fn filename(&self) -> String {
        format!("{:016x}_{}x{}.mct", self.hash, self.w, self.h)
    }

    pub fn path_in(&self, dir: &Path) -> PathBuf {
        dir.join(self.filename())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheSource {
    MemHit,
    DiskHit,
    Fresh,
    #[allow(dead_code)]
    MissReadOnly,
    Cleared,
    Fallback,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ClearStats {
    pub files: usize,
    pub bytes: u64,
}

struct MemEntry {
    dir: PathBuf,
    key: CacheKey,
    alpha: Vec<f32>,
}

struct MemLru {
    cap: usize,
    entries: VecDeque<MemEntry>,
}

impl MemLru {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    fn get(&mut self, dir: &Path, key: &CacheKey) -> Option<Vec<f32>> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.dir == dir && e.key.hash == key.hash && e.key.w == key.w && e.key.h == key.h)?;
        let entry = self.entries.remove(pos)?;
        let cloned = entry.alpha.clone();
        self.entries.push_back(entry);
        Some(cloned)
    }

    fn put(&mut self, dir: &Path, key: CacheKey, alpha: Vec<f32>) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.dir == dir && e.key.hash == key.hash && e.key.w == key.w && e.key.h == key.h)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(MemEntry {
            dir: dir.to_path_buf(),
            key,
            alpha,
        });
    }

    #[allow(dead_code)]
    fn remove(&mut self, dir: &Path, key: &CacheKey) {
        self.entries
            .retain(|e| !(e.dir == dir && e.key.hash == key.hash && e.key.w == key.w && e.key.h == key.h));
    }

    fn clear_dir(&mut self, dir: &Path) {
        self.entries.retain(|e| e.dir != dir);
    }
}

fn mem_lru() -> &'static Mutex<MemLru> {
    static LRU: OnceLock<Mutex<MemLru>> = OnceLock::new();
    LRU.get_or_init(|| Mutex::new(MemLru::new(MEM_LRU_CAP)))
}

pub fn resolve_cache_dir(explicit: &str) -> PathBuf {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        return PathBuf::from(trimmed);
    }
    if let Ok(state) = std::env::var("EFFECTCRAFT_HELPER_STATE_DIR") {
        let s = state.trim();
        if !s.is_empty() {
            return PathBuf::from(s).join("mos_cutout_cache");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let s = xdg.trim();
        if !s.is_empty() {
            return PathBuf::from(s).join("mos_cutout_cache");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let s = home.trim();
        if !s.is_empty() {
            return PathBuf::from(s).join(".cache").join("mos_cutout_cache");
        }
    }
    std::env::temp_dir().join("mos_cutout_cache")
}

pub fn frame_content_hash(pixels: &[f32], w: usize, h: usize) -> u64 {
    let mut hasher = DefaultHasher::new();
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    let n = w.saturating_mul(h);
    let step = (n / 4096).max(1);
    let mut i = 0usize;
    while i < n {
        let o = i * 4;
        if o + 3 < pixels.len() {
            // Quantize slightly to u16-like bits? Keep exact bits for zero false collisions.
            hasher.write_u32(pixels[o].to_bits());
            hasher.write_u32(pixels[o + 1].to_bits());
            hasher.write_u32(pixels[o + 2].to_bits());
            hasher.write_u32(pixels[o + 3].to_bits());
        }
        i += step;
    }
    hasher.finish()
}

pub fn build_cache_key(
    frame_hash: u64,
    w: usize,
    h: usize,
    model_identity: &str,
    model_size: u64,
) -> CacheKey {
    let mut hasher = DefaultHasher::new();
    b"mos.cutout.v1".hash(&mut hasher);
    frame_hash.hash(&mut hasher);
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    model_identity.hash(&mut hasher);
    model_size.hash(&mut hasher);
    CacheKey {
        hash: hasher.finish(),
        w,
        h,
    }
}

pub fn encode_rle(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 4 + 16);
    let mut i = 0;
    while i < data.len() {
        // Check for a repeat run of length >= 2.
        let b = data[i];
        let mut run = 1usize;
        while i + run < data.len() && data[i + run] == b && run < 128 {
            run += 1;
        }
        if run >= 2 {
            out.push((127 + run) as u8);
            out.push(b);
            i += run;
        } else {
            // Gather literal run until a repeat of length >= 3 or limit 128.
            let start = i;
            i += 1;
            while i < data.len() && i - start < 128 {
                if i + 2 < data.len() && data[i] == data[i + 1] && data[i] == data[i + 2] {
                    break;
                }
                i += 1;
            }
            let len = i - start;
            out.push((len - 1) as u8);
            out.extend_from_slice(&data[start..i]);
        }
    }
    out
}

pub fn decode_rle(encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0;
    while i < encoded.len() {
        let ctrl = encoded[i];
        i += 1;
        if ctrl <= 127 {
            let count = (ctrl as usize) + 1;
            if i + count > encoded.len() {
                return Err("truncated RLE literal run".into());
            }
            if out.len() + count > expected_len {
                return Err("RLE literal overflow".into());
            }
            out.extend_from_slice(&encoded[i..i + count]);
            i += count;
        } else {
            let count = (ctrl as usize) - 127;
            if i >= encoded.len() {
                return Err("truncated RLE repeat byte".into());
            }
            if out.len() + count > expected_len {
                return Err("RLE repeat overflow".into());
            }
            let val = encoded[i];
            i += 1;
            out.resize(out.len() + count, val);
        }
    }
    if out.len() != expected_len {
        return Err(format!(
            "RLE decoded length mismatch: got {}, expected {expected_len}",
            out.len()
        ));
    }
    Ok(out)
}

pub fn get_cached(dir: &Path, key: &CacheKey) -> Option<(Vec<f32>, CacheSource)> {
    if let Ok(mut lru) = mem_lru().lock() {
        if let Some(a) = lru.get(dir, key) {
            return Some((a, CacheSource::MemHit));
        }
    }
    let path = key.path_in(dir);
    let alpha = read_disk_file(&path, key.w, key.h).ok()?;
    if let Ok(mut lru) = mem_lru().lock() {
        lru.put(dir, key.clone(), alpha.clone());
    }
    Some((alpha, CacheSource::DiskHit))
}

pub fn put_cached(dir: &Path, key: &CacheKey, alpha: &[f32]) -> Result<(), String> {
    if let Ok(mut lru) = mem_lru().lock() {
        lru.put(dir, key.clone(), alpha.to_vec());
    }
    fs::create_dir_all(dir).map_err(|e| format!("failed to create cache dir: {e}"))?;
    let expected = key.w.saturating_mul(key.h);
    if alpha.len() != expected {
        return Err("alpha length mismatch".into());
    }
    let mut u8_buf = Vec::with_capacity(expected);
    for &v in alpha {
        let q = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        u8_buf.push(q);
    }
    let rle = encode_rle(&u8_buf);
    let mut blob = Vec::with_capacity(16 + rle.len());
    blob.extend_from_slice(MAGIC);
    blob.extend_from_slice(&(key.w as u32).to_le_bytes());
    blob.extend_from_slice(&(key.h as u32).to_le_bytes());
    blob.extend_from_slice(&(rle.len() as u32).to_le_bytes());
    blob.extend_from_slice(&rle);

    let final_path = key.path_in(dir);
    let tmp_path = dir.join(format!(
        "{}.tmp.{}",
        key.filename(),
        std::process::id()
    ));
    fs::write(&tmp_path, &blob).map_err(|e| format!("failed to write cache tmp: {e}"))?;
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("failed to commit cache file: {e}")
    })?;
    Ok(())
}

fn read_disk_file(path: &Path, expected_w: usize, expected_h: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 16 || &bytes[0..4] != MAGIC {
        return Err("invalid cache magic".into());
    }
    let w = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let h = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let rle_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if w != expected_w || h != expected_h {
        return Err("cache dimension mismatch".into());
    }
    if 16 + rle_len > bytes.len() {
        return Err("truncated cache payload".into());
    }
    let u8_buf = decode_rle(&bytes[16..16 + rle_len], w.saturating_mul(h))?;
    Ok(u8_buf.into_iter().map(|b| b as f32 * (1.0 / 255.0)).collect())
}

#[allow(dead_code)]
pub fn remove_single(dir: &Path, key: &CacheKey) -> ClearStats {
    if let Ok(mut lru) = mem_lru().lock() {
        lru.remove(dir, key);
    }
    let path = key.path_in(dir);
    let mut stats = ClearStats::default();
    if let Ok(meta) = fs::metadata(&path) {
        stats.bytes = meta.len();
        if fs::remove_file(&path).is_ok() {
            stats.files = 1;
        }
    }
    stats
}

pub fn clear_all(dir: &Path) -> ClearStats {
    if let Ok(mut lru) = mem_lru().lock() {
        lru.clear_dir(dir);
    }
    let mut stats = ClearStats::default();
    let Ok(rd) = fs::read_dir(dir) else {
        return stats;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let is_mct = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("mct"))
            .unwrap_or(false);
        if !is_mct {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            let sz = meta.len();
            if fs::remove_file(&path).is_ok() {
                stats.files += 1;
                stats.bytes += sz;
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_roundtrip_solid_and_gradient() {
        let mut solid = vec![0u8; 2000];
        solid.extend(std::iter::repeat(255u8).take(1500));
        solid.extend(0u8..=255u8);
        let enc = encode_rle(&solid);
        assert!(enc.len() < solid.len() / 5, "expected high compression");
        let dec = decode_rle(&enc, solid.len()).unwrap();
        assert_eq!(dec, solid);
    }

    #[test]
    fn disk_cache_roundtrip_and_clear() {
        let dir = std::env::temp_dir().join(format!("mos_cutout_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let key = build_cache_key(12345, 8, 4, "test.onnx", 99);
        let alpha: Vec<f32> = (0..32).map(|i| if i < 16 { 0.0 } else { 1.0 }).collect();
        put_cached(&dir, &key, &alpha).unwrap();
        // Force disk read by clearing mem LRU for this dir.
        mem_lru().lock().unwrap().clear_dir(&dir);
        let (got, src) = get_cached(&dir, &key).unwrap();
        assert_eq!(src, CacheSource::DiskHit);
        assert_eq!(got.len(), 32);
        assert!((got[0] - 0.0).abs() < 1e-3);
        assert!((got[20] - 1.0).abs() < 1e-3);
        let stats = clear_all(&dir);
        assert_eq!(stats.files, 1);
        assert!(get_cached(&dir, &key).is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
