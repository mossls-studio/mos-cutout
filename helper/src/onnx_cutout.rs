// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Persistent `MCT1` ONNX matting worker client, model discovery, and zero-dependency
//! solid-background fallback for `mos.cutout`.

use crate::engine::ModelPreset;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 4] = b"MCT1";
const WORKER_FILENAME: &str = "mos_cutout_worker.py";

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn worker_slot() -> &'static Mutex<Option<Worker>> {
    static W: OnceLock<Mutex<Option<Worker>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(None))
}

fn model_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.join("models"));
            if let Some(parent) = dir.parent() {
                dirs.push(parent.join("models"));
            }
        }
    }
    if let Ok(state) = std::env::var("EFFECTCRAFT_HELPER_STATE_DIR") {
        if !state.trim().is_empty() {
            dirs.push(PathBuf::from(state.trim()).join("models"));
        }
    }
    dirs.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_抠像/models",
    ));
    dirs.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/EffectCraftData/models",
    ));
    dirs.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/models/rembg/models/u2netp",
    ));
    dirs.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/models/rembg/models/isnet-anime",
    ));
    dirs.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/models/rembg/models/birefnet-general-lite",
    ));
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(PathBuf::from(home).join(".u2net"));
    }
    dirs
}

fn candidate_filenames(preset: ModelPreset) -> &'static [&'static str] {
    match preset {
        ModelPreset::Auto => &[
            "birefnet-general-lite.onnx",
            "birefnet_lite.onnx",
            "birefnet-general.onnx",
            "BiRefNet-general-epoch_244.onnx",
            "isnet-anime.onnx",
            "isnet-general-use.onnx",
            "rmbg-2.0.onnx",
            "modnet.onnx",
            "u2net.onnx",
            "u2netp.onnx",
        ],
        ModelPreset::BiRefNetLite => &[
            "birefnet-general-lite.onnx",
            "birefnet_lite.onnx",
            "birefnet-general.onnx",
            "isnet-anime.onnx",
            "u2netp.onnx",
        ],
        ModelPreset::IsNetAnime => &[
            "isnet-anime.onnx",
            "isnet-general-use.onnx",
            "birefnet-general-lite.onnx",
            "u2netp.onnx",
        ],
        ModelPreset::U2Netp => &["u2netp.onnx", "u2net.onnx"],
        ModelPreset::Custom => &[],
    }
}

pub fn resolve_model_path(preset: ModelPreset, explicit_path: &str) -> Option<PathBuf> {
    let trimmed = explicit_path.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(env_model) = std::env::var("MOS_CUTOUT_MODEL") {
        let p = PathBuf::from(env_model.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let names = candidate_filenames(preset);
    let dirs = model_search_dirs();
    for name in names {
        for dir in &dirs {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub fn model_identity(preset: ModelPreset, explicit_path: &str) -> (String, u64) {
    if let Some(p) = resolve_model_path(preset, explicit_path) {
        let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown.onnx")
            .to_owned();
        (name, size)
    } else {
        ("builtin-fallback".to_owned(), 0)
    }
}

fn resolve_worker_script(model_path: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_w) = std::env::var("MOS_CUTOUT_WORKER") {
        if !env_w.trim().is_empty() {
            candidates.push(PathBuf::from(env_w.trim()));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(WORKER_FILENAME));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("tools").join(WORKER_FILENAME));
            }
        }
    }
    if let Some(parent) = model_path.parent().and_then(|p| p.parent()) {
        candidates.push(parent.join("tools").join(WORKER_FILENAME));
    }
    candidates.push(
        PathBuf::from("/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_抠像/tools")
            .join(WORKER_FILENAME),
    );
    candidates.into_iter().find(|p| p.is_file())
}

fn resolve_python() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_py) = std::env::var("MOS_CUTOUT_PYTHON") {
        if !env_py.trim().is_empty() {
            candidates.push(PathBuf::from(env_py.trim()));
        }
    }
    // Prefer UVR venv which ships onnxruntime 1.32.0 with CUDAExecutionProvider.
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/Ultimate Vocal Remover/.venv/bin/python",
    ));
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/py-env/bin/python",
    ));
    candidates.push(PathBuf::from("/usr/bin/python3"));
    candidates.into_iter().find(|p| p.is_file())
}

fn spawn_worker(model_path: &Path) -> Result<Worker, String> {
    let script = resolve_worker_script(model_path)
        .ok_or_else(|| format!("missing {WORKER_FILENAME}"))?;
    let py = resolve_python().ok_or_else(|| "no python runtime found".to_owned())?;
    let mut child = Command::new(py)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn cutout worker: {e}"))?;
    let stdin = child.stdin.take().ok_or("cutout worker stdin unavailable")?;
    let stdout = child.stdout.take().ok_or("cutout worker stdout unavailable")?;
    Ok(Worker {
        child,
        stdin,
        stdout,
    })
}

fn rgba_f32_to_rgb_u8(pixels: &[f32], w: usize, h: usize) -> Vec<u8> {
    let n = w.saturating_mul(h);
    let mut rgb = vec![0u8; n * 3];
    for i in 0..n {
        let o = i * 4;
        let a = pixels.get(o + 3).copied().unwrap_or(0.0);
        let d = i * 3;
        if a.is_finite() && a > 1e-4 {
            let inv = 1.0 / a.min(1.0);
            rgb[d] = ((pixels[o] * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[d + 1] = ((pixels[o + 1] * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[d + 2] = ((pixels[o + 2] * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    rgb
}

fn upsample_alpha_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let a00 = src[y0 * sw + x0];
            let a10 = src[y0 * sw + x1];
            let a01 = src[y1 * sw + x0];
            let a11 = src[y1 * sw + x1];
            let top = a00 + (a10 - a00) * wx;
            let bot = a01 + (a11 - a01) * wx;
            dst[y * dw + x] = (top + (bot - top) * wy).clamp(0.0, 1.0);
        }
    }
    dst
}

fn send_request(
    worker: &mut Worker,
    model_path: &Path,
    rgb_u8: &[u8],
    w: usize,
    h: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let path_str = model_path.to_string_lossy();
    let path_bytes = path_str.as_bytes();
    let mut hdr = [0u8; 16];
    hdr[0..4].copy_from_slice(MAGIC);
    hdr[4..8].copy_from_slice(&(w as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(h as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(path_bytes.len() as u32).to_le_bytes());

    worker
        .stdin
        .write_all(&hdr)
        .and_then(|_| worker.stdin.write_all(path_bytes))
        .and_then(|_| worker.stdin.write_all(rgb_u8))
        .and_then(|_| worker.stdin.flush())
        .map_err(|e| format!("worker write error: {e}"))?;

    let mut rhdr = [0u8; 12];
    worker
        .stdout
        .read_exact(&mut rhdr)
        .map_err(|e| format!("worker read header error: {e}"))?;
    let status = u32::from_le_bytes([rhdr[0], rhdr[1], rhdr[2], rhdr[3]]);
    let ow = u32::from_le_bytes([rhdr[4], rhdr[5], rhdr[6], rhdr[7]]) as usize;
    let oh = u32::from_le_bytes([rhdr[8], rhdr[9], rhdr[10], rhdr[11]]) as usize;
    if status != 0 {
        let mut msg_buf = vec![0u8; ow.min(4096)];
        let _ = worker.stdout.read_exact(&mut msg_buf);
        let msg = String::from_utf8_lossy(&msg_buf);
        return Err(format!("worker error: {msg}"));
    }
    let count = ow.saturating_mul(oh);
    let mut raw = vec![0u8; count * 4];
    worker
        .stdout
        .read_exact(&mut raw)
        .map_err(|e| format!("worker read payload error: {e}"))?;
    let mut alpha = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        alpha.push(if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 });
    }
    Ok((alpha, ow, oh))
}

/// Run ONNX semantic cutout inference. Returns full-resolution alpha `[0,1]`.
pub fn infer_onnx(
    pixels: &[f32],
    w: usize,
    h: usize,
    preset: ModelPreset,
    explicit_path: &str,
) -> Result<Vec<f32>, String> {
    let model = resolve_model_path(preset, explicit_path)
        .ok_or_else(|| "no ONNX cutout model found".to_owned())?;
    let rgb = rgba_f32_to_rgb_u8(pixels, w, h);

    // Clamp max transmitted resolution to 1024 on longest side to keep IPC super fast.
    let long = w.max(h).max(1);
    let (iw, ih, send_rgb) = if long > 1024 {
        let scale = 1024.0 / long as f32;
        let tw = ((w as f32 * scale).round() as usize).max(32);
        let th = ((h as f32 * scale).round() as usize).max(32);
        (tw, th, downsample_rgb_u8(&rgb, w, h, tw, th))
    } else {
        (w, h, rgb)
    };

    let mut guard = worker_slot().lock().map_err(|_| "worker lock poisoned")?;
    if guard.is_none() {
        *guard = Some(spawn_worker(&model)?);
    }

    let res = {
        let worker = guard.as_mut().unwrap();
        send_request(worker, &model, &send_rgb, iw, ih)
    };
    let (alpha_small, ow, oh) = match res {
        Ok(ok) => ok,
        Err(_first_err) => {
            // Restart worker once on crash/EOF.
            *guard = Some(spawn_worker(&model)?);
            let worker = guard.as_mut().unwrap();
            send_request(worker, &model, &send_rgb, iw, ih)?
        }
    };
    Ok(upsample_alpha_bilinear(&alpha_small, ow, oh, w, h))
}

fn downsample_rgb_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sy_scale).floor().clamp(0.0, (sh - 1) as f32) as usize;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sx_scale).floor().clamp(0.0, (sw - 1) as f32) as usize;
            let s = (sy * sw + sx) * 3;
            let d = (y * dw + x) * 3;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
            dst[d + 2] = src[s + 2];
        }
    }
    dst
}

/// Zero-dependency fallback: sample 4 corner colors and produce a soft distance matte.
pub fn fallback_solid_matte(pixels: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 {
        return Vec::new();
    }
    let sample = |x: usize, y: usize| -> [f32; 3] {
        let o = (y * w + x) * 4;
        let a = pixels.get(o + 3).copied().unwrap_or(1.0).max(1e-4);
        [pixels[o] / a, pixels[o + 1] / a, pixels[o + 2] / a]
    };
    let c0 = sample(0, 0);
    let c1 = sample(w.saturating_sub(1), 0);
    let c2 = sample(0, h.saturating_sub(1));
    let c3 = sample(w.saturating_sub(1), h.saturating_sub(1));
    let bg = [
        (c0[0] + c1[0] + c2[0] + c3[0]) * 0.25,
        (c0[1] + c1[1] + c2[1] + c3[1]) * 0.25,
        (c0[2] + c1[2] + c2[2] + c3[2]) * 0.25,
    ];
    let mut matte = vec![0.0f32; n];
    for i in 0..n {
        let o = i * 4;
        let a = pixels.get(o + 3).copied().unwrap_or(0.0);
        if a <= 1e-4 {
            continue;
        }
        let r = pixels[o] / a;
        let g = pixels[o + 1] / a;
        let b = pixels[o + 2] / a;
        let d = ((r - bg[0]).powi(2) + (g - bg[1]).powi(2) + (b - bg[2]).powi(2)).sqrt();
        matte[i] = ((d - 0.08) / 0.18).clamp(0.0, 1.0);
    }
    matte
}
