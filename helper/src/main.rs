// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! effectcraft-helper-mos-cutout: EffectCraft external effect helper providing
//! `mos_抠像` / `mos_cutout` (`mos.cutout`) — AI semantic cutout for solid/simple
//! backgrounds with permanent RLE disk cache, one-click full pre-inference via
//! API 2 `input_at`, manual cache release, real-time edge refinement, and despill.

mod cache;
mod engine;
mod lang;
mod manifest;
mod onnx_cutout;

use cache::CacheSource;
use engine::{CacheMode, Params, PrecacheProgress};
use manifest::{EFFECT_ID, HELPER_VERSION};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAGIC: &str = "@ec-helper ";
const PROTOCOL_VERSION: u32 = 1;
const MAX_NESTING_DEPTH: u32 = 16;
const MAX_IMAGE_PIXELS: u64 = 1u64 << 28;
const MAX_PRECACHE_FRAMES: usize = 1200;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
struct ImageRef {
    offset: u64,
    width: u32,
    height: u32,
    #[serde(default)]
    origin: [f64; 2],
    #[serde(default = "one")]
    scale: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
#[allow(dead_code)]
enum Req {
    Hello {
        version: u32,
        frames: String,
    },
    Describe,
    Load {
        path: String,
    },
    Padding {
        effect: String,
        instance: u64,
        time: f64,
        scale: f64,
        layer_size: [f64; 2],
        flat: Vec<f64>,
        #[serde(default)]
        texts: Vec<String>,
    },
    Render {
        effect: String,
        instance: u64,
        time: f64,
        frame: ImageRef,
        layer_size: [f64; 2],
        flat: Vec<f64>,
        #[serde(default)]
        texts: Vec<String>,
        #[serde(default)]
        frame_rate: f64,
        #[serde(default)]
        frame_range: Option<(f64, f64)>,
    },
    Image {
        image: Option<ImageRef>,
    },
    Params {
        #[serde(default)]
        values: Option<(Vec<f64>, Vec<String>)>,
    },
    Destroy {
        instance: u64,
    },
    UiDraw {
        #[allow(dead_code)]
        effect: String,
        #[allow(dead_code)]
        param_id: String,
        #[allow(dead_code)]
        time: f64,
        size: [f32; 2],
        #[allow(dead_code)]
        state: String,
        flat: Vec<f64>,
        #[serde(default)]
        texts: Vec<String>,
    },
    UiPixels {
        #[allow(dead_code)]
        effect: String,
    },
    UiEvent {
        #[allow(dead_code)]
        effect: String,
        #[allow(dead_code)]
        param_id: String,
        #[allow(dead_code)]
        time: f64,
        #[allow(dead_code)]
        state: String,
        event: serde_json::Value,
        flat: Vec<f64>,
        #[serde(default)]
        texts: Vec<String>,
    },
    Ping,
    Shutdown,
}

struct RenderArgs {
    instance: u64,
    time: f64,
    frame: ImageRef,
    flat: Vec<f64>,
    texts: Vec<String>,
    frame_rate: f64,
    frame_range: Option<(f64, f64)>,
}

struct Host {
    out: Arc<Mutex<std::io::Stdout>>,
    rx: Receiver<Result<Req, String>>,
    frames: Option<File>,
    depth: u32,
    active_instances: Vec<u64>,
    last_trigger: std::collections::HashMap<u64, String>,
    trigger_seq: u64,
    shutting_down: bool,
}

fn log_line(msg: &str) {
    let _ = writeln!(std::io::stderr(), "[mos_cutout] {msg}");
}

fn input_timeout() -> Duration {
    Duration::from_secs(30)
}

fn safe_fps(fps: f64) -> f64 {
    if fps.is_finite() && fps > 0.1 && fps < 1000.0 {
        fps
    } else {
        30.0
    }
}

fn compute_matte(
    pixels: &[f32],
    w: usize,
    h: usize,
    params: &Params,
    cache_dir: &Path,
    model_id: &str,
    model_size: u64,
) -> (Vec<f32>, CacheSource) {
    let fhash = cache::frame_content_hash(pixels, w, h);
    let key = cache::build_cache_key(fhash, w, h, model_id, model_size);

    // Clear cache when the manual release toggle is turned on.
    if params.clear_cache {
        let stats = cache::clear_all(cache_dir);
        log_line(&format!(
            "manual cache release: removed {} files ({} bytes) from {}",
            stats.files,
            stats.bytes,
            cache_dir.display()
        ));
        return (vec![1.0f32; w.saturating_mul(h)], CacheSource::Cleared);
    }

    if let Some((cached, src)) = cache::get_cached(cache_dir, &key) {
        return (cached, src);
    }

    match onnx_cutout::infer_onnx(pixels, w, h, params.model_preset, &params.model_path) {
        Ok(alpha) => {
            if let Err(e) = cache::put_cached(cache_dir, &key, &alpha) {
                log_line(&format!("warning: failed to persist cache: {e}"));
            }
            (alpha, CacheSource::Fresh)
        }
        Err(err) => {
            log_line(&format!("ONNX unavailable ({err}), using solid-color fallback"));
            let fb = onnx_cutout::fallback_solid_matte(pixels, w, h);
            (fb, CacheSource::Fallback)
        }
    }
}

fn precache_times(args: &RenderArgs, radius: usize) -> Vec<f64> {
    let fps = safe_fps(args.frame_rate);
    let dt = 1.0 / fps;
    let (start_t, end_t) = match args.frame_range {
        Some((s, e)) if s.is_finite() && e.is_finite() && e > s => (s, e),
        _ => {
            let span = radius as f64 * dt;
            ((args.time - span).max(0.0), args.time + span)
        }
    };
    let mut times = Vec::new();
    let mut t = start_t;
    while t <= end_t + dt * 0.25 && times.len() < MAX_PRECACHE_FRAMES {
        if (t - args.time).abs() > dt * 0.25 {
            times.push(t);
        }
        t += dt;
    }
    times
}

fn main() {
    let stdin = std::io::stdin();
    let stdout = Arc::new(Mutex::new(std::io::stdout()));
    let (tx, rx) = mpsc::channel::<Result<Req, String>>();

    std::thread::spawn(move || {
        let reader = BufReader::new(stdin.lock());
        for line in reader.lines() {
            match line {
                Ok(s) => {
                    if s.trim().is_empty() {
                        continue;
                    }
                    let parsed = serde_json::from_str::<Req>(&s)
                        .map_err(|e| format!("bad JSON request: {e}"));
                    if tx.send(parsed).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("stdin error: {e}")));
                    break;
                }
            }
        }
    });

    let mut host = Host {
        out: stdout,
        rx,
        frames: None,
        depth: 0,
        active_instances: Vec::new(),
        last_trigger: std::collections::HashMap::new(),
        trigger_seq: 0,
        shutting_down: false,
    };

    while !host.shutting_down {
        let req = match host.rx.recv() {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                log_line(&e);
                break;
            }
            Err(_) => break,
        };
        match req {
            Req::Hello { version, frames } => {
                if version != PROTOCOL_VERSION {
                    host.send(json!({
                        "op": "error",
                        "message": format!("unsupported protocol version {version}")
                    }));
                    continue;
                }
                match OpenOptions::new().read(true).write(true).open(&frames) {
                    Ok(f) => {
                        host.frames = Some(f);
                        host.send(json!({
                            "op": "hello",
                            "version": PROTOCOL_VERSION,
                            "name": lang::effect_name(),
                            "helper_version": HELPER_VERSION,
                            "loads": []
                        }));
                    }
                    Err(e) => {
                        host.send(json!({
                            "op": "error",
                            "message": format!("failed to open frames file: {e}")
                        }));
                    }
                }
            }
            Req::Describe => {
                let mut m = manifest::manifest();
                lang::localize_manifest(&mut m);
                host.send(json!({
                    "op": "effects",
                    "effects": [{"manifest": m, "padding": true, "custom_ui": true}],
                    "errors": []
                }));
            }
            Req::Load { .. } => {
                host.send(json!({
                    "op": "effects",
                    "effects": [],
                    "errors": ["this helper does not load files"]
                }));
            }
            Req::Padding { flat, scale, .. } => {
                host.send(json!({
                    "op": "padding",
                    "pixels": manifest::padding_from_flat(&flat, scale),
                }));
            }
            Req::Render {
                effect,
                instance,
                time,
                frame,
                flat,
                texts,
                frame_rate,
                frame_range,
                ..
            } => {
                if effect != EFFECT_ID {
                    host.send(json!({
                        "op": "error",
                        "message": format!("unknown effect `{effect}`"),
                    }));
                    continue;
                }
                let args = RenderArgs {
                    instance,
                    time,
                    frame,
                    flat,
                    texts,
                    frame_rate,
                    frame_range,
                };
                match host.render_frame(&args) {
                    Ok(()) => {
                        if host.shutting_down {
                            break;
                        }
                        host.send(json!({"op": "done"}));
                    }
                    Err(e) => {
                        log_line(&format!("render error: {e}"));
                        host.send(json!({"op": "error", "message": e}));
                    }
                }
            }
            Req::Image { .. } | Req::Params { .. } => {
                log_line("unexpected image/params reply outside wait loop");
            }
            Req::UiDraw { size, flat, texts, .. } => {
                let ops = build_cache_bar_ops(size, &flat, &texts);
                host.send(json!({"op": "ui_draw", "ops": ops}));
            }
            Req::UiPixels { .. } => {
                host.send(json!({"op": "ui_pixels", "rgba": serde_json::Value::Null}));
            }
            Req::UiEvent { event, flat, texts, .. } => {
                let resp = host.handle_cache_bar_event(&event, &flat, &texts);
                host.send(json!({"op": "ui_event", "response": resp}));
            }
            Req::Destroy { instance } => {
                host.last_trigger.remove(&instance);
            }
            Req::Ping => host.send(json!({"op": "pong"})),
            Req::Shutdown => break,
        }
    }
}

impl Host {
    fn send(&self, v: serde_json::Value) {
        if let Ok(mut out) = self.out.lock() {
            let _ = writeln!(out, "{MAGIC}{v}");
            let _ = out.flush();
        }
    }

    fn validate_image_ref(r: &ImageRef) -> Result<(usize, usize, usize), String> {
        let pixels = (r.width as u64)
            .checked_mul(r.height as u64)
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if pixels > MAX_IMAGE_PIXELS {
            return Err(format!("image too large: {}x{}", r.width, r.height));
        }
        let n_floats = (pixels as usize)
            .checked_mul(4)
            .ok_or_else(|| "image byte size overflow".to_string())?;
        Ok((r.width as usize, r.height as usize, n_floats))
    }

    fn read_image(&mut self, r: &ImageRef) -> Result<Vec<f32>, String> {
        let (_, _, n) = Self::validate_image_ref(r)?;
        let mut out = vec![0.0f32; n];
        if n == 0 {
            return Ok(out);
        }
        let file = self.frames.as_mut().ok_or("no frame exchange file")?;
        file.seek(SeekFrom::Start(r.offset))
            .map_err(|e| e.to_string())?;
        #[cfg(target_endian = "little")]
        {
            let byte_slice =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
            file.read_exact(byte_slice).map_err(|e| e.to_string())?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp = vec![0u8; n * 4];
            file.read_exact(&mut tmp).map_err(|e| e.to_string())?;
            for (dst, chunk) in out.iter_mut().zip(tmp.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(out)
    }

    fn write_image(&mut self, r: &ImageRef, px: &[f32]) -> Result<(), String> {
        let (_, _, n) = Self::validate_image_ref(r)?;
        if px.len() < n {
            return Err("write_image buffer smaller than image ref".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        let file = self.frames.as_mut().ok_or("no frame exchange file")?;
        file.seek(SeekFrom::Start(r.offset))
            .map_err(|e| e.to_string())?;
        #[cfg(target_endian = "little")]
        {
            let byte_slice =
                unsafe { std::slice::from_raw_parts(px.as_ptr() as *const u8, n * 4) };
            file.write_all(byte_slice).map_err(|e| e.to_string())?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp = vec![0u8; n * 4];
            for (dst, &v) in tmp.chunks_exact_mut(4).zip(px[..n].iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            file.write_all(&tmp).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn render_frame(&mut self, args: &RenderArgs) -> Result<(), String> {
        if self.depth >= MAX_NESTING_DEPTH
            || (self.depth >= 1 && self.active_instances.contains(&args.instance))
        {
            return Ok(());
        }
        self.depth += 1;
        self.active_instances.push(args.instance);
        let res = self.render_inner(args);
        self.active_instances.pop();
        self.depth -= 1;
        res
    }

    fn render_inner(&mut self, args: &RenderArgs) -> Result<(), String> {
        let started = Instant::now();
        let (w, h, _) = Self::validate_image_ref(&args.frame)?;
        let params = manifest::parse_params(&args.flat, &args.texts);
        let cache_dir = match params.cache_mode {
            CacheMode::AutoCache => cache::resolve_cache_dir(""),
            CacheMode::CustomPermanent => cache::resolve_cache_dir(&params.cache_dir),
        };
        let (model_id, model_size) =
            onnx_cutout::model_identity(params.model_preset, &params.model_path);

        let src_px = self.read_image(&args.frame)?;

        // Compute current frame first.
        let (matte, src) = compute_matte(&src_px, w, h, &params, &cache_dir, &model_id, model_size);

fn write_progress_json(cache_dir: &Path, pg: &PrecacheProgress, active: bool) {
    let _ = std::fs::create_dir_all(cache_dir);
    let pct = if pg.total > 0 {
        (pg.done as f64 / pg.total as f64 * 100.0).clamp(0.0, 100.0)
    } else {
        100.0
    };
    let status = json!({
        "active": active,
        "done": pg.done,
        "total": pg.total,
        "percent": (pct * 10.0).round() / 10.0,
        "cached_hits": pg.hits,
        "newly_inferred": pg.inferred,
    });
    let path = cache_dir.join("precache_status.json");
    let _ = std::fs::write(path, status.to_string());
}

        // One-shot trigger from clicking the top "开始演算" button in `cache_bar`.
        let trig_val = args
            .texts
            .get(manifest::TXT_PRECACHE_TRIGGER)
            .cloned()
            .unwrap_or_default();
        let should_precache = !trig_val.trim().is_empty()
            && self.last_trigger.get(&args.instance).map(String::as_str) != Some(trig_val.as_str());
        let mut progress_opt: Option<PrecacheProgress> = None;
        if should_precache && self.depth == 1 {
            self.last_trigger.insert(args.instance, trig_val);
            let times = precache_times(args, params.precache_radius);
            let total = times.len() + 1; // include current frame
            let mut pg = PrecacheProgress {
                done: 1,
                total,
                hits: usize::from(matches!(src, CacheSource::MemHit | CacheSource::DiskHit)),
                inferred: usize::from(src == CacheSource::Fresh),
            };
            write_progress_json(&cache_dir, &pg, true);
            self.send(json!({
                "op": "progress",
                "instance": args.instance,
                "done": pg.done,
                "total": pg.total,
                "message": format!("AI 预缓存中 ({}/{})", pg.done, pg.total)
            }));
            log_line(&format!(
                "precache started: {total} frames around t={:.3} -> {}",
                args.time,
                cache_dir.display()
            ));
            for req_t in times {
                if self.shutting_down {
                    break;
                }
                if let Some((nb_px, nw, nh)) = self.ask_input_at(req_t) {
                    let (_, nsrc) =
                        compute_matte(&nb_px, nw, nh, &params, &cache_dir, &model_id, model_size);
                    match nsrc {
                        CacheSource::MemHit | CacheSource::DiskHit => pg.hits += 1,
                        CacheSource::Fresh => pg.inferred += 1,
                        _ => {}
                    }
                }
                pg.done += 1;
                write_progress_json(&cache_dir, &pg, pg.done < pg.total);
                self.send(json!({
                    "op": "progress",
                    "instance": args.instance,
                    "done": pg.done,
                    "total": pg.total,
                    "message": format!("AI 预缓存中 ({}/{} · 命中 {} / 新算 {})", pg.done, pg.total, pg.hits, pg.inferred)
                }));
            }
            write_progress_json(&cache_dir, &pg, false);
            log_line(&format!(
                "precache finished: {}/{} (hits={}, newly_inferred={})",
                pg.done, pg.total, pg.hits, pg.inferred
            ));
            progress_opt = Some(pg);
        }

        // Keep image clean now that EffectCraft supports native `op: "progress"` notifications.
        let _ = progress_opt;
        let out_px = engine::compose(&src_px, &matte, w, h, &params, src, None);
        self.write_image(&args.frame, &out_px)?;
        log_line(&format!(
            "render {}x{} model={} cache={:?} in {} ms",
            w,
            h,
            model_id,
            src,
            started.elapsed().as_millis()
        ));
        Ok(())
    }

    fn ask_input_at(&mut self, time: f64) -> Option<(Vec<f32>, usize, usize)> {
        let mut deadline = Instant::now() + input_timeout();
        self.send(json!({"op": "input_at", "time": time}));

        loop {
            let now = Instant::now();
            let left = deadline.checked_duration_since(now)?;
            let msg = match self.rx.recv_timeout(left) {
                Ok(Ok(m)) => m,
                Ok(Err(e)) => {
                    log_line(&format!("input_at error: {e}"));
                    self.shutting_down = true;
                    return None;
                }
                Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => {
                    return None;
                }
            };
            match msg {
                Req::Image { image } => {
                    let r = image?;
                    let (w, h, _) = Self::validate_image_ref(&r).ok()?;
                    let px = self.read_image(&r).ok()?;
                    return Some((px, w, h));
                }
                Req::Ping => {
                    self.send(json!({"op": "pong"}));
                }
                Req::Padding { flat, scale, .. } => {
                    self.send(json!({
                        "op": "padding",
                        "pixels": manifest::padding_from_flat(&flat, scale),
                    }));
                }
                Req::Render {
                    effect,
                    instance,
                    time: rt,
                    frame,
                    flat,
                    texts,
                    frame_rate,
                    frame_range,
                    ..
                } => {
                    if effect == EFFECT_ID {
                        let nested = RenderArgs {
                            instance,
                            time: rt,
                            frame,
                            flat,
                            texts,
                            frame_rate,
                            frame_range,
                        };
                        let _ = self.render_frame(&nested);
                    }
                    self.send(json!({"op": "done"}));
                    deadline = Instant::now() + input_timeout();
                }
                Req::Shutdown => {
                    self.shutting_down = true;
                    return None;
                }
                _ => {}
            }
        }
    }
}

fn count_mct_files(dir: &Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("mct"))
                .unwrap_or(false)
        })
        .count()
}

fn read_progress_summary(dir: &Path) -> (f32, String, bool) {
    let status_path = dir.join("precache_status.json");
    if let Ok(txt) = std::fs::read_to_string(&status_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            let active = v.get("active").and_then(|x| x.as_bool()).unwrap_or(false);
            let done = v.get("done").and_then(|x| x.as_u64()).unwrap_or(0);
            let total = v.get("total").and_then(|x| x.as_u64()).unwrap_or(0);
            let pct = if total > 0 {
                (done as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let label = if active && total > 0 {
                format!("演算中 {done}/{total} ({:.0}%)", pct * 100.0)
            } else if total > 0 && done >= total {
                let n = count_mct_files(dir);
                format!("已完成 · 永久缓存 {n} 帧 (100%)")
            } else {
                let n = count_mct_files(dir);
                format!("已缓存 {n} 帧")
            };
            return (pct, label, active);
        }
    }
    let n = count_mct_files(dir);
    let label = if n > 0 {
        format!("已缓存 {n} 帧 · 点「开始演算」补全")
    } else {
        "未缓存 · 点「开始演算」建立永久缓存".to_string()
    };
    (0.0, label, false)
}

fn build_cache_bar_ops(size: [f32; 2], flat: &[f64], texts: &[String]) -> Vec<serde_json::Value> {
    let w = size[0].max(160.0);
    let h = size[1].max(56.0);
    let params = manifest::parse_params(flat, texts);
    let cache_dir = match params.cache_mode {
        CacheMode::AutoCache => cache::resolve_cache_dir(""),
        CacheMode::CustomPermanent => cache::resolve_cache_dir(&params.cache_dir),
    };
    let (frac, label, active) = read_progress_summary(&cache_dir);

    let pad = 2.0f32;
    let gap = 6.0f32;
    let btn_h = 26.0f32;
    let split = ((w - pad * 2.0 - gap) * 0.62).max(96.0);
    let start_x0 = pad;
    let start_x1 = pad + split;
    let clear_x0 = start_x1 + gap;
    let clear_x1 = w - pad;

    let bar_y0 = btn_h + 9.0;
    let bar_y1 = (h - 3.0).max(bar_y0 + 18.0);
    let bar_w = (w - pad * 2.0).max(10.0);
    let fill_w = (bar_w * frac).clamp(0.0, bar_w);

    let start_fill = if active {
        [0.16, 0.44, 0.72, 1.0]
    } else {
        [0.18, 0.52, 0.92, 1.0]
    };
    let fill_col = if active {
        [0.20, 0.70, 0.98, 1.0]
    } else if frac >= 0.999 {
        [0.16, 0.78, 0.46, 1.0]
    } else {
        [0.22, 0.56, 0.86, 1.0]
    };

    let mut ops = vec![
        // Start Pre-cache button
        json!({
            "kind": "rect",
            "min": [start_x0, pad],
            "max": [start_x1, pad + btn_h],
            "fill": start_fill,
            "stroke": [0.35, 0.68, 1.0, 0.7],
            "stroke_width": 1.0,
            "rounding": 5.0
        }),
        json!({
            "kind": "text",
            "at": [(start_x0 + start_x1) * 0.5, pad + btn_h * 0.5],
            "text": if active { "演算中..." } else { "▶ 开始演算（永久缓存）" },
            "size": 12.0,
            "color": [1.0, 1.0, 1.0, 1.0],
            "align": "center"
        }),
        // Clear Cache button
        json!({
            "kind": "rect",
            "min": [clear_x0, pad],
            "max": [clear_x1, pad + btn_h],
            "fill": [0.24, 0.16, 0.18, 1.0],
            "stroke": [0.68, 0.32, 0.36, 0.75],
            "stroke_width": 1.0,
            "rounding": 5.0
        }),
        json!({
            "kind": "text",
            "at": [(clear_x0 + clear_x1) * 0.5, pad + btn_h * 0.5],
            "text": "释放缓存",
            "size": 12.0,
            "color": [0.98, 0.82, 0.84, 1.0],
            "align": "center"
        }),
        // Progress bar track
        json!({
            "kind": "rect",
            "min": [pad, bar_y0],
            "max": [w - pad, bar_y1],
            "fill": [0.10, 0.11, 0.13, 1.0],
            "stroke": [0.26, 0.28, 0.32, 0.9],
            "stroke_width": 1.0,
            "rounding": 4.0
        }),
    ];

    if fill_w > 1.5 {
        ops.push(json!({
            "kind": "rect",
            "min": [pad, bar_y0],
            "max": [pad + fill_w, bar_y1],
            "fill": fill_col,
            "rounding": 4.0
        }));
    }

    ops.push(json!({
        "kind": "text",
        "at": [w * 0.5, (bar_y0 + bar_y1) * 0.5],
        "text": label,
        "size": 11.0,
        "color": [0.94, 0.96, 0.98, 1.0],
        "align": "center"
    }));
    ops
}

impl Host {
    fn handle_cache_bar_event(
        &mut self,
        event: &serde_json::Value,
        flat: &[f64],
        texts: &[String],
    ) -> serde_json::Value {
        let kind = event.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        let x = event.get("x").and_then(|v| v.as_f64()).unwrap_or(-1.0) as f32;
        let y = event.get("y").and_then(|v| v.as_f64()).unwrap_or(-1.0) as f32;
        let w = event.get("width").and_then(|v| v.as_f64()).unwrap_or(280.0).max(160.0) as f32;
        let pad = 2.0f32;
        let gap = 6.0f32;
        let btn_h = 26.0f32;
        let split = ((w - pad * 2.0 - gap) * 0.62).max(96.0);
        let in_buttons = y >= pad && y <= pad + btn_h;
        let in_start = in_buttons && x >= pad && x <= pad + split;
        let in_clear = in_buttons && x >= pad + split + gap && x <= w - pad;

        if kind == "hover" {
            let cursor = if in_start || in_clear {
                "pointer"
            } else {
                "default"
            };
            return json!({"cursor": cursor, "repaint": false});
        }

        if kind != "down" {
            return json!({"repaint": false});
        }

        if in_start {
            self.trigger_seq = self.trigger_seq.wrapping_add(1);
            let nonce = format!("run-{}", self.trigger_seq);
            return json!({
                "setParams": [
                    {"id": "cache_mode", "value": 1},
                    {"id": "precache_trigger", "value": nonce}
                ],
                "cursor": "pointer",
                "repaint": true
            });
        }

        if in_clear {
            let params = manifest::parse_params(flat, texts);
            let cache_dir = match params.cache_mode {
                CacheMode::AutoCache => cache::resolve_cache_dir(""),
                CacheMode::CustomPermanent => cache::resolve_cache_dir(&params.cache_dir),
            };
            let stats = cache::clear_all(&cache_dir);
            let _ = std::fs::remove_file(cache_dir.join("precache_status.json"));
            log_line(&format!(
                "button clear cache: removed {} files ({} bytes) from {}",
                stats.files,
                stats.bytes,
                cache_dir.display()
            ));
            return json!({
                "setParams": [
                    {"id": "precache_trigger", "value": ""}
                ],
                "cursor": "pointer",
                "repaint": true
            });
        }

        json!({"repaint": false})
    }
}
