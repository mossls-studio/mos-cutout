// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure Rust hybrid semantic-boundary cutout engine for `mos.cutout`:
//!   1. AI matte defines **interior** (solid core, never bleeds) vs **exterior** (pure background).
//!   2. Outside region automatically estimates the solid background color (median RGB).
//!   3. ONLY inside the narrow boundary band (eroded/dilated AI contour), performs
//!      solid-background alpha keying + foreground color unmixing + edge despill.
//!
//! Decoupled from protocol JSON so it can be reused directly in future plugin hosts.

use crate::cache::CacheSource;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPreset {
    Auto,
    BiRefNetLite,
    IsNetAnime,
    U2Netp,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    Normal,
    PreCacheAll,
    ReadOnly,
    ClearAll,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DespillMode {
    Auto,
    Off,
    Green,
    Blue,
    CustomColor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    RgbaCutout,
    AlphaMatte,
    SolidBgPreview,
    EdgeOverlay,
    CacheStatus,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub model_preset: ModelPreset,
    pub model_path: String,
    pub cache_mode: CacheMode,
    pub cache_dir: String,
    pub precache_radius: usize,
    pub edge_band: f32,
    pub edge_key_strength: f32,
    pub hole_punch: bool,
    pub hole_threshold: f32,
    pub edge_shift: f32,
    pub edge_feather: f32,
    pub black_clip: f32,
    pub white_clip: f32,
    pub gamma: f32,
    pub invert_matte: bool,
    pub despill_mode: DespillMode,
    pub despill_strength: f32,
    pub bg_color: [f32; 3],
    pub output_mode: OutputMode,
    pub mix: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            model_preset: ModelPreset::Auto,
            model_path: String::new(),
            cache_mode: CacheMode::Normal,
            cache_dir: String::new(),
            precache_radius: 120,
            edge_band: 6.0,
            edge_key_strength: 90.0,
            hole_punch: true,
            hole_threshold: 0.68,
            edge_shift: 0.0,
            edge_feather: 0.5,
            black_clip: 0.03,
            white_clip: 0.97,
            gamma: 1.0,
            invert_matte: false,
            despill_mode: DespillMode::Auto,
            despill_strength: 90.0,
            bg_color: [0.0, 1.0, 0.0],
            output_mode: OutputMode::RgbaCutout,
            mix: 100.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DetectedBg {
    rgb: [f32; 3],
    kind: BgKind,
    strength: f32,
    valid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BgKind {
    Green,
    Blue,
    Generic,
}

fn median(mut vals: Vec<f32>) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vals[vals.len() / 2]
}

/// Sample the AI-confirmed exterior (`ai_matte < 0.05`) to find the actual solid background color.
fn estimate_bg_color(src_pixels: &[f32], ai_matte: &[f32], w: usize, h: usize) -> DetectedBg {
    let n = w.saturating_mul(h);
    let step = (n / 4096).max(1);
    let mut rs = Vec::with_capacity(2048);
    let mut gs = Vec::with_capacity(2048);
    let mut bs = Vec::with_capacity(2048);

    let mut i = 0usize;
    while i < n {
        let a_ai = ai_matte.get(i).copied().unwrap_or(1.0);
        let o = i * 4;
        let sa = src_pixels.get(o + 3).copied().unwrap_or(0.0);
        if a_ai < 0.05 && sa > 0.6 {
            let inv = 1.0 / sa;
            rs.push((src_pixels[o] * inv).clamp(0.0, 1.0));
            gs.push((src_pixels[o + 1] * inv).clamp(0.0, 1.0));
            bs.push((src_pixels[o + 2] * inv).clamp(0.0, 1.0));
        }
        i += step;
    }

    if rs.len() < 16 {
        return DetectedBg {
            rgb: [0.0, 0.0, 0.0],
            kind: BgKind::Generic,
            strength: 0.0,
            valid: false,
        };
    }

    let br = median(rs);
    let bg = median(gs);
    let bb = median(bs);
    let g_excess = bg - br.max(bb);
    let b_excess = bb - br.max(bg);

    if g_excess > 0.18 {
        DetectedBg {
            rgb: [br, bg, bb],
            kind: BgKind::Green,
            strength: g_excess,
            valid: true,
        }
    } else if b_excess > 0.18 {
        DetectedBg {
            rgb: [br, bg, bb],
            kind: BgKind::Blue,
            strength: b_excess,
            valid: true,
        }
    } else {
        DetectedBg {
            rgb: [br, bg, bb],
            kind: BgKind::Generic,
            strength: 0.0,
            valid: true,
        }
    }
}

/// Apply clip, gamma, inversion, morphological edge shift, and feather to raw matte.
pub fn refine_matte(raw: &[f32], w: usize, h: usize, p: &Params) -> Vec<f32> {
    let n = w.saturating_mul(h);
    let mut matte = vec![0.0f32; n];
    let lo = p.black_clip.clamp(0.0, 0.99);
    let hi = p.white_clip.clamp(lo + 0.005, 1.0);
    let span = hi - lo;
    let inv_gamma = 1.0 / p.gamma.clamp(0.2, 3.0);

    for i in 0..n {
        let mut a = raw.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        if p.invert_matte {
            a = 1.0 - a;
        }
        a = ((a - lo) / span).clamp(0.0, 1.0);
        if (inv_gamma - 1.0).abs() > 1e-4 {
            a = a.powf(inv_gamma);
        }
        matte[i] = a;
    }

    let shift_px = p.edge_shift.clamp(-12.0, 12.0);
    if shift_px.abs() >= 0.25 {
        let r = shift_px.abs().round() as usize;
        if r > 0 {
            let dilate = shift_px > 0.0;
            let shifted = morph_separable(&matte, w, h, r, dilate);
            let frac = (shift_px.abs() / r as f32).clamp(0.0, 1.0);
            if (frac - 1.0).abs() < 1e-3 {
                matte = shifted;
            } else {
                for i in 0..n {
                    matte[i] = matte[i] + (shifted[i] - matte[i]) * frac;
                }
            }
        }
    }

    let feather = p.edge_feather.clamp(0.0, 12.0);
    if feather >= 0.25 {
        let r = feather.round().max(1.0) as usize;
        matte = box_blur_separable(&matte, w, h, r);
        matte = box_blur_separable(&matte, w, h, r);
    }

    matte
}

fn morph_separable(src: &[f32], w: usize, h: usize, r: usize, dilate: bool) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut acc = src[row + x0];
            for xx in (x0 + 1)..=x1 {
                let v = src[row + xx];
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            tmp[row + x] = acc;
        }
    }

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut acc = tmp[y0 * w + x];
            for yy in (y0 + 1)..=y1 {
                let v = tmp[yy * w + x];
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

fn box_blur_separable(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let diam = (2 * r + 1) as f32;

    for y in 0..h {
        let row = y * w;
        let mut sum = src[row] * (r + 1) as f32;
        for k in 1..=r {
            sum += src[row + k.min(w - 1)];
        }
        for x in 0..w {
            tmp[row + x] = sum / diam;
            let add_x = (x + r + 1).min(w - 1);
            let sub_x = x.saturating_sub(r);
            sum += src[row + add_x] - src[row + sub_x];
        }
    }

    for x in 0..w {
        let mut sum = tmp[x] * (r + 1) as f32;
        for k in 1..=r {
            sum += tmp[k.min(h - 1) * w + x];
        }
        for y in 0..h {
            dst[y * w + x] = sum / diam;
            let add_y = (y + r + 1).min(h - 1);
            let sub_y = y.saturating_sub(r);
            sum += tmp[add_y * w + x] - tmp[sub_y * w + x];
        }
    }
    dst
}

/// Remove solid-background color spill ONLY inside the boundary band.
#[inline]
fn apply_edge_despill(
    rgb: [f32; 3],
    band_w: f32,
    matte: f32,
    bg: DetectedBg,
    p: &Params,
) -> [f32; 3] {
    let eff_mode = match p.despill_mode {
        DespillMode::Auto => {
            if !bg.valid {
                return rgb;
            }
            match bg.kind {
                BgKind::Green => DespillMode::Green,
                BgKind::Blue => DespillMode::Blue,
                BgKind::Generic => return rgb,
            }
        }
        other => other,
    };
    if eff_mode == DespillMode::Off || p.despill_strength <= 0.001 {
        return rgb;
    }
    let strength = (p.despill_strength * 0.01).clamp(0.0, 1.0);
    // Active across both the AI boundary band and semi-transparent edge pixels; never interior!
    let edge_w = band_w.max((4.0 * matte * (1.0 - matte)).clamp(0.0, 1.0).powf(0.55));
    let w = (edge_w * strength).clamp(0.0, 1.0);
    if w <= 1e-4 {
        return rgb;
    }
    let [mut r, mut g, mut b] = rgb;
    match eff_mode {
        DespillMode::Off | DespillMode::Auto => {}
        DespillMode::Green => {
            let limit = r.max(b);
            if g > limit {
                g = g + (limit - g) * w;
            }
        }
        DespillMode::Blue => {
            let limit = r.max(g);
            if b > limit {
                b = b + (limit - b) * w;
            }
        }
        DespillMode::CustomColor => {
            let br = p.bg_color[0].clamp(0.0, 1.0);
            let bgc = p.bg_color[1].clamp(0.0, 1.0);
            let bb = p.bg_color[2].clamp(0.0, 1.0);
            let dist = ((r - br).powi(2) + (g - bgc).powi(2) + (b - bb).powi(2)).sqrt();
            let prox = (1.0 - dist / 1.1).clamp(0.0, 1.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let pull = w * prox;
            r = r + (luma - r) * pull;
            g = g + (luma - g) * pull;
            b = b + (luma - b) * pull;
        }
    }
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// Hybrid boundary refine: AI decides interior vs exterior; boundary band runs exact chroma keying & unmixing.
fn hybrid_edge_key(
    src_pixels: &[f32],
    ai_raw: &[f32],
    w: usize,
    h: usize,
    bg: DetectedBg,
    p: &Params,
) -> (Vec<f32>, Vec<f32>) {
    let n = w.saturating_mul(h);
    let band_r = p.edge_band.round().clamp(0.0, 20.0) as usize;
    let key_strength = (p.edge_key_strength * 0.01).clamp(0.0, 1.0);

    if band_r == 0 || key_strength <= 0.001 || !bg.valid {
        return (ai_raw.to_vec(), vec![0.0f32; n]);
    }

    // Step 1: Punch out high-confidence pure chroma-screen holes/gaps that AI left inside
    // (e.g. narrow neck/hair gaps or enclosed cloak holes touching the frame edge).
    // Because we require strict match to the sampled screen color, non-screen subject pixels
    // (even cyan/white/light-tinted clothes or hair) are never touched.
    let mut ai_clean = ai_raw.to_vec();
    if p.hole_punch && matches!(bg.kind, BgKind::Green | BgKind::Blue) {
        let thr = p.hole_threshold.clamp(0.35, 0.98);
        let bg_ex = bg.strength.max(0.20);
        for i in 0..n {
            if ai_clean[i] <= 0.02 {
                continue;
            }
            let o = i * 4;
            let sa = src_pixels.get(o + 3).copied().unwrap_or(0.0);
            if sa <= 1e-4 {
                continue;
            }
            let inv = 1.0 / sa;
            let r = (src_pixels[o] * inv).clamp(0.0, 1.0);
            let g = (src_pixels[o + 1] * inv).clamp(0.0, 1.0);
            let b = (src_pixels[o + 2] * inv).clamp(0.0, 1.0);
            let excess = match bg.kind {
                BgKind::Green => g - r.max(b),
                BgKind::Blue => b - r.max(g),
                BgKind::Generic => 0.0,
            };
            let ratio = excess / bg_ex;
            if ratio >= thr {
                ai_clean[i] = 0.0;
            } else if ratio >= thr - 0.14 {
                let t = (ratio - (thr - 0.14)) / 0.14;
                ai_clean[i] *= (1.0 - t).clamp(0.0, 1.0);
            }
        }
    }

    let inner = morph_separable(&ai_clean, w, h, band_r, false);
    let outer = morph_separable(&ai_clean, w, h, band_r, true);

    let mut out_matte = vec![0.0f32; n];
    let mut band_mask = vec![0.0f32; n];

    for i in 0..n {
        let ai = ai_clean[i].clamp(0.0, 1.0);
        // Solid interior (locked to AI) or pure exterior (locked to AI).
        if inner[i] > 0.92 {
            out_matte[i] = 1.0;
            continue;
        }
        if outer[i] < 0.05 {
            out_matte[i] = 0.0;
            continue;
        }

        // Inside the AI-defined boundary band: compute exact solid-background alpha.
        let band_w = (outer[i] - inner[i]).clamp(0.0, 1.0);
        band_mask[i] = band_w;

        let o = i * 4;
        let sa = src_pixels.get(o + 3).copied().unwrap_or(0.0);
        if sa <= 1e-4 {
            out_matte[i] = 0.0;
            continue;
        }
        let inv = 1.0 / sa;
        let r = (src_pixels[o] * inv).clamp(0.0, 1.0);
        let g = (src_pixels[o + 1] * inv).clamp(0.0, 1.0);
        let b = (src_pixels[o + 2] * inv).clamp(0.0, 1.0);

        let key_a = match bg.kind {
            BgKind::Green => {
                let excess = g - r.max(b);
                let bg_ex = bg.strength.max(0.18);
                let spill = (excess / bg_ex).clamp(0.0, 1.5);
                // Hair & anti-aliased edge ramp: clean cutoff without eating non-green interior.
                (1.0 - (spill - 0.08) / 0.62).clamp(0.0, 1.0)
            }
            BgKind::Blue => {
                let excess = b - r.max(g);
                let bg_ex = bg.strength.max(0.18);
                let spill = (excess / bg_ex).clamp(0.0, 1.5);
                (1.0 - (spill - 0.08) / 0.62).clamp(0.0, 1.0)
            }
            BgKind::Generic => {
                let dr = r - bg.rgb[0];
                let dg = g - bg.rgb[1];
                let db = b - bg.rgb[2];
                let dist = (dr * dr + dg * dg + db * db).sqrt();
                ((dist - 0.06) / 0.24).clamp(0.0, 1.0)
            }
        };

        // For green/blue screens inside the boundary band, chroma excess is far sharper than AI mask;
        // for generic solid colors, blend conservatively with AI to avoid eating matching subject colors.
        let blend = match bg.kind {
            BgKind::Green | BgKind::Blue => band_w * key_strength,
            BgKind::Generic => band_w * key_strength * 0.55,
        };
        let refined = ai + (key_a - ai) * blend;
        // Never allow background pixels well outside AI contour to pop back in.
        out_matte[i] = refined.min((outer[i] * 1.15).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    }

    (out_matte, band_mask)
}

/// Unmix solid background color contribution from semi-transparent boundary RGB.
#[inline]
fn unmix_foreground(rgb: [f32; 3], matte: f32, band_w: f32, bg: DetectedBg) -> [f32; 3] {
    if !bg.valid || band_w <= 0.05 || matte <= 0.03 || matte >= 0.98 {
        return rgb;
    }
    let inv = 1.0 / matte.max(0.12);
    let ur = ((rgb[0] - (1.0 - matte) * bg.rgb[0]) * inv).clamp(0.0, 1.0);
    let ug = ((rgb[1] - (1.0 - matte) * bg.rgb[1]) * inv).clamp(0.0, 1.0);
    let ub = ((rgb[2] - (1.0 - matte) * bg.rgb[2]) * inv).clamp(0.0, 1.0);
    let t = (band_w * 0.75).clamp(0.0, 1.0);
    [
        rgb[0] + (ur - rgb[0]) * t,
        rgb[1] + (ug - rgb[1]) * t,
        rgb[2] + (ub - rgb[2]) * t,
    ]
}

/// Composite hybrid AI-boundary refined matte over premultiplied RGBA f32 source frame.
pub fn compose(
    src_pixels: &[f32],
    raw_matte: &[f32],
    w: usize,
    h: usize,
    p: &Params,
    cache_src: CacheSource,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    let ai_norm = if p.invert_matte {
        raw_matte.iter().map(|&v| 1.0 - v.clamp(0.0, 1.0)).collect::<Vec<_>>()
    } else {
        raw_matte.iter().map(|&v| v.clamp(0.0, 1.0)).collect::<Vec<_>>()
    };

    let bg = estimate_bg_color(src_pixels, &ai_norm, w, h);
    let (hybrid, band_mask) = hybrid_edge_key(src_pixels, &ai_norm, w, h, bg, p);

    // Apply clip / gamma / shift / feather (inversion already handled above).
    let mut no_inv = p.clone();
    no_inv.invert_matte = false;
    let matte = refine_matte(&hybrid, w, h, &no_inv);

    let mix = (p.mix * 0.01).clamp(0.0, 1.0);
    let mut out = vec![0.0f32; n * 4];

    for i in 0..n {
        let o = i * 4;
        let sr = src_pixels.get(o).copied().unwrap_or(0.0);
        let sg = src_pixels.get(o + 1).copied().unwrap_or(0.0);
        let sb = src_pixels.get(o + 2).copied().unwrap_or(0.0);
        let sa = src_pixels.get(o + 3).copied().unwrap_or(0.0).clamp(0.0, 1.0);

        let rgb = if sa > 1e-4 {
            let inv = 1.0 / sa;
            [
                (sr * inv).clamp(0.0, 1.0),
                (sg * inv).clamp(0.0, 1.0),
                (sb * inv).clamp(0.0, 1.0),
            ]
        } else {
            [0.0, 0.0, 0.0]
        };

        let m = matte[i];
        let bw = band_mask[i];
        let eff_a = (sa * m).clamp(0.0, 1.0);
        let unmixed = unmix_foreground(rgb, m, bw, bg);
        let clean = apply_edge_despill(unmixed, bw, m, bg, p);

        let [dr, dg, db, da] = match p.output_mode {
            OutputMode::RgbaCutout | OutputMode::CacheStatus => {
                [clean[0] * eff_a, clean[1] * eff_a, clean[2] * eff_a, eff_a]
            }
            OutputMode::AlphaMatte => {
                let g = m * sa;
                [g, g, g, sa]
            }
            OutputMode::SolidBgPreview => {
                let br = p.bg_color[0].clamp(0.0, 1.0);
                let bgc = p.bg_color[1].clamp(0.0, 1.0);
                let bb = p.bg_color[2].clamp(0.0, 1.0);
                [
                    clean[0] * eff_a + br * (1.0 - eff_a),
                    clean[1] * eff_a + bgc * (1.0 - eff_a),
                    clean[2] * eff_a + bb * (1.0 - eff_a),
                    1.0,
                ]
            }
            OutputMode::EdgeOverlay => {
                // Green = AI-locked interior, Red/Magenta = active boundary keying band!
                let rr = rgb[0] * 0.45 + bw * 0.95;
                let rg = rgb[1] * 0.45 + m * (1.0 - bw) * 0.45;
                let rb = rgb[2] * 0.45 + bw * 0.35;
                [rr.min(1.0), rg.min(1.0), rb.min(1.0), sa.max(0.001)]
            }
        };

        out[o] = sr + (dr - sr) * mix;
        out[o + 1] = sg + (dg - sg) * mix;
        out[o + 2] = sb + (db - sb) * mix;
        out[o + 3] = sa + (da - sa) * mix;
    }

    if p.output_mode == OutputMode::CacheStatus {
        draw_status_badge(&mut out, w, h, cache_src);
    }

    out
}

fn draw_status_badge(out: &mut [f32], w: usize, h: usize, src: CacheSource) {
    let color: [f32; 3] = match src {
        CacheSource::MemHit => [0.12, 0.92, 0.45],
        CacheSource::DiskHit => [0.16, 0.78, 0.98],
        CacheSource::Fresh => [0.98, 0.76, 0.16],
        CacheSource::MissReadOnly => [0.96, 0.24, 0.24],
        CacheSource::Cleared => [0.75, 0.40, 0.98],
        CacheSource::Fallback => [0.60, 0.60, 0.60],
    };
    let pad = (w.min(h) / 48).clamp(4, 18);
    let size = (w.min(h) / 28).clamp(10, 32);
    for y in pad..(pad + size).min(h) {
        for x in pad..(pad + size).min(w) {
            let o = (y * w + x) * 4;
            out[o] = color[0];
            out[o + 1] = color[1];
            out[o + 2] = color[2];
            out[o + 3] = 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_keeps_same_color_interior_and_removes_green_edge_halo() {
        let w = 40;
        let h = 40;
        let mut src = vec![0.0f32; w * h * 4];
        let mut raw = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let in_subject = (10..30).contains(&x) && (10..30).contains(&y);
                if in_subject {
                    // Pure green pixel INSIDE subject core must remain 100% opaque & untouched!
                    src[i * 4] = 0.05;
                    src[i * 4 + 1] = 0.95;
                    src[i * 4 + 2] = 0.05;
                    src[i * 4 + 3] = 1.0;
                    raw[i] = 1.0;
                } else {
                    // Solid green background.
                    src[i * 4] = 0.05;
                    src[i * 4 + 1] = 0.95;
                    src[i * 4 + 2] = 0.05;
                    src[i * 4 + 3] = 1.0;
                    // Simulate sloppy AI halo right outside subject edge (x == 9 or 30).
                    if (9..31).contains(&x) && (9..31).contains(&y) {
                        raw[i] = 0.65;
                    }
                }
            }
        }
        let p = Params {
            edge_band: 4.0,
            edge_key_strength: 100.0,
            hole_punch: false,
            edge_feather: 0.0,
            despill_mode: DespillMode::Auto,
            despill_strength: 100.0,
            ..Params::default()
        };
        let out = compose(&src, &raw, w, h, &p, CacheSource::Fresh);
        // Interior center (20,20) must be locked opaque & green untouched!
        let c = (20 * w + 20) * 4;
        assert!((out[c + 3] - 1.0).abs() < 1e-3, "interior must stay solid");
        assert!((out[c + 1] - 0.95).abs() < 1e-2, "interior green must stay intact");
        // Sloppy green halo pixel (9,20) MUST be keyed cleanly to ~0 alpha!
        let halo = (20 * w + 9) * 4;
        assert!(out[halo + 3] < 0.08, "green halo should be removed, got {}", out[halo + 3]);
    }

    #[test]
    fn hole_punch_clears_enclosed_screen_gap_but_keeps_tinted_subject() {
        let w = 40;
        let h = 40;
        let mut src = vec![0.0f32; w * h * 4];
        let mut raw = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let in_subject = (8..32).contains(&x) && (8..32).contains(&y);
                let in_hole = (18..22).contains(&x) && (18..22).contains(&y);
                if in_subject && !in_hole {
                    // Cyan-tinted anime hair/cloak (must stay 100% opaque!).
                    src[i * 4] = 0.25;
                    src[i * 4 + 1] = 0.52;
                    src[i * 4 + 2] = 0.58;
                    src[i * 4 + 3] = 1.0;
                    raw[i] = 1.0;
                } else {
                    // Solid green screen (both exterior AND enclosed hole falsely marked 1.0 by AI).
                    src[i * 4] = 0.04;
                    src[i * 4 + 1] = 0.85;
                    src[i * 4 + 2] = 0.08;
                    src[i * 4 + 3] = 1.0;
                    if in_hole {
                        raw[i] = 1.0;
                    }
                }
            }
        }
        let p = Params {
            hole_punch: true,
            hole_threshold: 0.68,
            edge_band: 4.0,
            edge_feather: 0.0,
            ..Params::default()
        };
        let out = compose(&src, &raw, w, h, &p, CacheSource::Fresh);
        let hole_c = (20 * w + 20) * 4;
        assert!(out[hole_c + 3] < 0.05, "enclosed green hole must be punched out, got {}", out[hole_c + 3]);
        let hair_c = (12 * w + 12) * 4;
        assert!((out[hair_c + 3] - 1.0).abs() < 1e-3, "cyan hair must remain opaque");
    }
}
