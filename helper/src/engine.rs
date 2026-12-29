// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure Rust semantic-matte refinement, edge morphology, feathering, despill,
//! and output compositing core for `mos.cutout` (decoupled from protocol JSON).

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
            edge_shift: 0.0,
            edge_feather: 0.5,
            black_clip: 0.02,
            white_clip: 0.98,
            gamma: 1.0,
            invert_matte: false,
            despill_mode: DespillMode::Off,
            despill_strength: 80.0,
            bg_color: [0.0, 1.0, 0.0],
            output_mode: OutputMode::RgbaCutout,
            mix: 100.0,
        }
    }
}

/// Apply clip, gamma, inversion, morphological edge shift, and box-blur feather to raw matte.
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

    // Horizontal pass.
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

    // Vertical pass.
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

/// Remove solid-background color spill ONLY along the semi-transparent edge band.
#[inline]
fn apply_edge_despill(rgb: [f32; 3], matte: f32, p: &Params) -> [f32; 3] {
    if p.despill_mode == DespillMode::Off || p.despill_strength <= 0.001 {
        return rgb;
    }
    let strength = (p.despill_strength * 0.01).clamp(0.0, 1.0);
    // Focus strongly on semi-transparent boundary (0 < a < 1) so solid interior stays untouched.
    let edge_w = (4.0 * matte * (1.0 - matte)).clamp(0.0, 1.0).powf(0.6);
    let w = (edge_w * strength).clamp(0.0, 1.0);
    if w <= 1e-4 {
        return rgb;
    }
    let [mut r, mut g, mut b] = rgb;
    match p.despill_mode {
        DespillMode::Off => {}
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
            let bg = p.bg_color[1].clamp(0.0, 1.0);
            let bb = p.bg_color[2].clamp(0.0, 1.0);
            let b_len2 = br * br + bg * bg + bb * bb;
            if b_len2 > 1e-4 {
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                // Softly pull semi-transparent pixels away from the background tint toward neutral luma.
                let dist = ((r - br).powi(2) + (g - bg).powi(2) + (b - bb).powi(2)).sqrt();
                let prox = (1.0 - dist / 1.2).clamp(0.0, 1.0);
                let pull = w * prox;
                r = r + (luma - r) * pull;
                g = g + (luma - g) * pull;
                b = b + (luma - b) * pull;
            }
        }
    }
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// Composite refined matte over the premultiplied RGBA f32 source frame.
pub fn compose(
    src_pixels: &[f32],
    raw_matte: &[f32],
    w: usize,
    h: usize,
    p: &Params,
    cache_src: CacheSource,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    let matte = refine_matte(raw_matte, w, h, p);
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
            [(sr * inv).clamp(0.0, 1.0), (sg * inv).clamp(0.0, 1.0), (sb * inv).clamp(0.0, 1.0)]
        } else {
            [0.0, 0.0, 0.0]
        };

        let m = matte[i];
        let eff_a = (sa * m).clamp(0.0, 1.0);
        let clean = apply_edge_despill(rgb, m, p);

        let [dr, dg, db, da] = match p.output_mode {
            OutputMode::RgbaCutout | OutputMode::CacheStatus => {
                // Output strictly premultiplied RGBA so EffectCraft's `over` compositor is clean.
                [clean[0] * eff_a, clean[1] * eff_a, clean[2] * eff_a, eff_a]
            }
            OutputMode::AlphaMatte => {
                let g = m * sa;
                [g, g, g, sa]
            }
            OutputMode::SolidBgPreview => {
                let br = p.bg_color[0].clamp(0.0, 1.0);
                let bg = p.bg_color[1].clamp(0.0, 1.0);
                let bb = p.bg_color[2].clamp(0.0, 1.0);
                let rr = clean[0] * eff_a + br * (1.0 - eff_a);
                let rg = clean[1] * eff_a + bg * (1.0 - eff_a);
                let rb = clean[2] * eff_a + bb * (1.0 - eff_a);
                [rr, rg, rb, 1.0]
            }
            OutputMode::EdgeOverlay => {
                // Highlight foreground in green tint and semi-transparent edge band in magenta/red.
                let edge = (4.0 * m * (1.0 - m)).clamp(0.0, 1.0);
                let rr = rgb[0] * 0.65 + edge * 0.95;
                let rg = rgb[1] * 0.65 + m * (1.0 - edge) * 0.35;
                let rb = rgb[2] * 0.65 + edge * 0.25;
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
        CacheSource::MemHit => [0.12, 0.92, 0.45],      // bright green
        CacheSource::DiskHit => [0.16, 0.78, 0.98],     // cyan
        CacheSource::Fresh => [0.98, 0.76, 0.16],       // amber
        CacheSource::MissReadOnly => [0.96, 0.24, 0.24], // red
        CacheSource::Cleared => [0.75, 0.40, 0.98],     // purple
        CacheSource::Fallback => [0.60, 0.60, 0.60],    // gray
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
    fn refine_and_compose_preserves_solid_interior() {
        let w = 16;
        let h = 16;
        let mut src = vec![0.0f32; w * h * 4];
        let mut raw = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                src[i * 4] = 0.2;
                src[i * 4 + 1] = 0.9;
                src[i * 4 + 2] = 0.2;
                src[i * 4 + 3] = 1.0;
                if (4..12).contains(&x) && (4..12).contains(&y) {
                    raw[i] = 1.0;
                }
            }
        }
        let p = Params {
            despill_mode: DespillMode::Green,
            despill_strength: 100.0,
            ..Params::default()
        };
        let out = compose(&src, &raw, w, h, &p, CacheSource::Fresh);
        // Corner background must be fully transparent.
        assert!(out[3] < 1e-4);
        // Solid interior (8,8) must keep green completely untouched by edge despill.
        let c = (8 * w + 8) * 4;
        assert!((out[c + 3] - 1.0).abs() < 1e-4);
        assert!((out[c + 1] - 0.9).abs() < 1e-4);
    }
}
