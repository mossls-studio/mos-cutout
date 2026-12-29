// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat-parameter decoding for `mos.cutout`.

use crate::engine::{CacheMode, CutoutMode, DespillMode, ModelPreset, OutputMode, Params};
use serde_json::{json, Value};

pub const EFFECT_ID: &str = "mos.cutout";
pub const HELPER_VERSION: &str = "1.7.0";

// Flat parameter indices (must match `manifest()` declaration order).
// `text`, `hidden`, and `custom_ui` params occupy 0 flat slots (live in `texts[]`).
// `color` params occupy 4 flat slots [R, G, B, A].
pub const IDX_CACHE_MODE: usize = 0;
pub const IDX_PRECACHE_RADIUS: usize = 1;
pub const IDX_CUTOUT_MODE: usize = 2;
pub const IDX_MODEL_PRESET: usize = 3;
pub const IDX_EDGE_BAND: usize = 4;
pub const IDX_EDGE_KEY_STRENGTH: usize = 5;
pub const IDX_HOLE_PUNCH: usize = 6;
pub const IDX_HOLE_THRESHOLD: usize = 7;
pub const IDX_LOCK_INTERIOR: usize = 8;
pub const IDX_EDGE_SHIFT: usize = 9;
pub const IDX_EDGE_FEATHER: usize = 10;
pub const IDX_BLACK_CLIP: usize = 11;
pub const IDX_WHITE_CLIP: usize = 12;
pub const IDX_GAMMA: usize = 13;
pub const IDX_INVERT_MATTE: usize = 14;
pub const IDX_DESPILL_MODE: usize = 15;
pub const IDX_DESPILL_STRENGTH: usize = 16;
pub const IDX_BG_COLOR_R: usize = 17;
pub const IDX_BG_COLOR_G: usize = 18;
pub const IDX_BG_COLOR_B: usize = 19;
#[allow(dead_code)]
pub const IDX_BG_COLOR_A: usize = 20;
pub const IDX_OUTPUT_MODE: usize = 21;
pub const IDX_MIX: usize = 22;

// texts[] indices:
//   texts[0]: cache_bar (custom_ui opaque state)
//   texts[1]: precache_trigger (hidden nonce string bumped when clicking Start button)
//   texts[2]: cache_dir (text)
//   texts[3]: model_path (text)
pub const TXT_CACHE_BAR: usize = 0;
pub const TXT_PRECACHE_TRIGGER: usize = 1;
pub const TXT_CACHE_DIR: usize = 2;
pub const TXT_MODEL_PATH: usize = 3;

#[cfg(test)]
pub const FLAT_LEN: usize = 23;
#[cfg(test)]
pub const TEXT_LEN: usize = 4;

pub fn manifest() -> Value {
    json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_抠像",
        "category": "MOS 视效",
        "version": HELPER_VERSION,
        "author": "MOSSLS",
        "description": "双模式 AI 抠像插件（绿幕/纯色模式 + 视频正常抠像模式）：顶部提供交互式「开始演算」与「释放缓存」按钮及实时进度条；支持自动缓存与自选永久缓存、内部实心锁定与非背景色自动救回。",
        "params": [
            // ── 缓存设置（最顶部） ──
            {
                "id": "cache_bar",
                "name": "缓存控制",
                "group": "缓存设置",
                "type": "custom_ui",
                "default": "",
                "height": 62.0,
                "expanded": true,
                "popout": false
            },
            {
                "id": "precache_trigger",
                "name": "precache_trigger",
                "group": "缓存设置",
                "type": "hidden",
                "default": ""
            },
            {
                "id": "cache_mode",
                "name": "缓存模式",
                "group": "缓存设置",
                "type": "popup",
                "options": [
                    "自动缓存",
                    "自选永久缓存"
                ],
                "default": 0
            },
            {
                "id": "cache_dir",
                "name": "缓存目录（自选模式）",
                "group": "缓存设置",
                "type": "text",
                "default": ""
            },
            {
                "id": "precache_radius",
                "name": "无范围时前后扫帧数",
                "group": "缓存设置",
                "type": "slider",
                "default": 120,
                "min": 1,
                "max": 600,
                "sliderMin": 10,
                "sliderMax": 300,
                "integer": true
            },
            // ── 抠像引擎 ──
            {
                "id": "cutout_mode",
                "name": "抠像模式",
                "group": "抠像引擎",
                "type": "popup",
                "options": [
                    "绿幕 / 纯色模式",
                    "视频模式（正常抠图）"
                ],
                "default": 0
            },
            {
                "id": "model_preset",
                "name": "AI 模型",
                "group": "抠像引擎",
                "type": "popup",
                "options": [
                    "自动推荐（高精度）",
                    "BiRefNet 轻量",
                    "IS-Net Anime（二次元）",
                    "U2Netp（极速）",
                    "自定义 ONNX"
                ],
                "default": 0
            },
            {
                "id": "model_path",
                "name": "自定义 ONNX 路径",
                "group": "抠像引擎",
                "type": "text",
                "default": ""
            },
            // ── 边缘精修 ──
            {
                "id": "edge_band",
                "name": "边界精修带 (px)",
                "group": "边缘精修",
                "type": "slider",
                "default": 6.0,
                "min": 0.0,
                "max": 20.0,
                "sliderMin": 0.0,
                "sliderMax": 12.0,
                "decimals": 1
            },
            {
                "id": "edge_key_strength",
                "name": "边界反解强度 %",
                "group": "边缘精修",
                "type": "slider",
                "default": 90.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "hole_punch",
                "name": "挖除内部背景洞",
                "group": "边缘精修",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "hole_threshold",
                "name": "挖洞纯度阈值",
                "group": "边缘精修",
                "type": "slider",
                "default": 0.68,
                "min": 0.35,
                "max": 0.98,
                "sliderMin": 0.45,
                "sliderMax": 0.90,
                "decimals": 2
            },
            {
                "id": "lock_interior",
                "name": "内部实心锁定",
                "group": "边缘精修",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "edge_shift",
                "name": "边缘收缩/扩张 (px)",
                "group": "边缘精修",
                "type": "slider",
                "default": 0.0,
                "min": -12.0,
                "max": 12.0,
                "sliderMin": -6.0,
                "sliderMax": 6.0,
                "decimals": 1
            },
            {
                "id": "edge_feather",
                "name": "边缘羽化 (px)",
                "group": "边缘精修",
                "type": "slider",
                "default": 0.5,
                "min": 0.0,
                "max": 12.0,
                "sliderMin": 0.0,
                "sliderMax": 6.0,
                "decimals": 1
            },
            {
                "id": "black_clip",
                "name": "黑场裁剪",
                "group": "边缘精修",
                "type": "slider",
                "default": 0.04,
                "min": 0.0,
                "max": 0.95,
                "sliderMin": 0.0,
                "sliderMax": 0.50,
                "decimals": 2
            },
            {
                "id": "white_clip",
                "name": "白场裁剪",
                "group": "边缘精修",
                "type": "slider",
                "default": 0.85,
                "min": 0.05,
                "max": 1.0,
                "sliderMin": 0.50,
                "sliderMax": 1.0,
                "decimals": 2
            },
            {
                "id": "gamma",
                "name": "蒙版伽马",
                "group": "边缘精修",
                "type": "slider",
                "default": 1.0,
                "min": 0.2,
                "max": 3.0,
                "sliderMin": 0.4,
                "sliderMax": 2.2,
                "decimals": 2
            },
            {
                "id": "invert_matte",
                "name": "反转蒙版",
                "group": "边缘精修",
                "type": "checkbox",
                "default": false
            },
            // ── 去溢色与预览 ──
            {
                "id": "despill_mode",
                "name": "去溢色模式",
                "group": "去溢色与预览",
                "type": "popup",
                "options": [
                    "自动检测",
                    "关闭",
                    "绿幕去溢色",
                    "蓝幕去溢色",
                    "自定义底色"
                ],
                "default": 0
            },
            {
                "id": "despill_strength",
                "name": "去溢色强度 %",
                "group": "去溢色与预览",
                "type": "slider",
                "default": 90.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "bg_color",
                "name": "底色 / 预览色",
                "group": "去溢色与预览",
                "type": "color",
                "default": [0.0, 1.0, 0.0, 1.0]
            },
            {
                "id": "output_mode",
                "name": "输出模式",
                "group": "去溢色与预览",
                "type": "popup",
                "options": [
                    "透明抠像 (RGBA)",
                    "Alpha 蒙版",
                    "纯色替换测试",
                    "边界精修带检查",
                    "缓存状态角标"
                ],
                "default": 0
            },
            {
                "id": "mix",
                "name": "混合 %",
                "group": "去溢色与预览",
                "type": "slider",
                "default": 100.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            }
        ]
    })
}

fn f_at(flat: &[f64], idx: usize, def: f64) -> f64 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(def)
}

fn i_at(flat: &[f64], idx: usize, def: i32) -> i32 {
    f_at(flat, idx, def as f64).round() as i32
}

fn b_at(flat: &[f64], idx: usize, def: bool) -> bool {
    f_at(flat, idx, if def { 1.0 } else { 0.0 }) >= 0.5
}

fn text_at(texts: &[String], idx: usize) -> String {
    texts.get(idx).cloned().unwrap_or_default()
}

pub fn parse_params(flat: &[f64], texts: &[String]) -> Params {
    let cache_mode = match i_at(flat, IDX_CACHE_MODE, 0).clamp(0, 1) {
        0 => CacheMode::AutoCache,
        _ => CacheMode::CustomPermanent,
    };
    let cutout_mode = match i_at(flat, IDX_CUTOUT_MODE, 0).clamp(0, 1) {
        0 => CutoutMode::ChromaScreen,
        _ => CutoutMode::NormalVideo,
    };
    let model_preset = match i_at(flat, IDX_MODEL_PRESET, 0).clamp(0, 4) {
        0 => ModelPreset::Auto,
        1 => ModelPreset::BiRefNetLite,
        2 => ModelPreset::IsNetAnime,
        3 => ModelPreset::U2Netp,
        _ => ModelPreset::Custom,
    };
    let despill_mode = match i_at(flat, IDX_DESPILL_MODE, 0).clamp(0, 4) {
        0 => DespillMode::Auto,
        1 => DespillMode::Off,
        2 => DespillMode::Green,
        3 => DespillMode::Blue,
        _ => DespillMode::CustomColor,
    };
    let output_mode = match i_at(flat, IDX_OUTPUT_MODE, 0).clamp(0, 4) {
        0 => OutputMode::RgbaCutout,
        1 => OutputMode::AlphaMatte,
        2 => OutputMode::SolidBgPreview,
        3 => OutputMode::EdgeOverlay,
        _ => OutputMode::CacheStatus,
    };
    let trigger = text_at(texts, TXT_PRECACHE_TRIGGER);

    Params {
        cutout_mode,
        model_preset,
        model_path: text_at(texts, TXT_MODEL_PATH),
        cache_mode,
        precache_enable: !trigger.trim().is_empty(),
        clear_cache: false,
        cache_dir: text_at(texts, TXT_CACHE_DIR),
        precache_radius: i_at(flat, IDX_PRECACHE_RADIUS, 120).clamp(1, 600) as usize,
        edge_band: f_at(flat, IDX_EDGE_BAND, 6.0).clamp(0.0, 20.0) as f32,
        edge_key_strength: f_at(flat, IDX_EDGE_KEY_STRENGTH, 90.0).clamp(0.0, 100.0) as f32,
        hole_punch: b_at(flat, IDX_HOLE_PUNCH, true),
        hole_threshold: f_at(flat, IDX_HOLE_THRESHOLD, 0.68).clamp(0.35, 0.98) as f32,
        lock_interior: b_at(flat, IDX_LOCK_INTERIOR, true),
        edge_shift: f_at(flat, IDX_EDGE_SHIFT, 0.0).clamp(-12.0, 12.0) as f32,
        edge_feather: f_at(flat, IDX_EDGE_FEATHER, 0.5).clamp(0.0, 12.0) as f32,
        black_clip: f_at(flat, IDX_BLACK_CLIP, 0.04).clamp(0.0, 0.95) as f32,
        white_clip: f_at(flat, IDX_WHITE_CLIP, 0.85).clamp(0.05, 1.0) as f32,
        gamma: f_at(flat, IDX_GAMMA, 1.0).clamp(0.2, 3.0) as f32,
        invert_matte: b_at(flat, IDX_INVERT_MATTE, false),
        despill_mode,
        despill_strength: f_at(flat, IDX_DESPILL_STRENGTH, 90.0).clamp(0.0, 100.0) as f32,
        bg_color: [
            f_at(flat, IDX_BG_COLOR_R, 0.0).clamp(0.0, 1.0) as f32,
            f_at(flat, IDX_BG_COLOR_G, 1.0).clamp(0.0, 1.0) as f32,
            f_at(flat, IDX_BG_COLOR_B, 0.0).clamp(0.0, 1.0) as f32,
        ],
        output_mode,
        mix: f_at(flat, IDX_MIX, 100.0).clamp(0.0, 100.0) as f32,
    }
}

pub fn padding_from_flat(flat: &[f64], scale: f64) -> u32 {
    let shift = f_at(flat, IDX_EDGE_SHIFT, 0.0).max(0.0);
    let feather = f_at(flat, IDX_EDGE_FEATHER, 0.5).max(0.0);
    let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    ((shift + feather * 2.0) * s).ceil().clamp(0.0, 64.0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_flat_len_matches_constants() {
        let m = manifest();
        let params = m["params"].as_array().unwrap();
        let mut slots = 0usize;
        let mut texts = 0usize;
        for p in params {
            match p["type"].as_str().unwrap() {
                "text" | "hidden" | "custom_ui" => texts += 1,
                "color" => slots += 4,
                _ => slots += 1,
            }
        }
        assert_eq!(slots, FLAT_LEN);
        assert_eq!(texts, TEXT_LEN);
    }
}
