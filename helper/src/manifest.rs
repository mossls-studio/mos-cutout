// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat-parameter decoding for `mos.cutout`.

use crate::engine::{CacheMode, CutoutMode, DespillMode, ModelPreset, OutputMode, Params};
use serde_json::{json, Value};

pub const EFFECT_ID: &str = "mos.cutout";
pub const HELPER_VERSION: &str = "1.5.0";

// Flat parameter indices (must match `manifest()` declaration order).
// `text` params occupy 0 flat slots (live in `texts[]`).
// `color` params occupy 4 flat slots [R, G, B, A].
pub const IDX_CUTOUT_MODE: usize = 0;
pub const IDX_MODEL_PRESET: usize = 1;
// text: model_path -> texts[0]
pub const IDX_CACHE_MODE: usize = 2;
pub const IDX_PRECACHE_ENABLE: usize = 3;
// text: cache_dir -> texts[1]
pub const IDX_PRECACHE_RADIUS: usize = 4;
pub const IDX_EDGE_BAND: usize = 5;
pub const IDX_EDGE_KEY_STRENGTH: usize = 6;
pub const IDX_HOLE_PUNCH: usize = 7;
pub const IDX_HOLE_THRESHOLD: usize = 8;
pub const IDX_LOCK_INTERIOR: usize = 9;
pub const IDX_EDGE_SHIFT: usize = 10;
pub const IDX_EDGE_FEATHER: usize = 11;
pub const IDX_BLACK_CLIP: usize = 12;
pub const IDX_WHITE_CLIP: usize = 13;
pub const IDX_GAMMA: usize = 14;
pub const IDX_INVERT_MATTE: usize = 15;
pub const IDX_DESPILL_MODE: usize = 16;
pub const IDX_DESPILL_STRENGTH: usize = 17;
pub const IDX_BG_COLOR_R: usize = 18;
pub const IDX_BG_COLOR_G: usize = 19;
pub const IDX_BG_COLOR_B: usize = 20;
#[allow(dead_code)]
pub const IDX_BG_COLOR_A: usize = 21;
pub const IDX_OUTPUT_MODE: usize = 22;
pub const IDX_MIX: usize = 23;

#[cfg(test)]
pub const FLAT_LEN: usize = 24;

pub fn manifest() -> Value {
    json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_抠像",
        "category": "MOS 视效",
        "version": HELPER_VERSION,
        "author": "MOSSLS",
        "description": "双模式 AI 抠像插件（绿幕/纯色模式 + 视频正常抠像模式）：内部实心锁定防白场拉高变透明，绿幕模式自动挖除封闭背景洞/缝隙与边缘反解去溢色；内置 RLE 永久磁盘缓存、手动一键预缓存开关与底部进度条。",
        "params": [
            {
                "id": "cutout_mode",
                "name": "抠像模式",
                "group": "抠像引擎",
                "type": "popup",
                "options": [
                    "绿幕 / 纯色模式（防串色 + 挖洞 + 去溢色）",
                    "视频模式（通用 AI 正常抠像）"
                ],
                "default": 0
            },
            {
                "id": "model_preset",
                "name": "AI 模型",
                "group": "抠像引擎",
                "type": "popup",
                "options": [
                    "自动推荐（优先高精度）",
                    "BiRefNet 轻量（通用防串色）",
                    "IS-Net Anime（二次元/立绘）",
                    "U2Netp（极速内置）",
                    "自定义 ONNX 路径"
                ],
                "default": 0
            },
            {
                "id": "model_path",
                "name": "自定义 ONNX 模型路径",
                "group": "抠像引擎",
                "type": "text",
                "default": ""
            },
            {
                "id": "cache_mode",
                "name": "永久缓存模式",
                "group": "永久缓存",
                "type": "popup",
                "options": [
                    "读写永久缓存",
                    "仅读缓存（不触发推理）",
                    "手动释放全部缓存"
                ],
                "default": 0
            },
            {
                "id": "precache_enable",
                "name": "一键全面推理（手动缓存开关）",
                "group": "永久缓存",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "cache_dir",
                "name": "缓存目录 (留空自动)",
                "group": "永久缓存",
                "type": "text",
                "default": ""
            },
            {
                "id": "precache_radius",
                "name": "无范围时前后扫帧数",
                "group": "永久缓存",
                "type": "slider",
                "default": 120,
                "min": 1,
                "max": 600,
                "sliderMin": 10,
                "sliderMax": 300,
                "integer": true
            },
            {
                "id": "edge_band",
                "name": "边界精修带宽度 (px)",
                "group": "内外边界精修 (实时)",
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
                "name": "边界纯色反解强度 %",
                "group": "内外边界精修 (实时)",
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
                "name": "自动挖除内部背景洞/缝隙",
                "group": "内外边界精修 (实时)",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "hole_threshold",
                "name": "挖洞纯度阈值 (越高越保守)",
                "group": "内外边界精修 (实时)",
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
                "name": "内部实心锁定 (防白场变透明)",
                "group": "内外边界精修 (实时)",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "edge_shift",
                "name": "边缘收缩/扩张 (px)",
                "group": "内外边界精修 (实时)",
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
                "group": "内外边界精修 (实时)",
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
                "name": "黑场裁剪 (背景归零)",
                "group": "内外边界精修 (实时)",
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
                "name": "白场裁剪 (主体实心)",
                "group": "内外边界精修 (实时)",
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
                "group": "内外边界精修 (实时)",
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
                "group": "内外边界精修 (实时)",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "despill_mode",
                "name": "边缘去溢色 (Despill)",
                "group": "去溢色与预览",
                "type": "popup",
                "options": [
                    "自动检测（推荐）",
                    "关闭",
                    "绿幕去溢色",
                    "蓝幕去溢色",
                    "自定义底色去溢色"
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
                "name": "底色 / 替换测试色",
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
                    "Alpha 蒙版 (灰度)",
                    "纯色替换测试",
                    "内外边界带检查 (绿=内部 红=边界精修带)",
                    "缓存状态角标 (绿=内存 青=磁盘 橙=新算)"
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
    let cache_mode = match i_at(flat, IDX_CACHE_MODE, 0).clamp(0, 2) {
        0 => CacheMode::Normal,
        1 => CacheMode::ReadOnly,
        _ => CacheMode::ClearAll,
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

    Params {
        cutout_mode,
        model_preset,
        model_path: text_at(texts, 0),
        cache_mode,
        precache_enable: b_at(flat, IDX_PRECACHE_ENABLE, false),
        cache_dir: text_at(texts, 1),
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
                "text" => texts += 1,
                "color" => slots += 4,
                _ => slots += 1,
            }
        }
        assert_eq!(slots, FLAT_LEN);
        assert_eq!(texts, 2);
    }
}
