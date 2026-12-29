# mos_抠像 / mos_cutout

独立的 EffectCraft 纯色/简单背景 AI 语义自动抠像插件，分类为 **MOS 视效**（`MOS VFX`），插件 ID 为 `mos.cutout`，协议为 `Apache-2.0`。

解决传统色键/魔棒算法**容易串色、从同色相连处渗入吃掉主体**的痛点——AI 按语义轮廓抠出主体，并内置 **RLE 永久磁盘缓存**：支持一键全面推理预缓存整段、关机/重启永久命中，直到你手动释放。

## 核心特性

- **语义防串色 AI 后端（CUDA / CPU 自动切换）**：
  - 自动发现并适配 `BiRefNet-general-lite`、`BiRefNet`、`IS-Net Anime`（二次元/立绘推荐）、`MODNet`、`U2Net`、`U2Netp`（本机已自带零等待可用）以及任意自定义 ONNX 模型。
  - 若无 ONNX 运行时/模型，自动回退到纯 Rust 四角纯色采样兜底。
- **永久磁盘缓存（`*.mct` RLE 无损压缩）**：
  - 单帧 Alpha 经 PackBits RLE 压缩后通常仅 **15–80 KB**，读盘 < 2 ms。
  - 缓存键绑定 `帧内容哈希 + 尺寸 + 模型身份/大小`，重开 EffectCraft 永久命中。
  - 四档缓存模式：
    1. **正常（读写永久缓存）**：命中即秒出；未命中推理并永久落盘。
    2. **一键全面推理（预缓存整段）**：利用 API 2 `input_at` 自动扫描 `frame_range`（或前后 `precache_radius` 帧），一次性全部推理写入永久缓存。
    3. **仅读缓存（不触发推理）**：回放/精修阶段锁定只读，绝不卡顿。
    4. **手动释放全部缓存**：一键清空缓存目录中的所有 `.mct` 文件与内存 LRU。
- **全部精修实时吃缓存（不重跑 AI）**：
  - 边缘收缩/扩张（可分离形态学）、边缘羽化、黑/白场裁剪、蒙版伽马、反转蒙版。
  - **仅边缘去溢色（Despill）**：权重集中于 `0 < alpha < 1` 的半透明边缘，去除绿幕/蓝幕/自定义底色光晕，不伤主体内部。
  - 5 种输出模式：透明抠像 (RGBA)、Alpha 蒙版、纯色替换测试、边缘叠色检查、缓存状态角标（绿=内存 / 青=磁盘永久命中 / 橙=本次新算 / 红=仅读未命中 / 紫=已清空 / 灰=兜底）。

## 模型放置路径（自动发现顺序）

当「自定义 ONNX 模型路径」留空时，按以下顺序查找模型文件：

1. 环境变量 `MOS_CUTOUT_MODEL`
2. `<helper_dir>/models/` 与 `<helper_dir>/../models/`
3. `$EFFECTCRAFT_HELPER_STATE_DIR/models/`
4. `mossls/mos/vfx/mos_抠像/models/`
5. `EffectCraftData/models/`
6. `ruanjian/alh-pro/models/rembg/models/{u2netp,isnet-anime,birefnet-general-lite}/`
7. `~/.u2net/`

推荐放入：
- 通用纯色背景防串色：`birefnet-general-lite.onnx`
- 二次元 / 立绘 / 扁平素材：`isnet-anime.onnx`

## 构建与测试

```bash
cd helper
cargo test --offline
cargo build --release --offline
cp target/release/effectcraft-helper-mos-cutout ../dist/effectcraft-helper-mos-cutout
python3 ../tools/test_helper.py
```

## 目录结构

- `helper/src/cache.rs` — 永久 RLE 磁盘缓存 (`MCT1`)、原子写入、内存 LRU 与手动释放
- `helper/src/onnx_cutout.rs` — `MCT1` 常驻 Python ONNX worker 客户端、模型自动发现与兜底
- `helper/src/engine.rs` — 纯 Rust Alpha 精修、形态学收缩/扩张、羽化、仅边缘 Despill 与合成核心
- `helper/src/manifest.rs` — API 2 manifest 与 flat 参数解码
- `helper/src/i18n.json` / `helper/src/lang.rs` — 中英双语本地化
- `helper/src/main.rs` — EffectCraft 外部助手协议壳与 `input_at` 一键预缓存循环
- `tools/mos_cutout_worker.py` — CUDA/CPU 自适应常驻 ONNX 推理 worker
- `tools/test_helper.py` — 协议 + ONNX + 永久磁盘缓存 + 一键预缓存 + 手动释放 E2E 测试
