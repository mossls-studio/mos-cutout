#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS

"""Persistent binary-framed ONNX matting/cutout worker for `mos.cutout`.

Loads the selected ONNX model once and keeps the session warm across frames.
Automatically adapts input size and normalization for:
  - BiRefNet / BiRefNet-lite / RMBG-2.0 (ImageNet norm + sigmoid if logits)
  - IS-Net Anime / DIS (0.5/1.0 norm, 1024x1024)
  - U2Net / U2Netp (ImageNet norm, 320x320)
  - Generic single-input saliency/matting ONNX models

Protocol (little-endian):
  Request:  b"MCT1" + w(u32) + h(u32) + path_len(u32) + model_path(utf8) + rgb_u8(w*h*3)
  Response: status(u32, 0=ok) + out_w(u32) + out_h(u32) + alpha_f32(out_w*out_h*4)
"""

import os
import struct
import sys
import numpy as np
import onnxruntime as ort

# Keep stdout strictly clean for binary protocol frames.
ort.set_default_logger_severity(3)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SESSIONS = {}


def get_session(model_path: str):
    sess = _SESSIONS.get(model_path)
    if sess is not None:
        return sess
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpus = os.cpu_count() or 4
    so.intra_op_num_threads = max(1, min(8, cpus))
    providers = []
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    _SESSIONS[model_path] = sess
    return sess


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def write_error(out, msg: str):
    data = msg.encode("utf-8", errors="replace")[:4096]
    out.write(struct.pack("<III", 1, len(data), 0))
    out.write(data)
    out.flush()


def pick_input_hw(sess, src_w: int, src_h: int, model_name: str):
    """Infer target (H, W) from ONNX input shape or model naming convention."""
    inp = sess.get_inputs()[0]
    shape = inp.shape
    if len(shape) == 4:
        sh, sw = shape[2], shape[3]
        if isinstance(sh, int) and isinstance(sw, int) and sh > 0 and sw > 0:
            return sh, sw
    low = model_name.lower()
    if "birefnet" in low or "rmbg" in low or "isnet" in low:
        return 1024, 1024
    if "modnet" in low:
        return 512, 512
    if "u2net" in low:
        return 320, 320
    # Dynamic fallback: clamp longest side to 1024 rounded to multiple of 32.
    long_side = max(src_w, src_h, 1)
    scale = min(1.0, 1024.0 / float(long_side))
    tw = max(32, int(round(src_w * scale / 32.0)) * 32)
    th = max(32, int(round(src_h * scale / 32.0)) * 32)
    return th, tw


def resize_rgb_bilinear(rgb_u8: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    """Pure-NumPy vectorized bilinear resize (zero extra dependency on Pillow/cv2)."""
    sh, sw, _ = rgb_u8.shape
    if sh == dst_h and sw == dst_w:
        return rgb_u8.astype(np.float32) * (1.0 / 255.0)

    ys = (np.arange(dst_h, dtype=np.float32) + 0.5) * (sh / float(dst_h)) - 0.5
    xs = (np.arange(dst_w, dtype=np.float32) + 0.5) * (sw / float(dst_w)) - 0.5
    ys = np.clip(ys, 0.0, sh - 1.0)
    xs = np.clip(xs, 0.0, sw - 1.0)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0).reshape(-1, 1, 1)
    wx = (xs - x0).reshape(1, -1, 1)

    img = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def normalize_rgb(img: np.ndarray, model_name: str) -> np.ndarray:
    low = model_name.lower()
    if "isnet" in low:
        return img - 0.5
    if "modnet" in low:
        return (img - 0.5) * 2.0
    if "u2net" in low:
        mx = float(img.max())
        if mx > 1e-6:
            img = img / mx
        return (img - IMAGENET_MEAN) / IMAGENET_STD
    # BiRefNet / RMBG-2.0 / generic
    return (img - IMAGENET_MEAN) / IMAGENET_STD


def extract_alpha(pred, model_name: str) -> np.ndarray:
    a = np.squeeze(pred).astype(np.float32, copy=False)
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise RuntimeError(f"unexpected cutout output shape {pred.shape}")
    low = model_name.lower()
    mn = float(np.nanmin(a))
    mx = float(np.nanmax(a))
    # BiRefNet / RMBG models may output raw logits outside [0, 1].
    if mn < -0.05 or mx > 1.05 or ("birefnet" in low and (mn < 0.0 or mx > 1.0)):
        a = 1.0 / (1.0 + np.exp(-np.clip(a, -40.0, 40.0)))
    elif "u2net" in low or "isnet" in low:
        span = mx - mn
        if span > 1e-6:
            a = (a - mn) / span
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(
        np.float32, copy=False
    )


def main():
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    while True:
        hdr = read_exact(inp, 16)
        if not hdr or len(hdr) < 16:
            break
        magic, w, h, plen = struct.unpack("<4sIII", hdr)
        if magic != b"MCT1" or w == 0 or h == 0 or w > 4096 or h > 4096 or plen > 4096:
            write_error(out, "bad request header")
            break
        path_bytes = read_exact(inp, plen)
        if len(path_bytes) < plen:
            break
        rgb_len = w * h * 3
        rgb_bytes = read_exact(inp, rgb_len)
        if len(rgb_bytes) < rgb_len:
            break
        model_path = path_bytes.decode("utf-8", errors="replace")
        model_name = os.path.basename(model_path)
        try:
            sess = get_session(model_path)
            arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
            th, tw = pick_input_hw(sess, w, h, model_name)
            img = resize_rgb_bilinear(arr, th, tw)
            img = normalize_rgb(img, model_name)
            chw = np.transpose(img, (2, 0, 1))[None, :, :, :].astype(np.float32, copy=False)
            in_name = sess.get_inputs()[0].name
            outputs = sess.run(None, {in_name: chw})
            # U2Net returns 7 outputs (d0..d6) where d0 is the fused matte; BiRefNet/ISNet return 1.
            pred = outputs[0] if "u2net" in model_name.lower() else outputs[-1]
            alpha = extract_alpha(pred, model_name)
            oh, ow = alpha.shape
            out.write(struct.pack("<III", 0, ow, oh))
            out.write(np.ascontiguousarray(alpha, dtype="<f4").tobytes())
            out.flush()
        except Exception as exc:
            write_error(out, str(exc))


if __name__ == "__main__":
    main()
