#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS

"""End-to-end test for effectcraft-helper-mos-cutout (`mos.cutout`).

Tests:
  1. Handshake & describe (API 2, 17 flat slots, 2 text slots)
  2. First render runs ONNX cutout (or fallback) and persists permanent `.mct` cache
  3. Fresh helper process hits permanent disk cache (CacheStatus badge turns cyan)
  4. `cache_mode = 1` (PreCacheAll) scans neighbor frames via `input_at` and caches them
  5. `cache_mode = 3` (ClearAll) manually releases all `.mct` cache files
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

MAGIC = "@ec-helper "
HELPER_BIN = "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_抠像/dist/effectcraft-helper-mos-cutout"


def make_test_frame(w: int, h: int, cx: float, cy: float, color=(0.95, 0.25, 0.25)) -> bytes:
    """Solid bright green background with a centered colored subject disk."""
    buf = bytearray(w * h * 4 * 4)
    rad = min(w, h) * 0.28
    for y in range(h):
        for x in range(w):
            dx = x - cx
            dy = y - cy
            if dx * dx + dy * dy <= rad * rad:
                r, g, b = color
            else:
                r, g, b = (0.05, 0.92, 0.12)
            struct.pack_into("<4f", buf, (y * w + x) * 16, r, g, b, 1.0)
    return bytes(buf)


def send(proc, obj):
    proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
    proc.stdin.flush()


def recv(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("helper closed stdout unexpectedly")
        s = line.decode("utf-8", errors="replace").strip()
        if s.startswith(MAGIC):
            return json.loads(s[len(MAGIC):])


def default_flat(cache_mode=1, precache_enable=0, clear_cache=0, output_mode=0, precache_radius=3, cutout_mode=0):
    return [
        float(precache_enable), # 0: precache_enable (TOP!)
        float(cache_mode),      # 1: cache_mode (0=AutoCache, 1=CustomPermanent)
        float(precache_radius), # 2: precache_radius
        float(clear_cache),     # 3: clear_cache
        float(cutout_mode),     # 4: cutout_mode (0=ChromaScreen, 1=NormalVideo)
        0.0,                    # 5: model_preset (Auto)
        6.0,                    # 6: edge_band
        90.0,                   # 7: edge_key_strength
        1.0,                    # 8: hole_punch
        0.68,                   # 9: hole_threshold
        1.0,                    # 10: lock_interior
        0.0,                    # 11: edge_shift
        0.5,                    # 12: edge_feather
        0.04,                   # 13: black_clip
        0.85,                   # 14: white_clip
        1.0,                    # 15: gamma
        0.0,                    # 16: invert_matte
        0.0,                    # 17: despill_mode (Auto)
        90.0,                   # 18: despill_strength
        0.0, 1.0, 0.0, 1.0,     # 19..22: bg_color RGBA
        float(output_mode),     # 23: output_mode
        100.0,                  # 24: mix
    ]


def start_helper(frames_path: str):
    proc = subprocess.Popen(
        [HELPER_BIN],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    send(proc, {"op": "hello", "version": 1, "frames": frames_path})
    rep = recv(proc)
    assert rep["op"] == "hello", f"bad hello: {rep}"
    return proc


def stop_helper(proc):
    try:
        send(proc, {"op": "shutdown"})
    except Exception:
        pass
    proc.wait(timeout=5)


def main():
    tmp = tempfile.mkdtemp(prefix="mos_cutout_e2e_")
    cache_dir = os.path.join(tmp, "cache")
    frames_path = os.path.join(tmp, "frames.bin")
    w, h = 128, 128
    frame_bytes = w * h * 16
    f0 = make_test_frame(w, h, w * 0.5, h * 0.5)
    f1 = make_test_frame(w, h, w * 0.45, h * 0.5, color=(0.95, 0.95, 0.95))
    f2 = make_test_frame(w, h, w * 0.55, h * 0.5, color=(0.15, 0.45, 0.95))

    with open(frames_path, "wb") as fh:
        fh.write(f0)
        fh.write(f1)
        fh.write(f2)

    try:
        # 1. Handshake & describe
        p1 = start_helper(frames_path)
        send(p1, {"op": "describe"})
        desc = recv(p1)
        m = desc["effects"][0]["manifest"]
        assert desc["op"] == "effects" and m["id"] == "mos.cutout"
        print("[OK] describe:", m["name"], m["version"])

        # 2. First render (populates permanent disk cache)
        send(p1, {
            "op": "render",
            "effect": "mos.cutout",
            "instance": 1,
            "time": 0.0,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0, 0], "scale": 1.0},
            "layer_size": [w, h],
            "flat": default_flat(cache_mode=1, output_mode=4),
            "texts": [cache_dir, ""],
            "frame_rate": 30.0,
        })
        rep = recv(p1)
        assert rep["op"] == "done", f"render 1 failed: {rep}"
        mct_files = [f for f in os.listdir(cache_dir) if f.endswith(".mct")]
        assert len(mct_files) >= 1, "expected persistent .mct cache file"
        first_sz = os.path.getsize(os.path.join(cache_dir, mct_files[0]))
        print(f"[OK] first render persisted {len(mct_files)} .mct file(s) ({first_sz} bytes)")
        stop_helper(p1)

        # 3. Restore original pixels and start a brand-new helper process -> MUST hit disk cache!
        with open(frames_path, "r+b") as fh:
            fh.seek(0)
            fh.write(f0)
        p2 = start_helper(frames_path)
        send(p2, {
            "op": "render",
            "effect": "mos.cutout",
            "instance": 2,
            "time": 0.0,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0, 0], "scale": 1.0},
            "layer_size": [w, h],
            "flat": default_flat(cache_mode=1, output_mode=4), # CustomPermanent -> DiskHit badge
            "texts": [cache_dir, ""],
            "frame_rate": 30.0,
        })
        rep = recv(p2)
        assert rep["op"] == "done", f"disk hit render failed: {rep}"
        with open(frames_path, "rb") as fh:
            out0 = fh.read(frame_bytes)
        # Badge at top-left should be cyan (DiskHit: ~[0.16, 0.78, 0.98]).
        bx = max(4, min(18, min(w, h) // 48)) + 2
        br, bg, bb, ba = struct.unpack_from("<4f", out0, (bx * w + bx) * 16)
        assert bg > 0.7 and bb > 0.9 and br < 0.3, f"expected cyan DiskHit badge, got {(br, bg, bb, ba)}"
        print(f"[OK] fresh process hit permanent disk cache (badge RGB=({br:.2f}, {bg:.2f}, {bb:.2f}))")

        # 4. One-click PreCache toggle via input_at + progress HUD & status JSON
        with open(frames_path, "r+b") as fh:
            fh.seek(0)
            fh.write(f0)
        send(p2, {
            "op": "render",
            "effect": "mos.cutout",
            "instance": 3,
            "time": 0.0,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0, 0], "scale": 1.0},
            "layer_size": [w, h],
            "flat": default_flat(cache_mode=1, precache_enable=1, output_mode=0),
            "texts": [cache_dir, ""],
            "frame_rate": 30.0,
            "frame_range": [0.0, 2.0 / 30.0],
        })
        asked = 0
        progress_msgs = []
        while True:
            msg = recv(p2)
            if msg["op"] == "input_at":
                asked += 1
                off = frame_bytes if asked == 1 else frame_bytes * 2
                send(p2, {"op": "image", "image": {"offset": off, "width": w, "height": h, "origin": [0, 0], "scale": 1.0}})
            elif msg["op"] == "progress":
                progress_msgs.append(msg)
                assert msg["instance"] == 3 and msg["total"] == 3
            elif msg["op"] == "done":
                break
            else:
                raise AssertionError(f"unexpected msg: {msg}")
        mct_files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".mct"))
        status_path = os.path.join(cache_dir, "precache_status.json")
        assert asked == 2, f"expected 2 input_at requests, got {asked}"
        assert len(progress_msgs) == 3, f"expected 3 progress messages, got {len(progress_msgs)}"
        assert progress_msgs[-1]["done"] == 3
        assert len(mct_files) == 3, f"expected 3 cached frames, got {len(mct_files)}"
        assert os.path.isfile(status_path), "expected precache_status.json"
        st = json.load(open(status_path))
        assert st["done"] == 3 and st["total"] == 3 and st["percent"] == 100.0
        print(f"[OK] PreCache toggle emitted {len(progress_msgs)} native progress msgs -> {len(mct_files)} .mct files, {st['percent']}%")

        # 5. Manual release (ClearAll)
        send(p2, {
            "op": "render",
            "effect": "mos.cutout",
            "instance": 4,
            "time": 0.0,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0, 0], "scale": 1.0},
            "layer_size": [w, h],
            "flat": default_flat(cache_mode=1, clear_cache=1, output_mode=4),
            "texts": [cache_dir, ""],
            "frame_rate": 30.0,
        })
        rep = recv(p2)
        assert rep["op"] == "done"
        left = [f for f in os.listdir(cache_dir) if f.endswith(".mct")]
        assert len(left) == 0, f"expected 0 .mct files after ClearAll, got {left}"
        print("[OK] ClearAll manually released all permanent cache files")
        stop_helper(p2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("ALL E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
