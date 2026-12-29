#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS

"""End-to-end test for effectcraft-helper-mos-cutout (`mos.cutout` v1.7.0).

Tests:
  1. Handshake & describe (API 2, custom_ui=true, cache_bar at top)
  2. First render persists permanent `.mct` cache
  3. Fresh helper process hits permanent disk cache (DiskHit badge)
  4. `ui_draw` returns interactive buttons + progress bar ops
  5. Clicking Start button via `ui_event` triggers one-shot `precache_trigger` -> emits native `op: "progress"`
  6. Clicking Clear button via `ui_event` removes all `.mct` cache files
"""

import json
import os
import shutil
import struct
import subprocess
import tempfile

MAGIC = "@ec-helper "
HELPER_BIN = "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_抠像/dist/effectcraft-helper-mos-cutout"


def make_test_frame(w: int, h: int, cx: float, cy: float, color=(0.95, 0.25, 0.25)) -> bytes:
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


def default_flat(cache_mode=1, output_mode=0, precache_radius=3, cutout_mode=0):
    return [
        float(cache_mode),      # 0: cache_mode (0=AutoCache, 1=CustomPermanent)
        float(precache_radius), # 1: precache_radius
        float(cutout_mode),     # 2: cutout_mode (0=ChromaScreen, 1=NormalVideo)
        0.0,                    # 3: model_preset (Auto)
        6.0,                    # 4: edge_band
        90.0,                   # 5: edge_key_strength
        1.0,                    # 6: hole_punch
        0.68,                   # 7: hole_threshold
        1.0,                    # 8: lock_interior
        0.0,                    # 9: edge_shift
        0.5,                    # 10: edge_feather
        0.04,                   # 11: black_clip
        0.85,                   # 12: white_clip
        1.0,                    # 13: gamma
        0.0,                    # 14: invert_matte
        0.0,                    # 15: despill_mode (Auto)
        90.0,                   # 16: despill_strength
        0.0, 1.0, 0.0, 1.0,     # 17..20: bg_color RGBA
        float(output_mode),     # 21: output_mode
        100.0,                  # 22: mix
    ]


def texts(cache_dir: str, trigger: str = "", model_path: str = ""):
    return ["", trigger, cache_dir, model_path]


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
        p1 = start_helper(frames_path)
        send(p1, {"op": "describe"})
        desc = recv(p1)
        eff = desc["effects"][0]
        m = eff["manifest"]
        assert desc["op"] == "effects" and m["id"] == "mos.cutout"
        assert eff.get("custom_ui") is True, "expected custom_ui=true"
        assert m["params"][0]["id"] == "cache_bar", "expected cache_bar at top"
        print("[OK] describe:", m["name"], m["version"], "top_param=", m["params"][0]["id"])

        # 2. First render populates permanent disk cache
        send(p1, {
            "op": "render",
            "effect": "mos.cutout",
            "instance": 1,
            "time": 0.0,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0, 0], "scale": 1.0},
            "layer_size": [w, h],
            "flat": default_flat(cache_mode=1, output_mode=4),
            "texts": texts(cache_dir),
            "frame_rate": 30.0,
        })
        assert recv(p1)["op"] == "done"
        mct_files = [f for f in os.listdir(cache_dir) if f.endswith(".mct")]
        assert len(mct_files) >= 1
        print(f"[OK] first render persisted {len(mct_files)} .mct file(s)")
        stop_helper(p1)

        # 3. Fresh process hits permanent disk cache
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
            "flat": default_flat(cache_mode=1, output_mode=4),
            "texts": texts(cache_dir),
            "frame_rate": 30.0,
        })
        assert recv(p2)["op"] == "done"
        with open(frames_path, "rb") as fh:
            out0 = fh.read(frame_bytes)
        bx = max(4, min(18, min(w, h) // 48)) + 2
        br, bg, bb, ba = struct.unpack_from("<4f", out0, (bx * w + bx) * 16)
        assert bg > 0.7 and bb > 0.9 and br < 0.3, f"expected cyan DiskHit badge, got {(br, bg, bb, ba)}"
        print(f"[OK] fresh process hit permanent disk cache (badge RGB=({br:.2f}, {bg:.2f}, {bb:.2f}))")

        # 4. ui_draw returns buttons & progress bar
        send(p2, {
            "op": "ui_draw",
            "effect": "mos.cutout",
            "param_id": "cache_bar",
            "time": 0.0,
            "size": [300.0, 62.0],
            "state": "",
            "flat": default_flat(cache_mode=1),
            "texts": texts(cache_dir),
        })
        ui_rep = recv(p2)
        assert ui_rep["op"] == "ui_draw" and len(ui_rep["ops"]) >= 6
        print(f"[OK] ui_draw returned {len(ui_rep['ops'])} draw ops")

        # 5. Clicking Start button emits setParams with cache_mode=1 + precache_trigger nonce
        send(p2, {
            "op": "ui_event",
            "effect": "mos.cutout",
            "param_id": "cache_bar",
            "time": 0.0,
            "state": "",
            "event": {"kind": "down", "x": 60.0, "y": 14.0, "width": 300.0, "height": 62.0},
            "flat": default_flat(cache_mode=0),
            "texts": texts(cache_dir),
        })
        ev_rep = recv(p2)
        assert ev_rep["op"] == "ui_event"
        sp = {item["id"]: item["value"] for item in ev_rep["response"]["setParams"]}
        assert sp["cache_mode"] == 1 and str(sp["precache_trigger"]).startswith("run-")
        trig = sp["precache_trigger"]
        print(f"[OK] clicking Start emitted trigger={trig}")

        # 6. Triggered render scans neighbors and emits native progress messages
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
            "flat": default_flat(cache_mode=1, output_mode=0),
            "texts": texts(cache_dir, trigger=trig),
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
            elif msg["op"] == "done":
                break
            else:
                raise AssertionError(f"unexpected msg: {msg}")
        assert asked == 2 and len(progress_msgs) == 3 and progress_msgs[-1]["done"] == 3
        print(f"[OK] Start button triggered 3 native progress msgs -> {len(os.listdir(cache_dir))} files")

        # 7. Clicking Clear button deletes all .mct cache files
        send(p2, {
            "op": "ui_event",
            "effect": "mos.cutout",
            "param_id": "cache_bar",
            "time": 0.0,
            "state": "",
            "event": {"kind": "down", "x": 260.0, "y": 14.0, "width": 300.0, "height": 62.0},
            "flat": default_flat(cache_mode=1),
            "texts": texts(cache_dir, trigger=trig),
        })
        cl_rep = recv(p2)
        assert cl_rep["op"] == "ui_event"
        left = [f for f in os.listdir(cache_dir) if f.endswith(".mct")]
        assert len(left) == 0, f"expected 0 .mct files after clear click, got {left}"
        print("[OK] clicking Clear button released all permanent cache files")
        stop_helper(p2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("ALL E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
