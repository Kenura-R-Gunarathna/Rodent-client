#!/usr/bin/env python3
"""
Offline tests for sharing the Pi's camera and modem with another program (the diagnosis
console) without stopping Rodent-client. No camera, no modem, no server.

Two small mechanisms, both OFF unless configured, so a device that does not run the console
behaves exactly as before:

  * `preview_path` — the recorder keeps owning the camera and also writes its newest frame as a
    small JPEG for others to read.
  * `modem_lock_path` — the uploader holds an flock only while it is working, so another program
    can use the modem in the gaps. A wedged other program must never stall an upload.

Usage:
    python3 test_shared_hardware.py
"""

import logging
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

# recorder/uploader open /var/log/monitoring-pipeline.log when imported; keep this test independent
# of whether that path is writable on the machine running it.
logging.FileHandler = lambda *a, **k: logging.NullHandler()

# Stub pyserial before importing the uploader so this runs off-device.
if 'serial' not in sys.modules:
    _fake = types.ModuleType('serial')
    _fake.Serial = lambda *a, **k: types.SimpleNamespace(is_open=True, close=lambda: None)
    sys.modules['serial'] = _fake

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    from PIL import Image
except ImportError as e:                      # pragma: no cover - environment-dependent
    # Exit 77 = "could not run", reported separately from a failure by the build script.
    print(f"SKIP  shared hardware tests: {e}")
    sys.exit(77)

import recorder
import uploader

failures = []


def check(name, cond, detail=''):
    if cond:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name} {detail}")
        failures.append(name)


tmp = Path(tempfile.mkdtemp(prefix='shared-hw-'))

# ── ModemLock ───────────────────────────────────────────────────────────────────────────────

# Disabled (empty path) is a pure no-op: nothing is created, nothing blocks.
with uploader.ModemLock(''):
    pass
check("lock: empty path is a no-op", True)

# Mutual exclusion: while A holds the lock, B waits and only gets in after A leaves.
lock_path = str(tmp / 'modem.lock')
events = []


def holder():
    with uploader.ModemLock(lock_path):
        events.append('A in')
        time.sleep(0.6)
        events.append('A out')


def waiter():
    time.sleep(0.15)                        # let A take it first
    with uploader.ModemLock(lock_path, wait_s=5):
        events.append('B in')


ta, tb = threading.Thread(target=holder), threading.Thread(target=waiter)
ta.start(); tb.start(); ta.join(); tb.join()
check("lock: a second holder waits for the first", events == ['A in', 'A out', 'B in'], str(events))

# A wedged other program must not stall the uploader: it proceeds after wait_s, without the lock.
done = []


def wedged():
    with uploader.ModemLock(lock_path):
        done.append('held')
        time.sleep(1.2)


tw = threading.Thread(target=wedged)
tw.start()
time.sleep(0.2)
t0 = time.time()
lk = uploader.ModemLock(lock_path, wait_s=0.4)
with lk:
    waited = time.time() - t0
    check("lock: gives up after wait_s instead of stalling", 0.3 <= waited < 1.0, f"waited {waited:.2f}s")
    check("lock: proceeding without it leaves no lock held", lk._fd is None)
tw.join()

# Released even if the work raises.
try:
    with uploader.ModemLock(lock_path):
        raise RuntimeError("boom")
except RuntimeError:
    pass
t0 = time.time()
with uploader.ModemLock(lock_path, wait_s=1.0) as again:
    check("lock: released when the work raises", again._fd is not None and time.time() - t0 < 0.5)

# An unusable path (parent is a file) degrades to "no lock", never an exception.
blocker = tmp / 'afile'
blocker.write_text('x')
with uploader.ModemLock(str(blocker / 'sub' / 'modem.lock')) as bad:
    check("lock: unusable path degrades to no lock", bad._fd is None)

# ── Camera preview ──────────────────────────────────────────────────────────────────────────

W, H = 640, 360
yuv = np.random.randint(0, 255, (H * 3 // 2, W), dtype=np.uint8)   # YUV420: Y plane + chroma rows
preview = tmp / 'run' / 'preview.jpg'

cs = recorder.CameraStream(W, H, preview_path=str(preview), preview_interval=0.5)
cs._maybe_write_preview(yuv)
ok = preview.exists()
check("preview: written to the configured path (parent created)", ok)
if ok:
    im = Image.open(preview)
    check("preview: grayscale JPEG of the luma plane at full size", im.format == 'JPEG' and im.mode == 'L' and im.size == (W, H), f"{im.format} {im.mode} {im.size}")
    check("preview: world-readable, no temp file left", (preview.stat().st_mode & 0o044) == 0o044 and not (tmp / 'run' / 'preview.jpg.tmp').exists())

    first = preview.stat().st_mtime_ns
    cs._maybe_write_preview(yuv)
    check("preview: throttled to preview_interval", preview.stat().st_mtime_ns == first)
    time.sleep(0.6)
    cs._maybe_write_preview(yuv)
    check("preview: rewritten after the interval", preview.stat().st_mtime_ns != first)

off = tmp / 'off.jpg'
recorder.CameraStream(W, H)._maybe_write_preview(yuv)
check("preview: disabled by default (no path, no file)", not off.exists())

broken = recorder.CameraStream(W, H, preview_path=str(blocker / 'x' / 'p.jpg'), preview_interval=0.2)
try:
    broken._maybe_write_preview(yuv)
    check("preview: a write failure never raises into the capture loop", True)
except Exception as e:                        # pragma: no cover
    check("preview: a write failure never raises into the capture loop", False, str(e))

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("all shared-hardware tests passed")
