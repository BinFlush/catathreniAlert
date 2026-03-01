import time
import os
import queue
import shutil
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
from collections import deque

# ---- Config ----
DEVICE_HINT = "H2"

RATE = None  # will follow device default
BLOCK_MS = 100

PRE_SEC = 2.0
POST_SEC = 2.0

RMS_THRESHOLD = 0.01      # tune after observing logs
COOLDOWN_SEC = 3.0

OUT_DIR = "captures"
MIN_FREE_GB = 1.0
# ----------------


def pick_input_device():
    devices = sd.query_devices()
    matches = [(i, d) for i, d in enumerate(devices)
               if d["max_input_channels"] > 0 and DEVICE_HINT.lower() in d["name"].lower()]
    if not matches:
        raise RuntimeError("Input device not found")
    return matches[0][0], matches[0][1]["name"]


def disk_ok():
    total, used, free = shutil.disk_usage("/")
    return free / (1024**3) >= MIN_FREE_GB


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    dev_idx, dev_name = pick_input_device()
    dev = sd.query_devices(dev_idx)

    global RATE
    RATE = int(dev["default_samplerate"])
    block = int(RATE * BLOCK_MS / 1000)

    pre_blocks = int(PRE_SEC * 1000 / BLOCK_MS)
    post_blocks = int(POST_SEC * 1000 / BLOCK_MS)

    print(f"Device: {dev_name}")
    print(f"Samplerate: {RATE} | block={block}")
    print(f"Pre={PRE_SEC}s Post={POST_SEC}s")
    print(f"RMS threshold={RMS_THRESHOLD}")

    ring = deque(maxlen=pre_blocks)
    recording = False
    post_count = 0
    last_event = 0
    capture = []

    def callback(indata, frames, time_info, status):
        nonlocal recording, post_count, last_event, capture

        x = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)

        ring.append(x)

        if recording:
            capture.append(x)

            if rms < RMS_THRESHOLD:
                post_count += 1
            else:
                post_count = 0

            if post_count >= post_blocks:
                recording = False
                post_count = 0

                if disk_ok():
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    fname = os.path.join(OUT_DIR, f"{ts}.wav")
                    audio = np.concatenate(capture)
                    sf.write(fname, audio, RATE)
                    print(f"[saved] {fname} ({len(audio)/RATE:.1f}s)")
                else:
                    print("[disk] low space, skipping save")

                capture = []

        else:
            if rms >= RMS_THRESHOLD and (time.time() - last_event) > COOLDOWN_SEC:
                last_event = time.time()
                recording = True
                capture = list(ring)  # include pre-roll
                print(f"[event] rms={rms:.4f}")

    with sd.InputStream(
        device=dev_idx,
        channels=1,
        samplerate=RATE,
        blocksize=block,
        dtype="float32",
        callback=callback,
    ):
        print("Collecting... Ctrl+C to stop")
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
