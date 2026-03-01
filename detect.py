import time
import threading
import numpy as np
import sounddevice as sd

# ---- Tune these ----
DEVICE_HINT = "H2"        # input device hint

BLOCK_MS = 100
BAND = (600, 3000)

FREEZE_Z = 2.5            # stop learning baseline when z exceeds this
TRIGGER_Z = 2.0           # trigger threshold
HOLD_SEC = 1.0
COOLDOWN_SEC = 30.0

WARMUP_SEC = 5.0
DEBUG_EVERY = 10          # set 0 to disable debug prints
# --------------------


def pick_input_device():
    devices = sd.query_devices()
    matches = [(i, d) for i, d in enumerate(devices)
               if d["max_input_channels"] > 0 and DEVICE_HINT.lower() in d["name"].lower()]
    if not matches:
        raise RuntimeError(
            f"No input device matching '{DEVICE_HINT}'. Available:\n" +
            "\n".join(f"{i}: {d['name']}" for i, d in enumerate(devices) if d["max_input_channels"] > 0)
        )
    return matches[0][0], matches[0][1]["name"]


def pick_output_device(exclude_hint="H2"):
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_output_channels"] > 0 and exclude_hint.lower() not in d["name"].lower():
            return i, d["name"]
    raise RuntimeError("No suitable output device found")


def band_energy(x, rate):
    w = np.hanning(len(x))
    xf = np.fft.rfft(x * w)
    mag = np.abs(xf)
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)

    lo, hi = BAND
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0

    band = mag[mask]
    return float(np.mean(band))


def play_beep(rate=44100, freq=1200, duration=0.15, volume=0.2):
    t = np.linspace(0, duration, int(rate * duration), False)
    beep = volume * np.sin(2 * np.pi * freq * t)

    fade = int(0.01 * rate)
    beep[:fade] *= np.linspace(0, 1, fade)
    beep[-fade:] *= np.linspace(1, 0, fade)

    sd.play(beep.astype(np.float32), rate, device=OUT_DEV_IDX, blocking=False)


def beep_async():
    threading.Thread(target=play_beep, daemon=True).start()


def main():
    global OUT_DEV_IDX

    in_dev_idx, in_dev_name = pick_input_device()
    OUT_DEV_IDX, OUT_DEV_NAME = pick_output_device()

    in_dev = sd.query_devices(in_dev_idx)
    RATE = int(in_dev["default_samplerate"])

    block = int(RATE * BLOCK_MS / 1000)
    hold_blocks = max(1, int(HOLD_SEC / (BLOCK_MS / 1000)))
    warmup_blocks = max(1, int(WARMUP_SEC / (BLOCK_MS / 1000)))

    print(f"Using input device  {in_dev_idx}: {in_dev_name}")
    print(f"Using output device {OUT_DEV_IDX}: {OUT_DEV_NAME}")
    print(f"Samplerate: {RATE} Hz | Block: {block} frames")
    print(f"Warmup: {warmup_blocks} blocks | Hold: {hold_blocks} blocks")
    print(f"Band: {BAND} | FREEZE_Z={FREEZE_Z} | TRIGGER_Z={TRIGGER_Z}")

    # rolling baseline stats (Welford)
    mean, m2, n = 0.0, 0.0, 0
    consecutive = 0
    last_fire = 0.0
    block_count = 0

    def update_baseline(v):
        nonlocal mean, m2, n
        n += 1
        delta = v - mean
        mean += delta / n
        delta2 = v - mean
        m2 += delta * delta2

    def callback(indata, frames, time_info, status):
        nonlocal consecutive, last_fire, block_count, mean, m2, n

        block_count += 1

        if status:
            print("Audio status:", status)

        x = indata[:, 0].astype(np.float32)
        e = band_energy(x, RATE)

        var = (m2 / (n - 1)) if n > 1 else 1.0
        std = np.sqrt(var) if var > 1e-12 else 1.0
        z = (e - mean) / std

        in_warmup = block_count <= warmup_blocks

        if in_warmup or (z < FREEZE_Z):
            update_baseline(e)
            var = (m2 / (n - 1)) if n > 1 else 1.0
            std = np.sqrt(var) if var > 1e-12 else 1.0
            z = (e - mean) / std

        if not in_warmup and z >= TRIGGER_Z:
            consecutive += 1
        else:
            consecutive = 0

        if DEBUG_EVERY and (block_count % DEBUG_EVERY) == 0:
            ts = time.strftime("%H:%M:%S")
            rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
            print(f"[{ts}] e={e:.3g} mean={mean:.3g} std={std:.3g} z={z:.2f} rms={rms:.3g}"
                  f"{' (warmup)' if in_warmup else ''}")

        now = time.time()
        if consecutive >= hold_blocks and (now - last_fire) >= COOLDOWN_SEC:
            last_fire = now
            ts = time.strftime("%F %T")
            print(f"[{ts}] EVENT (z={z:.2f})")
            beep_async()

    with sd.InputStream(
        device=in_dev_idx,
        channels=1,
        samplerate=RATE,
        blocksize=block,
        dtype="float32",
        callback=callback,
    ):
        print("Listening... Ctrl+C to stop.")
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
