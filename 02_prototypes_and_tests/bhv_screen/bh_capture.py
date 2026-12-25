#!/usr/bin/env python3
"""
bh_capture.py - record your screen as EXACT screenshots (no video squeezing), for testing BHV.

Install once (in a Command Prompt):   pip install mss pillow
Run:                                  python bh_capture.py
  options:  --seconds 15     how long to record (default 15)
            --fps 5          screenshots per second (default 5)
            --size 1024      crop a square-ish area this wide around the CENTER of your screen (default 1024x768)
            --full           record the whole screen instead (bigger file)

It counts down 3 seconds, then records. Do normal things while it records: type, scroll, open a menu,
move the mouse. When it finishes it makes ONE zip file next to this program. Send me that zip.
"""
import argparse
import io
import os
import sys
import time
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    try:
        import mss
        from PIL import Image
    except ImportError:
        print("Missing parts. In a Command Prompt type:   pip install mss pillow")
        sys.exit(1)

    with mss.mss() as sct:
        mon = sct.monitors[1]                                     # your main screen
        if a.full:
            box = dict(left=mon["left"], top=mon["top"], width=mon["width"], height=mon["height"])
        else:
            w = min(a.size, mon["width"]) // 8 * 8
            h = min(a.size * 3 // 4, mon["height"]) // 8 * 8
            box = dict(left=mon["left"] + (mon["width"] - w) // 2, top=mon["top"] + (mon["height"] - h) // 2,
                       width=w, height=h)
        name = time.strftime("bh_capture_%Y%m%d_%H%M%S.zip")
        frames = int(a.seconds * a.fps)
        print(f"Recording {box['width']}x{box['height']} from the middle of your screen, {frames} screenshots "
              f"over {a.seconds:.0f} s." if not a.full else f"Recording the whole screen, {frames} screenshots.")
        for i in (3, 2, 1):
            print(f"  starting in {i}...")
            time.sleep(1)
        print("  RECORDING - type, scroll, move the mouse...")
        times = []
        with zipfile.ZipFile(name, "w", zipfile.ZIP_STORED) as z:
            t0 = time.time()
            for f in range(frames):
                target = t0 + f / a.fps
                while time.time() < target:
                    time.sleep(0.002)
                shot = sct.grab(box)
                times.append(time.time() - t0)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                buf = io.BytesIO()
                img.save(buf, "PNG", compress_level=1)            # PNG = exact, nothing lost
                z.writestr(f"frame_{f:04d}.png", buf.getvalue())
                if f % int(max(1, a.fps)) == 0:
                    print(f"  {f + 1}/{frames}", end="\r", flush=True)
            z.writestr("info.txt", f"size {box['width']}x{box['height']}\nfps asked {a.fps}\n"
                                   f"frame times (s): {' '.join(f'{t:.3f}' for t in times)}\n")
        late = sum(1 for f, t in enumerate(times) if t - f / a.fps > 1 / a.fps)
        print(f"\nDone: {name}  ({os.path.getsize(name) / 1e6:.1f} MB, {frames} screenshots"
              f"{f', {late} were late (your PC was busy - that is OK)' if late else ''})")
        print("Send me that zip file.")


if __name__ == "__main__":
    main()
