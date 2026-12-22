#!/usr/bin/env python3
"""bhi_view.py - double-click viewer for .bhi pictures (desktop, Python + tkinter, which comes with Python).

  python bhi_view.py photo.bhi            open one picture
  python bhi_view.py                      pick a file
  python bhi_view.py photo.bhi --thumb out.png 256     make a thumbnail (for file managers / BH OS)

Windows "open with": right-click a .bhi -> Open with -> Choose another app -> More apps -> Look for another app ->
pick bhi_view.bat (in this folder). Tick "Always use this app". From then on a double-click opens it.
Keys: + / - zoom, 0 fit, F show where BH fixed pixels, S save as PNG, Esc close.
The window title and the bar at the bottom show the file's promise. Unknown strips are grey checkers, never guesses.
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhi2  # noqa: E402


def load(path):
    px, known, info = bhi2.decode(open(path, "rb").read())
    return bhi2.grey_unknown(px, known), info


def thumb(path, out, size):
    px, info = load(path)
    im = Image.fromarray(px); im.thumbnail((size, size)); im.save(out)


def main(argv):
    if "--thumb" in argv:
        i = argv.index("--thumb")
        thumb(argv[0], argv[i + 1], int(argv[i + 2]) if len(argv) > i + 2 else 256)
        return 0
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk
    root = tk.Tk()
    path = argv[0] if argv else filedialog.askopenfilename(filetypes=[("BH pictures", "*.bhi"), ("all", "*.*")])
    if not path:
        return 0
    try:
        px, info = load(path)
    except Exception as e:  # refused files: say why, never show a wrong picture
        messagebox.showerror("BHI Viewer", f"{os.path.basename(path)} was not shown:\n{e}")
        return 1
    fixed = None
    try:
        raw, known, _ = bhi2.decode(open(path, "rb").read())
    except Exception:
        raw = None
    state = {"zoom": 0, "fix": False, "img": None}
    root.title(f"{os.path.basename(path)} - {info.get('promise', '')}")
    canvas = tk.Canvas(root, bg="#20242b", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    bar = tk.Label(root, anchor="w", padx=8, bg="#14171c", fg="#e6e9ee",
                   text=f"{info.get('promise', '')}" + (f"   |   {info['look']}" if info.get("look") else "") +
                        (f"   |   LOST strips {info['lost_strips']} shown grey" if info.get("lost_strips") else ""))
    bar.pack(fill="x")
    h, w = px.shape[:2]
    root.geometry(f"{min(1400, max(480, w))}x{min(900, max(360, h + 30))}")

    def redraw(_=None):
        cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        z = state["zoom"] or min(cw / w, ch / h)
        show = px
        if state["fix"] and fixed is not None:
            g = (px.astype(np.float32).mean(2) if px.ndim == 3 else px.astype(np.float32)) * 0.55 + 40
            show = np.stack([g] * 3, 2).astype(np.uint8); show[fixed] = (217, 129, 26)
        im = Image.fromarray(show).resize((max(1, int(w * z)), max(1, int(h * z))),
                                          Image.NEAREST if z >= 1 else Image.LANCZOS)
        state["img"] = ImageTk.PhotoImage(im)
        canvas.delete("all"); canvas.create_image(cw // 2, ch // 2, image=state["img"])

    def key(e):
        k = e.keysym.lower()
        if k in ("plus", "equal", "kp_add"):
            state["zoom"] = min(16, (state["zoom"] or 1) * 2)
        elif k in ("minus", "kp_subtract"):
            state["zoom"] = max(0.125, (state["zoom"] or 1) / 2)
        elif k == "0":
            state["zoom"] = 0
        elif k == "f":
            state["fix"] = not state["fix"]
        elif k == "s":
            out = filedialog.asksaveasfilename(defaultextension=".png", initialfile=os.path.splitext(os.path.basename(path))[0] + ".png")
            if out:
                Image.fromarray(px).save(out)
        elif k == "escape":
            root.destroy(); return
        redraw()

    # where the promise layer changed pixels (needs the base): recompute cheaply from the file
    try:
        import struct
        chunks, _ = bhi2.read_chunks(open(path, "rb").read())
        d = {k: v for k, v, ok in chunks if ok and k != "STRP"}
        hd = struct.unpack(">IIBBBHHBB", d["HEAD"])
        if hd[7] == 1 and hd[8] == 0:          # wavelet base, no teacher/grain: fixes = where final != base
            import bhcore as B
            bd = d["BASE"]; levels, rho, qv, ns = struct.unpack(">BbBB", bd[:4])
            steps = np.frombuffer(bd[4:4 + 2 * ns], ">u2").astype(np.int32)
            base = B.wavelet_decode(bd[4 + 2 * ns:], raw.shape, steps, levels, rho)
            fixed = (base != raw).reshape(h, w, -1).any(2)
    except Exception:
        fixed = None
    canvas.bind("<Configure>", redraw)
    root.bind("<Key>", key)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
