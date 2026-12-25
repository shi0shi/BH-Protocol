"""Make a tiny 5x7 pixel font (one byte per row, 5 bits used) from DejaVu Sans Mono Bold."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARS = " 0123456789.-:%+/ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def glyphs():
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 40)
    out = {}
    for ch in CHARS:
        im = Image.new("L", (40, 56), 0)
        ImageDraw.Draw(im).text((8, 2), ch, fill=255, font=f)
        a = np.asarray(im, np.float64)
        top, bot = 10, 40                                # cap height region of this font at size 40
        ys = np.nonzero(a.sum(1) > 0)[0]
        xs = np.nonzero(a.sum(0) > 0)[0]
        if len(xs) == 0:
            out[ch] = [0] * 7
            continue
        x0, x1 = xs[0], xs[-1] + 1
        cx = (x0 + x1) / 2
        box = a[top:bot + 1, int(cx - 12.5):int(cx + 12.5)]
        small = np.asarray(Image.fromarray(box.astype(np.uint8)).resize((5, 7), Image.BOX), np.float64)
        rows = [sum(1 << (4 - i) for i in range(5) if small[r, i] > 100) for r in range(7)]
        out[ch] = rows
    return out

if __name__ == "__main__":
    g = glyphs()
    for ch in "0123456789O2C%":
        print(ch)
        for r in g[ch]:
            print("  " + "".join("#" if r >> (4 - i) & 1 else "." for i in range(5)))
