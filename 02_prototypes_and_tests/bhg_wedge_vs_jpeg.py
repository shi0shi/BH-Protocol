#!/usr/bin/env python3
"""
bhg_wedge_vs_jpeg.py - wedge-cut BHG cells vs JPEG.

For each test image: JPEG size at the same quality as BHG wedges, plus where the
two cross over (the quality at which JPEG becomes smaller).
BHG cost here is the plain cell cost (every color = one 2-byte node, no
prediction or "Morse code" coding yet), so BHG still has room to shrink.

Needs bhg_shapes_test.py, bhg_hex_test.py, bhg_v3_photo.py in the same folder.
Run: python3 bhg_wedge_vs_jpeg.py
"""
import io

import numpy as np
from PIL import Image

from bhg_hex_test import load_images
from bhg_shapes_test import level_options, rd_tree, tally, psnr_from
from bhg_v3_photo import ref_curve

def jpeg_bytes_at(db, curve):
    ok = [b for b, p in curve if p >= db]
    return min(ok) if ok else None

def main():
    ims = load_images()
    for name, img in ims.items():
        H, W, _ = img.shape
        u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        jc = ref_curve(u8, "JPEG")
        png = io.BytesIO(); Image.fromarray(u8).save(png, "PNG", optimize=True)
        q90 = io.BytesIO(); Image.fromarray(u8).save(q90, "JPEG", quality=90)
        print(f"=== {name} ({W}x{H}) ===  raw {H * W * 3:,} B | PNG lossless {len(png.getvalue()):,} B | "
              f"JPEG q90 {len(q90.getvalue()):,} B")
        opts = level_options(img, "wedges")
        print(f"{'BHG wedges':>12}{'quality':>9} | {'JPEG same quality':>18} | {'BHG / JPEG':>10}")
        for lam in (8000, 4000, 2000, 1000, 500, 250, 120, 60, 30):
            D, R, _ = tally(opts, rd_tree(opts, lam), H, W)
            db, b = psnr_from(D, H, W), R / 8
            j = jpeg_bytes_at(db, jc)
            print(f"{b:>11,.0f}B{db:>7.1f}dB | {(f'{j:,} B' if j else 'never'):>18} | "
                  f"{(f'{b / j:.2f}x' if j else ''):>10}")
        print()
    print("BHG / JPEG below 1.00 = BHG smaller at the same quality.")

if __name__ == "__main__":
    main()
