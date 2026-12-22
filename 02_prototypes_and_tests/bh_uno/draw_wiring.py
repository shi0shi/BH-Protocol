#!/usr/bin/env python3
"""Draws step-by-step wiring pictures for the BH Uno demo (wiring_0 ... wiring_4 .png)."""
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = lambda n, b=False: ImageFont.truetype(BOLD if b else FONT, n)

W, H = 1600, 1200
S = 26                                   # breadboard hole spacing (px)
BX, BY = 560, 190                        # hole (column 1, row a)
ROWS = dict(a=0, b=1, c=2, d=3, e=4, f=7, g=8, h=9, i=10, j=11)
GRAY = (200, 200, 200)

def hole(col, row):
    return BX + (col - 1) * S, BY + ROWS[row] * S

RAIL_TOP_MINUS = BY - 2.3 * S
RAIL_BOT_MINUS = BY + 13.3 * S

# Uno header pins (x, y)
UX, UY = 60, 700                         # Uno board top-left
def uno_pins():
    p = {}
    top = ["SCL", "SDA", "AREF", "GND", "13", "12", "11", "10", "9", "8", None, "7", "6", "5", "4", "3", "2", "1", "0"]
    x = UX + 75
    for name in top:
        if name:
            p[name] = (x, UY + 22)
        x += 30
    bot = ["IOREF", "RST", "3V3", "5V", "GND2", "GND3", "VIN", None, "A0", "A1", "A2", "A3", "A4", "A5"]
    x = UX + 175
    for name in bot:
        if name:
            p[name] = (x, UY + 378)
        x += 30
    return p
PINS = uno_pins()

def draw_uno(d, highlight=()):
    d.rounded_rectangle([UX, UY, UX + 660, UY + 400], 22, fill=(0, 110, 150), outline=(0, 70, 100), width=3)
    d.rectangle([UX - 30, UY + 70, UX + 70, UY + 160], fill=(170, 170, 175), outline=(90, 90, 90), width=2)
    d.text((UX + 20, UY + 115), "USB", font=f(18, True), fill=(40, 40, 40), anchor="mm")
    d.rectangle([UX - 20, UY + 270, UX + 50, UY + 340], fill=(30, 30, 30))
    d.text((UX + 200, UY + 170), "ARDUINO UNO", font=f(34, True), fill="white")
    d.text((UX + 230, UY + 215), "(R3, CH340)", font=f(22), fill=(220, 240, 255))
    d.rectangle([UX + 60, UY + 8, UX + 90 + 30 * 18, UY + 36], fill=(25, 25, 25))
    d.rectangle([UX + 160, UY + 364, UX + 190 + 30 * 13, UY + 392], fill=(25, 25, 25))
    for name, (x, y) in PINS.items():
        hl = name in highlight
        d.rectangle([x - 7, y - 7, x + 7, y + 7], fill=(255, 220, 0) if hl else (70, 70, 70))
        lab = name.replace("GND2", "GND").replace("GND3", "GND")
        if lab in ("SCL", "SDA", "AREF", "IOREF", "RST", "3V3", "VIN"):
            lab = "·"
        tf = f(17 if hl else 14, hl)
        if y < UY + 100:
            d.text((x, y + 28), lab, font=tf, fill="white", anchor="mm")
        else:
            d.text((x, y - 28), lab, font=tf, fill="white", anchor="mm")
    d.text((UX + 380, UY + 75), "DIGITAL pins (2 ... 13)", font=f(17), fill=(220, 240, 255))
    d.text((UX + 400, UY + 315), "ANALOG pins (A0 ... A5)", font=f(17), fill=(220, 240, 255))

def draw_breadboard(d):
    d.rounded_rectangle([BX - 40, BY - 4 * S, BX + 29 * S + 40, BY + 15 * S], 14, fill=(245, 245, 240), outline=(180, 180, 170), width=3)
    d.rectangle([BX - 30, BY + 4.6 * S, BX + 29 * S + 30, BY + 6.4 * S], fill=(225, 225, 218))
    for y, col in ((BY - 3.3 * S, (220, 40, 40)), (RAIL_TOP_MINUS, (40, 80, 220)), (RAIL_BOT_MINUS, (40, 80, 220)), (BY + 14.3 * S, (220, 40, 40))):
        d.line([BX - 20, y - S * 0.5, BX + 29 * S + 20, y - S * 0.5], fill=col, width=2)
        for c in range(30):
            if c % 6 != 5:
                x = BX + c * S
                d.rectangle([x - 4, y - 4, x + 4, y + 4], fill=(90, 90, 90))
    d.text((BX - 34, BY - 3.3 * S), "+", font=f(20, True), fill=(220, 40, 40), anchor="mm")
    d.text((BX - 34, RAIL_TOP_MINUS), "−", font=f(24, True), fill=(40, 80, 220), anchor="mm")
    d.text((BX - 34, RAIL_BOT_MINUS), "−", font=f(24, True), fill=(40, 80, 220), anchor="mm")
    d.text((BX - 34, BY + 14.3 * S), "+", font=f(20, True), fill=(220, 40, 40), anchor="mm")
    for col in range(1, 31):
        for r in ROWS:
            x, y = hole(col, r)
            d.rectangle([x - 4, y - 4, x + 4, y + 4], fill=(90, 90, 90))
        if col in (1, 5, 10, 15, 20, 25, 30):
            d.text((BX + (col - 1) * S, BY - 0.9 * S + 4), str(col), font=f(13), fill=(120, 120, 120), anchor="mm")
            d.text((BX + (col - 1) * S, BY + 12.2 * S - 2), str(col), font=f(13), fill=(120, 120, 120), anchor="mm")
    for r in ROWS:
        d.text((BX - 20, BY + ROWS[r] * S), r, font=f(13), fill=(120, 120, 120), anchor="mm")

DISPLAY_TOP = [12, 11, 10, 9, 8, 7]       # columns 13..18, top half
DISPLAY_BOT = [1, 2, 3, 4, 5, 6]          # columns 13..18, bottom half
PIN_NAME = {1: "E", 2: "D", 3: "DP", 4: "C", 5: "G", 6: "DIG 4", 7: "B", 8: "DIG 3", 9: "DIG 2", 10: "F", 11: "A", 12: "DIG 1"}

def draw_display(d, faded=False):
    x0, y0 = hole(18, "c"); x1, y1 = hole(23, "h")
    body = (215, 215, 215) if faded else (35, 35, 35)
    d.rounded_rectangle([x0 - 14, y0 - 12, x1 + 14, y1 + 12], 6, fill=body)
    if not faded:
        d.text(((x0 + x1) / 2, (y0 + y1) / 2 - 6), "8.8.8.8.", font=f(30, True), fill=(230, 40, 30), anchor="mm")
        d.text(((x0 + x1) / 2, y1 - 8), "3461BS", font=f(12), fill=(170, 170, 170), anchor="mm")

def wire(d, a, b, color, width=6, up=True, lane=None):
    """Smooth wire from a to b (cubic curve)."""
    (x0, y0), (x1, y1) = a, b
    if lane is None:
        lane = min(y0, y1) - 60 if up else max(y0, y1) + 60
    pts = []
    for i in range(41):
        t = i / 40
        c = [(x0, y0), (x0, lane), (x1, lane), (x1, y1)]
        x = (1 - t) ** 3 * c[0][0] + 3 * (1 - t) ** 2 * t * c[1][0] + 3 * (1 - t) * t ** 2 * c[2][0] + t ** 3 * c[3][0]
        y = (1 - t) ** 3 * c[0][1] + 3 * (1 - t) ** 2 * t * c[1][1] + 3 * (1 - t) * t ** 2 * c[2][1] + t ** 3 * c[3][1]
        pts.append((x, y))
    d.line(pts, fill=color, width=width, joint="curve")
    for p in (a, b):
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=color)

def resistor(d, a, b, faded=False):
    (x0, y0), (x1, y1) = a, b
    col = GRAY if faded else (120, 120, 120)
    d.line([a, b], fill=col, width=3)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    body = (225, 225, 225) if faded else (222, 196, 150)
    bands = [(200, 30, 30), (200, 30, 30), (120, 70, 20), (210, 170, 40)]                # red red brown gold
    if abs(x1 - x0) >= abs(y1 - y0):
        d.rounded_rectangle([mx - 26, my - 9, mx + 26, my + 9], 8, fill=body, outline=col)
        if not faded:
            for k, c in enumerate(bands):
                d.rectangle([mx - 18 + k * 10, my - 9, mx - 13 + k * 10, my + 9], fill=c)
    else:
        d.rounded_rectangle([mx - 9, my - 22, mx + 9, my + 22], 8, fill=body, outline=col)
        if not faded:
            for k, c in enumerate(bands):
                d.rectangle([mx - 9, my - 15 + k * 8, mx + 9, my - 11 + k * 8], fill=c)

def led(d, col_plus, row, color, faded=False):
    x0, y0 = hole(col_plus, row); x1, _ = hole(col_plus + 1, row)
    c = GRAY if faded else color
    d.line([(x0, y0), (x0, y0 - 18)], fill=(150, 150, 150), width=3)
    d.line([(x1, y0), (x1, y0 - 12)], fill=(150, 150, 150), width=3)
    d.ellipse([(x0 + x1) / 2 - 17, y0 - 52, (x0 + x1) / 2 + 17, y0 - 16], fill=c, outline=(80, 80, 80))
    if not faded:
        d.text((x0 - 4, y0 + 13), "+", font=f(15, True), fill=(30, 30, 30), anchor="mm")

def buzzer(d, faded=False):
    x0, y0 = hole(26, "c"); x1, _ = hole(29, "c")
    c = (215, 215, 215) if faded else (25, 25, 25)
    d.ellipse([(x0 + x1) / 2 - 34, y0 - 34, (x0 + x1) / 2 + 34, y0 + 34], fill=c)
    if not faded:
        d.ellipse([(x0 + x1) / 2 - 6, y0 - 6, (x0 + x1) / 2 + 6, y0 + 6], fill=(80, 80, 80))
        d.text((x0, y0 - 44), "+", font=f(18, True), fill=(200, 30, 30), anchor="mm")

# ------------------------------------------------------------------ the plan
SEG = [  # name, display pin, column, row on board, Uno pin, colour
    ("A", 11, 19, "a", "2", (230, 60, 60)), ("B", 7, 23, "a", "3", (240, 140, 30)),
    ("C", 4, 21, "j", "4", (220, 200, 20)), ("D", 2, 19, "j", "5", (60, 170, 60)),
    ("E", 1, 18, "j", "6", (40, 120, 230)), ("F", 10, 20, "a", "7", (150, 70, 200)),
    ("G", 5, 22, "j", "8", (120, 120, 120)), ("DP", 3, 20, "j", "9", (255, 105, 180))]
DIG = [  # name, from (col,row), resistor (col a, col b, row), wire into station (col,row), station out (col,row), Uno pin, colour
    ("DIG 1", (18, "a"), (13, 16, "c"), (16, "a"), (13, "a"), "10", (0, 160, 160)),
    ("DIG 2", (21, "a"), (8, 11, "c"), (11, "a"), (8, "a"), "11", (200, 60, 140)),
    ("DIG 3", (22, "a"), (3, 6, "c"), (6, "a"), (3, "a"), "12", (110, 80, 40)),
    ("DIG 4", (23, "j"), (3, 6, "h"), (6, "j"), (3, "j"), "13", (40, 40, 160))]

def base(step):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    return img, d

def scene(step, title, lines):
    img, d = base(step)
    hl = set()
    if step == 2:
        hl = {s[4] for s in SEG}
    elif step == 3:
        hl = {x[5] for x in DIG}
    elif step == 4:
        hl = {"A0", "A1", "A2", "A3", "GND"}
    draw_breadboard(d)
    draw_uno(d, hl)
    draw_display(d, faded=False)
    # step 2: segment wires
    if step >= 2:
        for name, pin, col, row, upin, color in SEG:
            c = color if step == 2 else GRAY
            a = hole(col, row)
            b = PINS[upin]
            if row == "a":
                wire(d, b, a, c, up=True, lane=BY - 5.5 * S - (col - 18) * 6)
            else:
                wire(d, b, a, c, up=True, lane=(b[1] + a[1]) / 2 + 40)
            if step == 2:
                lx, ly = a
                k = (col - 18) % 2
                d.text((lx, ly - 20 - 16 * k if row == "a" else ly + 20 + 16 * k), name, font=f(15, True), fill=(0, 0, 0), anchor="mm")
    # step 3: digit wires + resistors
    if step >= 3:
        for name, frm, (ca, cb, rrow), mid, out, upin, color in DIG:
            c = color if step == 3 else GRAY
            a = hole(*frm)
            m = hole(*mid)
            wire(d, a, m, c, up=frm[1] == "a", lane=(BY - 1.6 * S - (frm[0] - 18) * 3) if frm[1] == "a" else BY + 12.6 * S)
            resistor(d, hole(ca, rrow), hole(cb, rrow), faded=step != 3)
            o = hole(*out)
            u = PINS[upin]
            wire(d, u, o, c, up=True, lane=(BY - 6.2 * S - ca * 2) if out[1] == "a" else (u[1] + o[1]) / 2 + 20)
            if step == 3:
                k = 1 if frm[0] == 22 else 0
                d.text((a[0] + 8 * k, a[1] - 20 - 15 * k if frm[1] == "a" else a[1] + 22), name.replace(" ", ""), font=f(14, True), fill=(0, 0, 0), anchor="mm")
    # step 4: LEDs, buzzer, ground
    if step >= 4:
        for col, color, upin in ((24, (40, 200, 60), "A0"), (26, (240, 200, 0), "A1"), (28, (230, 30, 30), "A2")):
            led(d, col, "g", color)
            resistor(d, hole(col + 1, "i"), (hole(col + 1, "i")[0], RAIL_BOT_MINUS))
            wire(d, PINS[upin], hole(col, "j"), color if color != (240, 200, 0) else (210, 170, 0), up=True,
                 lane=BY + 15.6 * S + (col - 24) * 5)
        buzzer(d)
        wire(d, PINS["A3"], hole(26, "a"), (90, 90, 90), up=True, lane=BY - 6 * S)
        wire(d, hole(29, "a"), (hole(29, "a")[0] + 1 * S, RAIL_TOP_MINUS), (20, 20, 20), up=True, lane=BY - 1.4 * S)
        wire(d, PINS["GND"], (BX + 1 * S, RAIL_TOP_MINUS), (20, 20, 20), up=True, lane=BY - 7.2 * S)
        wire(d, (BX + 29 * S, RAIL_TOP_MINUS), (BX + 29 * S, RAIL_BOT_MINUS), (20, 20, 20), up=False, lane=None)
    # title + instructions
    d.text((40, 24), title, font=f(40, True), fill=(20, 40, 80))
    import textwrap
    y = UY + 40
    for ln in lines:
        for part in textwrap.wrap(ln, 48):
            d.text((760, y), part, font=f(22), fill=(30, 30, 30))
            y += 32
        y += 14
    return img

def parts_page():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 24), "Step 0: know your parts", font=f(40, True), fill=(20, 40, 80))
    # breadboard explainer
    d.text((40, 100), "1. The breadboard: each little COLUMN", font=f(24, True), fill=(30, 30, 30))
    d.text((40, 130), "    of 5 holes is joined inside.", font=f(24, True), fill=(30, 30, 30))
    ox, oy = 60, 190
    for c in range(12):
        for r in range(5):
            col = (255, 170, 60) if c == 3 else (90, 90, 90)
            d.rectangle([ox + c * 32 - 6, oy + r * 32 - 6, ox + c * 32 + 6, oy + r * 32 + 6], fill=col)
        for r in range(5):
            col = (90, 170, 255) if c == 8 else (90, 90, 90)
            d.rectangle([ox + c * 32 - 6, oy + 220 + r * 32 - 6, ox + c * 32 + 6, oy + 220 + r * 32 + 6], fill=col)
    d.rectangle([ox - 10, oy + 150, ox + 11 * 32 + 10, oy + 190], fill=(225, 225, 218))
    d.text((ox + 160, oy + 170), "middle gap (NOT joined across)", font=f(16), fill=(90, 90, 90), anchor="mm")
    d.text((ox + 420, oy + 60), "orange = these 5 holes are one\nconnection (a wire in any of them\ntouches the others)", font=f(19), fill=(200, 110, 0))
    d.text((ox + 420, oy + 270), "blue = a different connection\n(top half and bottom half\nare separate)", font=f(19), fill=(40, 110, 220))
    d.text((40, 560), "The long blue (−) lines along the edges are joined\nall the way along: that is ground (GND).", font=f(21), fill=(30, 30, 30))
    # display pin map
    d.text((900, 100), "2. The display: which pin is which", font=f(24, True), fill=(30, 30, 30))
    dx, dy = 960, 250
    d.rounded_rectangle([dx, dy, dx + 480, dy + 200], 10, fill=(35, 35, 35))
    d.text((dx + 240, dy + 95), "8.8.8.8.", font=f(70, True), fill=(230, 40, 30), anchor="mm")
    for k, p in enumerate(DISPLAY_TOP):
        x = dx + 40 + k * 80
        d.rectangle([x - 6, dy - 30, x + 6, dy], fill=(160, 160, 160))
        d.text((x, dy - 52), str(p), font=f(22, True), fill=(0, 0, 0), anchor="mm")
        d.text((x, dy - 78), PIN_NAME[p], font=f(16), fill=(80, 80, 80), anchor="mm")
    for k, p in enumerate(DISPLAY_BOT):
        x = dx + 40 + k * 80
        d.rectangle([x - 6, dy + 200, x + 6, dy + 230], fill=(160, 160, 160))
        d.text((x, dy + 252), str(p), font=f(22, True), fill=(0, 0, 0), anchor="mm")
        d.text((x, dy + 278), PIN_NAME[p], font=f(16), fill=(80, 80, 80), anchor="mm")
    d.text((dx, dy + 310), "Hold it with the dots ( . ) at the BOTTOM.\nBottom pins are 1-6 (left to right),\ntop pins are 12-7 (left to right).\nA-G and DP light the bars; DIG 1-4 pick which digit.", font=f(19), fill=(30, 30, 30))
    # resistor + LED
    d.text((40, 680), "3. Resistors: use the 220 ohm ones (bands: red, red, brown, gold). You need 7.", font=f(24, True), fill=(30, 30, 30))
    resistor(d, (80, 750), (300, 750))
    d.text((340, 738), "a resistor has no + or −: either way round is fine", font=f(19), fill=(30, 30, 30))
    d.text((40, 820), "4. LEDs and the buzzer DO have a + side: the LONGER leg is +.", font=f(24, True), fill=(30, 30, 30))
    d.ellipse([90, 860, 140, 910], fill=(40, 200, 60), outline=(60, 60, 60))
    d.line([(105, 910), (105, 990)], fill=(150, 150, 150), width=4)
    d.line([(125, 910), (125, 965)], fill=(150, 150, 150), width=4)
    d.text((100, 1010), "+ long", font=f(17, True), fill=(30, 30, 30), anchor="mm")
    d.text((140, 985), "short", font=f(15), fill=(30, 30, 30))
    d.text((240, 880), "Active buzzer = the one with a sticker on top, that beeps by itself.\nThe other (passive) one stays in the box for now.", font=f(19), fill=(30, 30, 30))
    d.text((40, 1100), "Unplug the USB cable while you wire. Go one step at a time: each picture shows only the new wires in color.", font=f(22, True), fill=(180, 40, 40))
    return img

def main():
    parts_page().save("wiring_0_parts.png")
    scene(1, "Step 1: push the display across the middle gap", [
        "Dots ( . ) at the bottom. Top pins go in the top half, bottom pins in the bottom half.",
        "Here it sits in columns 18-23. Each pin now 'owns' its whole column of 5 holes on its side.",
        "Don't plug in the USB cable yet: wiring first."]).save("wiring_1_display.png")
    scene(2, "Step 2: 8 wires for the bars (no resistors here)", [
        "One wire from each display column to the Uno pin with the same color:",
        "A→2  B→3  C→4  D→5  E→6  F→7  G→8  DP→9  (the yellow pins on the Uno).",
        "The breadboard end goes in a free hole of the SAME column as that display pin, just outside the display."]).save("wiring_2_bars.png")
    scene(3, "Step 3: 4 digit wires, each through a 220 ohm resistor", [
        "DIG 1→10  DIG 2→11  DIG 3→12  DIG 4→13.",
        "Each one: display column → short wire → resistor (it bridges two columns on the left) → wire → Uno pin.",
        "The resistor keeps the Uno from working too hard. Either way round is fine."]).save("wiring_3_digits.png")
    scene(4, "Step 4: lights, buzzer and ground", [
        "LEDs: long leg (+) → A0 green, A1 yellow, A2 red. Short leg → 220 ohm → bottom blue (−) line.",
        "Buzzer + → A3, buzzer − → top blue (−) line. Uno GND → top blue (−) line.",
        "One wire joins the top and bottom blue lines (right edge).",
        "Done: plug in USB, upload, and you should see 8.8.8.8. then bH."]).save("wiring_4_lights.png")

if __name__ == "__main__":
    main()

def scene10():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    draw_breadboard(d)
    draw_uno(d, {"2", "3", "4", "5", "6", "7", "8", "10", "11", "13"})
    draw_display(d)
    for name, pin, col, row, upin, color in SEG:
        if name == "DP":
            continue
        a, b = hole(col, row), PINS[upin]
        wire(d, b, a, color, up=True, lane=(BY - 5.5 * S - (col - 18) * 6) if row == "a" else (b[1] + a[1]) / 2 + 40)
        k = (col - 18) % 2
        d.text((a[0], a[1] - 20 - 16 * k if row == "a" else a[1] + 20 + 16 * k), name, font=f(15, True), fill=(0, 0, 0), anchor="mm")
    # 3 resistors straight from the digit pin's column to a free column (they hop over, no extra wire)
    for name, (pc, pr), (oc, orow), upin, color in (("DIG1", (18, "b"), (14, "b"), "10", (0, 160, 160)),
                                                    ("DIG2", (21, "b"), (26, "b"), "11", (200, 60, 140)),
                                                    ("DIG4", (23, "i"), (27, "i"), "13", (40, 40, 160))):
        resistor(d, hole(pc, pr), hole(oc, orow))
        top = orow in "abcde"
        o = hole(oc, "a" if top else "j")
        wire(d, PINS[upin], o, color, up=True, lane=(BY - 7.2 * S - oc * 2) if top else (PINS[upin][1] + o[1]) / 2 + 30)
        lx, ly = hole(pc, pr)
        tx, ty = (lx + 2, ly + 20) if top else (lx, ly - 22)
        bb = d.textbbox((tx, ty), name, font=f(14, True), anchor="mm")
        d.rounded_rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], 4, fill=(255, 255, 210), outline=(120, 120, 120))
        d.text((tx, ty), name, font=f(14, True), fill=(0, 0, 0), anchor="mm")
    d.text((40, 24), "The 10-wire version: display only", font=f(40, True), fill=(20, 40, 80))
    import textwrap
    y = UY + 30
    for ln in ["7 wires for the bars: A→2  B→3  C→4  D→5  E→6  F→7  G→8 (no DP wire).",
               "3 resistors hop from a digit pin's column to an empty column (their legs reach over the holes in between). "
               "Then 1 wire from that empty column to the Uno: DIG1→10, DIG2→11, DIG4→13. DIG3 is not used.",
               "No ground wire is needed: the display gets its power from the Uno pins themselves.",
               "In the program keep WIRES10 at 1. Oxygen 20.9 shows as \"20 9\"."]:
        for part in textwrap.wrap(ln, 48):
            d.text((760, y), part, font=f(21), fill=(30, 30, 30))
            y += 30
        y += 12
    return img

if __name__ == "__main__":
    scene10().save("wiring_10wires.png")
