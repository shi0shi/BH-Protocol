from PIL import Image, ImageDraw, ImageFont
F = lambda n, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), n)
W, H = 1600, 1420
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
S = 30
def board(ox, oy, cols, nums_desc=True, rails=("+", "-", "+", "-"), display=None, highlight=()):
    rows = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]
    d.rounded_rectangle([ox - 40, oy - 110, ox + (cols - 1) * S + 40, oy + 11 * S + 110], 12, fill=(245, 245, 240), outline=(180, 180, 170), width=3)
    d.rectangle([ox - 30, oy + 4.5 * S, ox + (cols - 1) * S + 30, oy + 6.5 * S], fill=(225, 225, 218))
    railys = [oy - 80, oy - 50, oy + 11 * S + 50, oy + 11 * S + 80]
    for y, sym in zip(railys, rails):
        col = (220, 40, 40) if sym == "+" else (40, 80, 220)
        d.line([ox - 25, y - 15, ox + (cols - 1) * S + 25, y - 15], fill=col, width=3)
        d.text((ox - 32, y), "+" if sym == "+" else "−", font=F(22, True), fill=col, anchor="mm")
        for c in range(cols):
            d.rectangle([ox + c * S - 5, y - 5, ox + c * S + 5, y + 5], fill=(90, 90, 90))
    for c in range(cols):
        n = (cols - c) if nums_desc else (c + 1)
        d.text((ox + c * S, oy - 22), str(n), font=F(13), fill=(130, 130, 130), anchor="mm")
        for r in rows:
            x, y = ox + c * S, oy + r * S
            fill = (90, 90, 90)
            for (hc, top, color) in highlight:
                if hc == c and ((r <= 4) == top):
                    fill = color
            d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=fill)
    for r, lab in zip(rows, "abcdefghij"):
        d.text((ox - 22, oy + r * S), lab, font=F(13), fill=(130, 130, 130), anchor="mm")
    if display:
        c0, top_r, bot_r = display
        x0, x1 = ox + c0 * S, ox + (c0 + 5) * S
        d.rounded_rectangle([x0 - 16, oy + top_r * S - 6, x1 + 16, oy + bot_r * S + 6], 6, fill=(35, 35, 35))
        d.text(((x0 + x1) / 2, oy + (top_r + bot_r) / 2 * S), "8.8.8.8.", font=F(28, True), fill=(230, 40, 30), anchor="mm")
        for k in range(6):
            for r in (top_r, bot_r):
                d.ellipse([x0 + k * S - 7, oy + r * S - 7, x0 + k * S + 7, oy + r * S + 7], fill=(255, 215, 0), outline=(0, 0, 0))
    return railys

d.text((40, 20), "Your breadboard is fine: three things that look different but don't matter", font=F(34, True), fill=(20, 40, 80))

# panel 1: numbers backwards
d.text((40, 90), "1. Numbers going 30 → 1?  Ignore the numbers.", font=F(26, True), fill=(30, 30, 30))
board(110, 250, 14, nums_desc=True, rails=("+", "-", "-", "+"))
d.text((600, 200), "The printed numbers and letters are only\nlabels, like house numbers. The wires inside\nare the same either way.\n\nFollow the PICTURES by position (left, right,\ntop half, bottom half), not by the numbers.\nOr turn the board around: it works the same.", font=F(21), fill=(30, 30, 30))

# panel 2: rails
d.text((40, 740), "2. Both + on top, both − on bottom?  Fine, no flipping.", font=F(26, True), fill=(30, 30, 30))
d.text((600, 900), "Each long line is one connection all the way\nalong. Which line has the + sign doesn't matter.\n\nThis project only uses the − lines (ground).\nUse YOUR blue − lines wherever they are, and\njoin your top − line to your bottom − line\nwith one wire. The + lines stay empty.", font=F(21), fill=(30, 30, 30))
board(110, 910, 14, nums_desc=True, rails=("+", "-", "+", "-"))

# panel 3: display not centred
img2 = Image.new("RGB", (W, 760), "white"); d2 = d
d.text((40, 1185), "", font=F(10))
img.save("board_help_1.png")

img = Image.new("RGB", (W, 900), "white"); d = ImageDraw.Draw(img)
d.text((40, 20), "3. The display's pins don't sit evenly around the gap?  That's normal.", font=F(30, True), fill=(20, 40, 80))
board(130, 200, 16, nums_desc=True, display=(5, 4, 8),
      highlight=[(5, True, (255, 150, 40)), (5, False, (60, 150, 255)), (8, True, (255, 150, 40)), (8, False, (60, 150, 255))])
d.text((700, 150), "The display is a little wider than the gap, so one\nrow of pins lands right next to the gap and the\nother lands one row further out. Any rows work if:", font=F(22), fill=(30, 30, 30))
d.text((720, 260), "• top pins are in the TOP half\n• bottom pins are in the BOTTOM half\n• every pin has its own column", font=F(22, True), fill=(30, 30, 30))
d.text((700, 390), "Each pin is joined to the free holes in its own\ncolumn on its own side (orange above, blue below).\nPlug that pin's wire into any of those holes.", font=F(22), fill=(30, 30, 30))
d.text((700, 520), "Push it in gently but all the way, so every pin\nis really in a hole.", font=F(22), fill=(30, 30, 30))
img.save("board_help_2.png")
