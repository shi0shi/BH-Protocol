#!/usr/bin/env python3
"""make_screenshots.py - real browser screenshots for the .bhi screen-mode test (Oct 22, 2026).

Uses Chromium (Playwright) to draw 6 kinds of screen at 1280 x 800: code editor (dark), code editor (light), a notes
document, a spreadsheet-like table, the BH viewer app itself, and a web page with a photo in it. Real font
smoothing, real layout. Saved to ../testimgs/screens/. Needs: pip install playwright markdown pygments
(then "playwright install chromium" on a normal PC). Only used to make test pictures.
"""
import html
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "testimgs", "screens")


def pages():
    import markdown
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import CLexer, PythonLexer
    src_c = open(os.path.join(HERE, "bhcore.c")).read().splitlines()[96:150]
    src_py = open(os.path.join(HERE, "bhi2.py")).read().splitlines()[150:200]
    out = {}
    for name, code, lexer, style, bg in (("code_dark", "\n".join(src_c), CLexer(), "monokai", "#272822"),
                                         ("code_light", "\n".join(src_py), PythonLexer(), "friendly", "#ffffff")):
        fmt = HtmlFormatter(style=style, noclasses=True, linenos="inline")
        out[name] = (f"<html><body style='margin:0;background:{bg}'><div style='font:13px/1.45 Consolas,\"DejaVu Sans Mono\","
                     f"monospace;padding:10px'>{highlight(code, lexer, fmt)}</div></body></html>")
    notes = open(os.path.join(HERE, "README.md")).read()
    out["document"] = ("<html><body style='margin:0;background:#fff;color:#222;font:15px/1.5 Georgia,\"DejaVu Serif\",serif'>"
                       "<div style='max-width:860px;margin:24px auto'>" + markdown.markdown(notes, extensions=["tables"]) +
                       "</div><style>table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 6px;"
                       "font:12px sans-serif}code{background:#f3f3f3}</style></body></html>")
    rows = "".join(f"<tr><td>{i}</td><td>Sensor {chr(65 + i % 26)}{i}</td><td>{(i * 37) % 101}.{i % 10}</td>"
                   f"<td>{(i * 13) % 7 + 1} kPa</td><td style='color:{'#c00' if i % 7 == 0 else '#070'}'>"
                   f"{'LOW' if i % 7 == 0 else 'ok'}</td><td>2026-10-{(i % 28) + 1:02d}</td></tr>" for i in range(1, 60))
    out["table"] = ("<html><body style='margin:0;font:13px Arial,\"DejaVu Sans\",sans-serif'><table style='border-collapse:"
                    "collapse;width:100%'><tr style='background:#dde4ee'><th>#</th><th>Name</th><th>Value</th><th>Pressure"
                    "</th><th>Status</th><th>Date</th></tr>" + rows + "</table><style>td,th{border:1px solid #c8c8c8;"
                    "padding:2px 6px;text-align:left}tr:nth-child(even){background:#f6f8fb}</style></body></html>")
    out["app_viewer"] = "file://" + os.path.abspath(os.path.join(HERE, "viewer", "bhi_viewer.html"))
    cat = os.path.abspath(os.path.join(HERE, "..", "testimgs", "cat.png"))
    para = html.escape(" ".join(open(os.path.join(HERE, "RUN_ON_3090.md")).read().split()[:260]))
    out["web_photo"] = (f"<html><body style='margin:0;background:#fafafa;font:16px/1.6 Helvetica,\"DejaVu Sans\",sans-serif'>"
                        f"<div style='background:#1d3557;color:#fff;padding:14px 28px;font-size:22px'>BH notes</div>"
                        f"<div style='display:flex;gap:24px;padding:24px'><img src='file://{cat}' style='width:451px;height:300px'>"
                        f"<p style='margin:0'>{para}</p></div></body></html>")
    return out


def main():
    from playwright.sync_api import sync_playwright
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        exe = "/opt/pw-browsers/chromium-1194/chrome-linux/chrome"
        b = p.chromium.launch(executable_path=exe if os.path.exists(exe) else None, args=["--allow-file-access-from-files"])
        pg = b.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
        for name, content in pages().items():
            if content.startswith("file://"):
                pg.goto(content)
            else:
                f = os.path.join(OUT, f"_{name}.html"); open(f, "w").write(content); pg.goto("file://" + f)
            pg.wait_for_timeout(300)
            pg.screenshot(path=os.path.join(OUT, f"{name}.png"))
            print("saved", name)
        b.close()
    for f in os.listdir(OUT):
        if f.endswith(".html"):
            os.remove(os.path.join(OUT, f))


if __name__ == "__main__":
    main()
