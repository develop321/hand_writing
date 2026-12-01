#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 fonts/ 目录下的字体以 base64 内嵌进 template.html，生成独立的 handwrite.html。
仅用标准库，无需安装任何包。

用法: python3 build_page.py
"""
import base64
import glob
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))

LABELS = {
    "MaShanZheng-Regular": "楷书 · 马善政（工整）",
    "LongCang-Regular": "龙藏体 · 随性硬笔",
    "ZhiMangXing-Regular": "行书 · 志莽（连笔）",
}

def main():
    fonts = []
    paths = sorted(glob.glob(os.path.join(BASE, "fonts", "*.ttf"))) + \
            sorted(glob.glob(os.path.join(BASE, "fonts", "*.otf")))
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        with open(p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        fonts.append({
            "label": LABELS.get(name, "字体 · " + name),
            "data": "data:font/ttf;base64," + b64,
        })
        print(f"  内嵌 {os.path.basename(p)} ({len(b64)*3//4//1024} KB)")
    if not fonts:
        raise SystemExit("fonts/ 目录下没有 .ttf/.otf 字体")
    with open(os.path.join(BASE, "template.html"), encoding="utf-8") as f:
        tpl = f.read()
    html = tpl.replace("__FONTS_JSON__", json.dumps(fonts, ensure_ascii=False))
    out = os.path.join(BASE, "handwrite.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✓ 已生成 {out} ({os.path.getsize(out)//1024} KB, {len(fonts)} 款字体)")

if __name__ == "__main__":
    main()
