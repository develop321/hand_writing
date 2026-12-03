#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulate_fill.py — 端到端自测: 用现有楷书字体"模拟人写"字表 → 生成假照片 →
走 make_font.py 全流程, 验证 写字照片→TTF 管线可用。

用法: .venv/bin/python simulate_fill.py
"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    with open(os.path.join(ROOT, "chart", "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    rng = random.Random(7)
    os.makedirs(os.path.join(ROOT, "photos"), exist_ok=True)
    guide = os.path.join(ROOT, "fonts", "MaShanZheng-Regular.ttf")

    for pi, page in enumerate(meta["pages"]):
        img = Image.open(os.path.join(ROOT, "chart", page["file"])).convert("L")
        d = ImageDraw.Draw(img)
        cell_px = round(24 / 25.4 * meta["dpi"])          # 与 gen_chart 默认 24mm 一致
        margin_x = (img.width - meta["cols"] * cell_px) // 2
        top = round(18 / 25.4 * meta["dpi"])
        for i, ch in enumerate(page["chars"]):
            r, c = divmod(i, meta["cols"])
            cx = margin_x + c * cell_px + cell_px // 2 + rng.randint(-2, 2)
            cy = top + r * cell_px + cell_px // 2 + rng.randint(-2, 2)
            fnt = ImageFont.truetype(guide, int(cell_px * (0.62 + rng.uniform(-0.05, 0.05))))
            d.text((cx, cy), ch, font=fnt, fill=rng.randint(10, 60), anchor="mm")
        img = img.rotate(0.6, resample=Image.BILINEAR, fillcolor=250)
        arr = np.asarray(img).astype(np.float32)
        arr += np.random.RandomState(pi).normal(0, 4, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        out = os.path.join(ROOT, "photos", f"test_{pi+1:02d}.png")
        img.save(out)
        print(f"  模拟照片: {out}")
    print("✓ 模拟完成, 接下来运行 make_font.py")


if __name__ == "__main__":
    main()
