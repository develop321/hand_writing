#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_chart.py — 生成手写字表

每格印一个浅灰色参考字, 用黑笔描写后拍照, 再用 make_font.py 生成字体。

用法:
  .venv/bin/python gen_chart.py                 # 全部字表 → chart/
  .venv/bin/python gen_chart.py --pages 2       # 只要前2页(快速试用)
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser(description="生成手写字表")
    ap.add_argument("--cols", type=int, default=8, help="每行格数")
    ap.add_argument("--rows", type=int, default=9, help="每页行数")
    ap.add_argument("--cell-mm", type=float, default=24, help="格子边长(毫米)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--pages", type=int, default=0, help="只生成前N页(0=全部)")
    ap.add_argument("--guide-font",
                    default=os.path.join(ROOT, "fonts", "MaShanZheng-Regular.ttf"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "chart"))
    args = ap.parse_args()

    with open(os.path.join(HERE, "chars.txt"), encoding="utf-8") as f:
        raw = f.read()
    chars = list(dict.fromkeys(c for c in raw if not c.isspace()))
    per_page = args.cols * args.rows
    pages = [chars[i:i + per_page] for i in range(0, len(chars), per_page)]
    if args.pages:
        pages = pages[:args.pages]
    os.makedirs(args.out_dir, exist_ok=True)

    mm = lambda v: round(v / 25.4 * args.dpi)
    W, H = mm(210), mm(297)
    cell = mm(args.cell_mm)
    margin_x = (W - args.cols * cell) // 2
    top = mm(18)
    guide = ImageFont.truetype(args.guide_font, int(cell * 0.58))
    small = ImageFont.truetype(args.guide_font, max(11, cell // 14))

    meta = {"cols": args.cols, "rows": args.rows, "dpi": args.dpi, "pages": []}
    gidx = 0
    for pi, page_chars in enumerate(pages):
        img = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(img)
        d.text((margin_x, mm(6)),
               f"手写字表 第 {pi+1} 页 / 共 {len(pages)} 页    "
               f"用黑色水笔把每个浅灰字描一遍, 字要撑满格子",
               font=small, fill=80)
        for r in range(args.rows + 1):
            y = top + r * cell
            d.line([(margin_x, y), (margin_x + args.cols * cell, y)], fill=0, width=2)
        for c in range(args.cols + 1):
            x = margin_x + c * cell
            d.line([(x, top), (x, top + args.rows * cell)], fill=0, width=2)
        for i, ch in enumerate(page_chars):
            r, c = divmod(i, args.cols)
            cx = margin_x + c * cell + cell // 2
            cy = top + r * cell + cell // 2
            d.text((cx, cy), ch, font=guide, fill=190, anchor="mm")  # 浅灰参考字
            d.text((margin_x + c*cell + cell*0.05, top + r*cell + cell*0.02),
                   str(gidx), font=small, fill=175, anchor="la")
            gidx += 1
        fn = f"chart_{pi+1:02d}.png"
        img.save(os.path.join(args.out_dir, fn), dpi=(args.dpi, args.dpi))
        meta["pages"].append({"file": fn, "chars": page_chars})
        print(f"  {fn}: {len(page_chars)} 字")

    meta["total"] = gidx
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"✓ 共 {len(pages)} 页 {gidx} 字 → {args.out_dir}")
    print("  打印后用黑色水笔描写, 然后拍照(正面、光线均匀), 丢进 photos/ 文件夹,")
    print("  再运行:  /Users/sanpao/miniconda3/envs/py312/bin/python make_font.py")


if __name__ == "__main__":
    main()
