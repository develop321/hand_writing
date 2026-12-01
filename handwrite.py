#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
handwrite.py — 手写体作文誊写引擎

把电子文本以选定的手写笔迹"誊写"到稿纸上，输出 PDF + PNG。

子命令:
  paper   生成稿纸（方格/横线，A4），可 --dirty 模拟旧扫描件
  render  把文本写到稿纸上（程序生成稿纸或你提供的图片/PDF）
  styles  列出可用笔迹样式

示例:
  python handwrite.py styles
  python handwrite.py paper --kind grid  --dirty --out paper/scan_like.png
  python handwrite.py paper --kind lined --out paper/lined_a4.png
  python handwrite.py render --text demo/essay.txt --style longcang \
      --paper grid --out demo/output/essay_grid
  python handwrite.py render --text demo/essay.txt --style mashanzheng \
      --paper paper/scan_like.png --out demo/output/essay_scan --preview

说明:
  - 字体均来自开源项目（SIL OFL 许可）:
      Ma Shan Zheng / Long Cang / Zhi Mang Xing (Google Fonts, OFL)
  - 请仅用于誊写自己拥有权利的文字；勿用于伪造签名或文书。
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(BASE, "fonts")
MM = 1.0 / 25.4  # 英寸/毫米

A4 = (210.0, 297.0)  # mm

# ---------------------------------------------------------------- 笔迹样式
# 每种样式 = 字体 + 抖动参数（模拟真人书写的不规则性）
# size_var   字号随机幅度(比例)      rot_var    每字旋转幅度(度, 标准差)
# drift_var  基线上下漂移(相对行距)  space_var  字距随机幅度(比例)
# alpha_min  墨色最浅不透明度        blur       边缘柔化(像素)
DEFAULT_PARAMS = dict(size_var=0.055, rot_var=1.8, drift_var=0.06,
                      space_var=0.10, alpha_min=185, blur=0.45)

STYLES = {
    "mashanzheng": dict(
        font="MaShanZheng-Regular.ttf", label="马善政楷书·工整",
        params=dict(size_var=0.045, rot_var=1.4, drift_var=0.045, space_var=0.08)),
    "longcang": dict(
        font="LongCang-Regular.ttf", label="龙藏体·随性硬笔",
        params=dict(size_var=0.065, rot_var=2.4, drift_var=0.075, space_var=0.14)),
    "zhimangxing": dict(
        font="ZhiMangXing-Regular.ttf", label="志莽行书·连笔斜势",
        params=dict(size_var=0.06, rot_var=2.2, drift_var=0.07, space_var=0.12)),
}

# 外置样式表: fonts/styles.json  {"我的笔迹": {"font": "xxx.ttf", ...}}
_STYLES_FILE = os.path.join(FONT_DIR, "styles.json")
if os.path.exists(_STYLES_FILE):
    try:
        with open(_STYLES_FILE, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                STYLES[k] = v
    except Exception as e:
        print(f"[warn] styles.json 解析失败: {e}", file=sys.stderr)

INKS = {
    "black": (28, 28, 32),
    "blue": (30, 46, 100),
    "blueblack": (32, 48, 78),
}

# 行首禁排的标点（写到行首时挂到上一行末）
NO_LINE_START = set("，。、；：？！）】》”’…—％°℃,.%;:?!)]}>")
# 行末禁排的起始符号
NO_LINE_END = set("（【《“‘([{<")


# ---------------------------------------------------------------- 基础工具
def mm_to_px(mm, dpi):
    return int(round(mm / MM * dpi))


def load_style(name=None, font_override=None):
    if font_override:
        cfg = dict(STYLES["mashanzheng"])
        cfg["font"] = font_override
        cfg["label"] = font_override
        params = dict(DEFAULT_PARAMS)
        params.update(cfg.get("params", {}))
        cfg["params"] = params
        return cfg
    if name not in STYLES:
        raise SystemExit(f"未知样式: {name}（用 `styles` 子命令查看可用样式）")
    cfg = dict(STYLES[name])
    params = dict(DEFAULT_PARAMS)
    params.update(cfg.get("params", {}))
    cfg["params"] = params
    path = cfg["font"]
    if not os.path.isabs(path):
        path = os.path.join(FONT_DIR, path)
    if not os.path.exists(path):
        raise SystemExit(f"字体文件不存在: {path}（放到 fonts/ 目录下）")
    cfg["font_path"] = path
    return cfg


def parse_text(path):
    """返回 (title, [paragraph,...])。首行若较短视为标题。"""
    with open(path, encoding="utf-8") as f:
        raw = [ln.rstrip() for ln in f.read().replace("\r\n", "\n").split("\n")]
    lines = [ln for ln in raw]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise SystemExit("文本为空")
    title = None
    if len(lines[0]) <= 30 and len(lines) > 1:
        title, lines = lines[0], lines[1:]
    paras = [ln.strip() for ln in lines if ln.strip()]
    return title, paras


# ---------------------------------------------------------------- 逐字渲染
class Writer:
    """把单字渲染成独立小图（带随机抖动）再贴到大页上。"""

    def __init__(self, style_cfg, ink, rng):
        self.font_path = style_cfg["font_path"]
        self.p = style_cfg["params"]
        self.ink = ink
        self.rng = rng
        self._fonts = {}

    def _font(self, size):
        f = self._fonts.get(size)
        if f is None:
            f = ImageFont.truetype(self.font_path, size)
            self._fonts[size] = f
        return f

    def glyph(self, ch, size):
        """渲染单字，返回 (RGBA小图, 紧包宽, 紧包高)。"""
        p = self.p
        s = max(8, int(size * (1.0 + self.rng.gauss(0, p["size_var"] / 2))))
        font = self._font(s)
        l, t, r, b = font.getbbox(ch)
        w, h = max(1, r - l), max(1, b - t)
        pad = max(4, s // 4)
        canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        alpha = self.rng.randint(p["alpha_min"], 255)
        d.text((pad - l, pad - t), ch, font=font, fill=self.ink + (alpha,))
        if p["blur"] > 0:
            canvas = canvas.filter(ImageFilter.GaussianBlur(p["blur"]))
        rot = self.rng.gauss(0, p["rot_var"])
        if rot:
            canvas = canvas.rotate(rot, resample=Image.Resampling.BICUBIC,
                                   expand=True)
        return canvas, w, h

    def paste(self, page, glyph_img, cx, cy):
        x = int(round(cx - glyph_img.width / 2))
        y = int(round(cy - glyph_img.height / 2))
        x = max(0, min(page.width - glyph_img.width, x))
        y = max(0, min(page.height - glyph_img.height, y))
        page.alpha_composite(glyph_img, (x, y))

    def char_width(self, ch, size):
        font = self._font(int(size))
        l, t, r, b = font.getbbox(ch)
        return max(1, r - l)


def hang_punct(writer, page, ch, cell_cx, cell_cy, cell_w):
    """行首标点：挤到上一格的右下角。"""
    g, w, h = writer.glyph(ch, int(cell_w * 0.55))
    writer.paste(page, g, cell_cx + cell_w * 0.22, cell_cy + cell_w * 0.28)


# ---------------------------------------------------------------- 稿纸生成
def new_page(w_mm, h_mm, dpi, tint=(252, 252, 250)):
    W, H = mm_to_px(w_mm, dpi), mm_to_px(h_mm, dpi)
    img = Image.new("RGBA", (W, H), tint + (255,))
    return img


def draw_grid_paper(dpi, cols=22, rows=24, cell_mm=8.0,
                    margin_mm=15.0, top_mm=22.0, color=(0, 150, 60)):
    img = new_page(*A4, dpi)
    d = ImageDraw.Draw(img)
    lw = max(1, mm_to_px(0.12, dpi))
    col = color + (200,)
    x0 = mm_to_px(margin_mm, dpi)
    y0 = mm_to_px(top_mm, dpi)
    c = mm_to_px(cell_mm, dpi)
    for i in range(cols + 1):
        x = x0 + i * c
        d.line([(x, y0), (x, y0 + rows * c)], fill=col, width=lw)
    for j in range(rows + 1):
        y = y0 + j * c
        d.line([(x0, y), (x0 + cols * c, y)], fill=col, width=lw)
    # 外框加粗
    bw = max(2, mm_to_px(0.35, dpi))
    d.rectangle([x0, y0, x0 + cols * c, y0 + rows * c], outline=col, width=bw)
    return img, dict(kind="grid", x0=x0, y0=y0, cell=c, cols=cols, rows=rows)


def draw_lined_paper(dpi, pitch_mm=9.0, margin_mm=18.0, top_mm=25.0,
                     bottom_mm=20.0, color=(70, 130, 200)):
    img = new_page(*A4, dpi)
    d = ImageDraw.Draw(img)
    lw = max(1, mm_to_px(0.12, dpi))
    col = color + (170,)
    x0 = mm_to_px(margin_mm, dpi)
    x1 = img.width - mm_to_px(margin_mm, dpi)
    y = mm_to_px(top_mm, dpi)
    y_end = img.height - mm_to_px(bottom_mm, dpi)
    ys = []
    while y <= y_end:
        d.line([(x0, y), (x1, y)], fill=col, width=lw)
        ys.append(y)
        y += mm_to_px(pitch_mm, dpi)
    # 左侧红色竖线（装订线风格）
    red = (215, 90, 90, 190)
    d.line([(mm_to_px(10, dpi), mm_to_px(8, dpi)),
            (mm_to_px(10, dpi), img.height - mm_to_px(8, dpi))],
           fill=red, width=max(1, mm_to_px(0.2, dpi)))
    return img, dict(kind="lined", x0=x0, x1=x1, row_ys=ys,
                     pitch=mm_to_px(pitch_mm, dpi))


def distress(img, rng, angle=0.5):
    """把干净的稿纸做旧成"扫描件"：轻微旋转 + 偏黄 + 噪点 + 阴影。"""
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False,
                     fillcolor=(250, 248, 240, 255))
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    # 偏黄纸底
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.995 + 4, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * 0.99 + 2, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.96, 0, 255)
    # 噪点
    noise = rng.normal(0, 5.0, arr.shape[:2])[:, :, None]
    arr = np.clip(arr + noise, 0, 255)
    # 左上角到右下角的淡淡阴影
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    shade = (xx / w * 14 + yy / h * 10)
    arr = np.clip(arr - shade[:, :, None], 0, 255)
    out = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
    return out


# ---------------------------------------------------------------- 扫描件分析
def load_paper_file(path, dpi):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            import fitz  # pymupdf
        except ImportError:
            raise SystemExit("读取 PDF 需要 pymupdf：`.venv/bin/pip install pymupdf`，"
                             "或改用 PNG/JPG 图片。")
        doc = fitz.open(path)
        pix = doc[0].get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        doc.close()
        return img.convert("RGBA")
    return Image.open(path).convert("RGBA")


def estimate_skew(gray, rng=None):
    """在小尺度上搜索使横线最"尖"的旋转角。"""
    small = Image.fromarray(gray).resize(
        (gray.shape[1] // 4, gray.shape[0] // 4))
    best, best_score = 0.0, -1.0
    for ang in np.arange(-2.5, 2.51, 0.25):
        rot = small.rotate(float(ang), resample=Image.Resampling.BILINEAR,
                           fillcolor=255)
        g = np.asarray(rot)
        bg = np.median(g)
        dark = (g < bg - 30).sum(axis=1) / g.shape[1]
        score = float(np.sort(dark)[-40:].sum())
        if score > best_score:
            best_score, best = score, float(ang)
    return best


def detect_lines(gray, axis, min_frac=0.35, min_gap=8):
    """沿 axis 求投影，找出成排的线。axis=1 找横线，axis=0 找竖线。"""
    bg = np.median(gray)
    dark = (gray < bg - 28).astype(np.float32)
    prof = dark.mean(axis=1 - axis)  # 每行(列)的暗像素占比
    thr = max(min_frac, prof.max() * 0.45)
    idx = np.where(prof > thr)[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 3:
            groups[-1].append(i)
        else:
            groups.append([i])
    centers = [float(np.mean(g)) for g in groups]
    # 过滤间距过小的杂线
    filtered = []
    for c in centers:
        if not filtered or c - filtered[-1] >= min_gap:
            filtered.append(c)
        elif len(filtered) >= 2 and (c - filtered[-1] < min_gap):
            filtered[-1] = (filtered[-1] + c) / 2
    return filtered


def analyze_paper(img, mode="auto"):
    """检测稿纸的行/格。返回布局 dict。"""
    gray = np.asarray(img.convert("L"))
    # 去斜
    skew = estimate_skew(gray)
    if abs(skew) > 0.15:
        img = img.rotate(skew, resample=Image.Resampling.BICUBIC,
                         expand=False, fillcolor=(250, 250, 248, 255))
        gray = np.asarray(img.convert("L"))
    row_ys = detect_lines(gray, axis=1, min_gap=int(gray.shape[1] * 0.012))
    col_xs = detect_lines(gray, axis=0, min_gap=int(gray.shape[1] * 0.012))
    kind = "plain"
    if len(row_ys) >= 3 and len(col_xs) >= 5:
        kind = "grid"
    elif len(row_ys) >= 3:
        kind = "lined"
    layout = dict(kind=kind, row_ys=row_ys, col_xs=col_xs, skew=skew,
                  width=img.width, height=img.height)
    if kind == "grid":
        dy = np.diff(row_ys)
        dx = np.diff(col_xs)
        layout["pitch_v"] = float(np.median(dy))
        layout["pitch_h"] = float(np.median(dx))
    elif kind == "lined":
        layout["pitch_v"] = float(np.median(np.diff(row_ys)))
    return img, layout


# ---------------------------------------------------------------- 排版书写
def render_on_grid(page, layout, writer, title, paras, rng):
    cell = layout["cell"]
    x0, y0 = layout["x0"], layout["y0"]
    cols, rows = layout["cols"], layout["rows"]
    size = int(cell * 0.78)
    cur = _Cursor(rows, cols, 1, 0)  # 第0行留给标题

    def cell_center(r, c):
        return x0 + c * cell + cell / 2, y0 + r * cell + cell / 2

    if title:
        w_total = sum(writer.char_width(ch, size) for ch in title)
        cx = x0 + (cols * cell - w_total) / 2
        for ch in title:
            g, w, h = writer.glyph(ch, int(size * 1.05))
            writer.paste(page, g, cx + w / 2, y0 + cell / 2)
            cx += w * (1 + rng.gauss(0, 0.06))
        cur.r = 1

    for para in paras:
        cur.new_para(indent=2)
        i = 0
        while i < len(para):
            ch = para[i]
            if cur.c >= cols:
                cur.next_row()
            if cur.r >= rows:
                page = _next_page(page, layout, writer)
            if ch in NO_LINE_START and cur.c == 0 and cur.r > 0:
                ccx, ccy = cell_center(cur.r - 1, cols - 1)
                hang_punct(writer, page, ch, ccx, ccy, cell)
                i += 1
                continue
            cx, cy = cell_center(cur.r, cur.c)
            cy += cell * rng.gauss(0, writer.p["drift_var"])
            if ch == " ":
                cur.c += 1
                i += 1
                continue
            g, w, h = writer.glyph(ch, size)
            writer.paste(page, g, cx, cy)
            cur.c += 1
            i += 1
    return page


def render_on_lined(page, layout, writer, title, paras, rng, gen=None):
    if gen:  # 程序生成的横线纸
        row_ys = layout["row_ys"]
        x0, x1 = layout["x0"], layout["x1"]
        pitch = layout["pitch"]
    else:    # 扫描件：检测到的行
        row_ys = layout["row_ys"]
        pitch = layout.get("pitch_v", row_ys[1] - row_ys[0] if len(row_ys) > 1 else 60)
        x0 = int(page.width * 0.10)
        x1 = int(page.width * 0.94)
    size = int(pitch * 0.70)
    li = 0  # 当前行索引

    def write_para(text, li, indent):
        x = x0 + indent * size * 1.0
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == " ":
                x += size * 0.5
                i += 1
                continue
            w = writer.char_width(ch, size)
            if x + w * 1.1 > x1 and i < len(text) - 1:
                li += 1
                if li >= len(row_ys):
                    return li, True  # 页满
                x = x0
                if ch in NO_LINE_START:
                    # 行首标点挂在上一行右端
                    y = row_ys[li - 1] - pitch * 0.30
                    g, _, _ = writer.glyph(ch, int(size * 0.7))
                    writer.paste(page, g, x1 - size * 0.3, y)
                    i += 1
                    continue
            cy = row_ys[li] - pitch * 0.30
            cy += pitch * rng.gauss(0, writer.p["drift_var"])
            g, gw, gh = writer.glyph(ch, size)
            writer.paste(page, g, x + gw / 2, cy)
            x += w * (1 + rng.gauss(0, writer.p["space_var"] / 2)) \
                + rng.uniform(0, size * 0.04)
            i += 1
        return li, False

    if title:
        tsize = int(size * 1.12)
        w_total = sum(writer.char_width(ch, tsize) for ch in title)
        x = max(x0, (page.width - w_total) / 2)
        cy = row_ys[0] - pitch * 0.32
        for ch in title:
            g, gw, gh = writer.glyph(ch, tsize)
            writer.paste(page, g, x + gw / 2, cy)
            x += gw * 1.15
        li = 1
    for para in paras:
        li, full = write_para(para, li, indent=2)
        if full:
            page2 = _clone_page(page, gen, layout, writer)
            # 换页后继续写剩余文本（简化：递归处理剩余段落）
            rest = paras[paras.index(para) + 1:] if para in paras else []
            return render_on_lined(page2, layout, writer, None, [para[:0]] + rest,
                                   rng, gen)
        li += 1  # 段落之间空一行
    return page


class _Cursor:
    def __init__(self, rows, cols, r=0, c=0):
        self.rows, self.cols, self.r, self.c = rows, cols, r, c

    def next_row(self):
        self.r += 1
        self.c = 0

    def new_para(self, indent=2):
        self.r += 1
        self.c = indent


def _next_page(page, layout, writer):
    """方格纸翻页：复制一张同规格空稿纸继续写。"""
    new_img, new_layout = draw_grid_paper(
        dpi=page.info.get("dpi", (300,))[0] if page.info.get("dpi") else 300,
        cols=layout["cols"], rows=layout["rows"],
        cell_mm=layout["cell"] / (page.info.get("dpi", (300,))[0] * MM),
        margin_mm=layout["x0"] / (page.info.get("dpi", (300,))[0] * MM),
        top_mm=layout["y0"] / (page.info.get("dpi", (300,))[0] * MM))
    layout.clear()
    layout.update(new_layout)
    return new_img


def _clone_page(page, gen, layout, writer):
    """横线纸翻页。"""
    if gen:
        return draw_lined_paper(dpi=gen["dpi"], pitch_mm=gen["pitch_mm"],
                                margin_mm=gen["margin_mm"], top_mm=gen["top_mm"],
                                bottom_mm=gen["bottom_mm"],
                                color=gen["color"])[0]
    return page.copy()


# ---------------------------------------------------------------- 主流程
def cmd_paper(args):
    rng = random.Random(args.seed)
    if args.kind == "grid":
        img, _ = draw_grid_paper(args.dpi, cols=args.cols, rows=args.rows,
                                 cell_mm=args.cell_mm, color=_line_color(args.color))
    else:
        img, _ = draw_lined_paper(args.dpi, pitch_mm=args.pitch_mm,
                                  color=_line_color(args.color))
    if args.dirty:
        img = distress(img, rng, angle=args.skew)
    out = _ensure_ext(args.out, ".png")
    img.convert("RGB").save(out, dpi=(args.dpi, args.dpi))
    print(f"✓ 稿纸已生成: {out}")


def _line_color(name):
    return {"green": (0, 150, 60), "red": (220, 80, 80),
            "blue": (70, 130, 200)}[name]


def _ensure_ext(path, ext):
    root, e = os.path.splitext(path)
    return path if e.lower() == ext else root + ext


def cmd_render(args):
    rng = random.Random(args.seed)
    style = load_style(args.style, args.font)
    writer = Writer(style, INKS[args.ink], rng)
    title, paras = parse_text(args.text)
    dpi = args.dpi

    pages_out = []
    if args.paper in ("grid", "lined"):
        gen = dict(dpi=dpi, pitch_mm=args.pitch_mm, margin_mm=args.margin_mm,
                   top_mm=args.top_mm, bottom_mm=args.bottom_mm,
                   color=_line_color(args.line_color))
        if args.paper == "grid":
            page, layout = draw_grid_paper(dpi, cols=args.cols, rows=args.rows,
                                           cell_mm=args.cell_mm,
                                           color=_line_color(args.line_color))
            pages_out.append(render_on_grid(page, layout, writer, title, paras, rng))
        else:
            page, layout = draw_lined_paper(dpi, pitch_mm=args.pitch_mm,
                                            margin_mm=args.margin_mm,
                                            top_mm=args.top_mm,
                                            bottom_mm=args.bottom_mm,
                                            color=_line_color(args.line_color))
            pages_out.append(render_on_lined(page, layout, writer, title,
                                             paras, rng, gen=gen))
    else:
        img = load_paper_file(args.paper, dpi)
        img, layout = analyze_paper(img, mode="auto")
        if args.preview:
            pv = img.copy()
            d = ImageDraw.Draw(pv)
            for y in layout["row_ys"]:
                d.line([(0, y), (pv.width, y)], fill=(255, 0, 0, 255), width=2)
            for x in layout["col_xs"]:
                d.line([(x, 0), (x, pv.height)], fill=(0, 0, 255, 255), width=2)
            pv.convert("RGB").save(_ensure_ext(args.out, "") + "_detect.png")
            print(f"✓ 检测预览: {_ensure_ext(args.out, '')}_detect.png"
                  f"（kind={layout['kind']}, rows={len(layout['row_ys'])},"
                  f" cols={len(layout['col_xs'])}, skew={layout['skew']:.2f}°）")
        if layout["kind"] == "grid":
            # 用检测到的行列构建 cell 布局
            ry, cx_ = layout["row_ys"], layout["col_xs"]
            page = img
            cell_v, cell_h = layout["pitch_v"], layout["pitch_h"]
            size = int(min(cell_v, cell_h) * 0.72)
            cur_r, cur_c = 1, 0
            rows, cols = len(ry) - 1, len(cx_) - 1

            def cc(r, c):
                return cx_[c] + cell_h / 2, ry[r] + cell_v / 2

            if title:
                w_total = sum(writer.char_width(ch, size) for ch in title)
                x = cx_[0] + ((cols) * cell_h - w_total) / 2
                for ch in title:
                    g, w, h = writer.glyph(ch, int(size * 1.02))
                    writer.paste(page, g, x + w / 2, ry[0] + cell_v / 2)
                    x += w * 1.1
                cur_r = 1
            for para in paras:
                cur_r += 1
                cur_c = 2
                i = 0
                while i < len(para):
                    ch = para[i]
                    if cur_c >= cols:
                        cur_c = 0
                        cur_r += 1
                    if cur_r >= rows:
                        print("[warn] 稿纸行数不够，剩余文字未写完",
                              file=sys.stderr)
                        break
                    if ch in NO_LINE_START and cur_c == 0 and cur_r > 0:
                        ccx, ccy = cc(cur_r - 1, cols - 1)
                        hang_punct(writer, page, ch, ccx, ccy, cell_h)
                        i += 1
                        continue
                    px, py = cc(cur_r, cur_c)
                    py += cell_v * rng.gauss(0, writer.p["drift_var"])
                    g, w, h = writer.glyph(ch, size)
                    writer.paste(page, g, px, py)
                    cur_c += 1
                    i += 1
            pages_out.append(page)
        elif layout["kind"] == "lined":
            pages_out.append(render_on_lined(img, layout, writer, title,
                                             paras, rng, gen=None))
        else:
            raise SystemExit("未能从这张纸上检测出横线/格线。"
                             "可用 --preview 查看检测情况，或改用 grid/lined 稿纸。")

    # 输出
    os.makedirs(os.path.dirname(os.path.abspath(_ensure_ext(args.out, ".pdf"))),
                exist_ok=True)
    pdf_path = _ensure_ext(args.out, ".pdf")
    rgb_pages = [p.convert("RGB") for p in pages_out]
    rgb_pages[0].save(pdf_path, save_all=True, append_images=rgb_pages[1:],
                      resolution=dpi)
    png_path = _ensure_ext(args.out, ".png")
    rgb_pages[-1].save(png_path, dpi=(dpi, dpi))
    print(f"✓ 完成: {pdf_path}")
    print(f"  末页预览: {png_path}  （共 {len(rgb_pages)} 页）")


def cmd_styles(_):
    print("可用笔迹样式:")
    for k, v in STYLES.items():
        font = v["font"]
        print(f"  {k:14s} {v.get('label',''):<14s} 字体: {font}")


def main():
    ap = argparse.ArgumentParser(description="手写体作文誊写引擎")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("styles", help="列出可用笔迹样式")

    p = sub.add_parser("paper", help="生成稿纸")
    p.add_argument("--kind", choices=["grid", "lined"], default="grid")
    p.add_argument("--out", required=True)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--cols", type=int, default=22)
    p.add_argument("--rows", type=int, default=24)
    p.add_argument("--cell-mm", type=float, default=8.0)
    p.add_argument("--pitch-mm", type=float, default=9.0)
    p.add_argument("--margin-mm", type=float, default=18.0)
    p.add_argument("--top-mm", type=float, default=25.0)
    p.add_argument("--bottom-mm", type=float, default=20.0)
    p.add_argument("--color", choices=["green", "red", "blue"], default="green")
    p.add_argument("--dirty", action="store_true", help="做旧模拟扫描件")
    p.add_argument("--skew", type=float, default=0.5, help="做旧时的旋转角(度)")
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("render", help="把文本写到稿纸上")
    p.add_argument("--text", required=True, help="文本文件（首行可为标题）")
    p.add_argument("--style", default="longcang", help="笔迹样式名")
    p.add_argument("--font", help="直接指定字体文件(覆盖 --style)")
    p.add_argument("--paper", required=True,
                   help="grid | lined | 稿纸图片/PDF路径")
    p.add_argument("--out", required=True, help="输出前缀（生成 .pdf/.png）")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--ink", choices=list(INKS), default="blueblack")
    p.add_argument("--preview", action="store_true",
                   help="输出线检测预览图（扫描件模式）")
    p.add_argument("--cols", type=int, default=22)
    p.add_argument("--rows", type=int, default=24)
    p.add_argument("--cell-mm", type=float, default=8.0)
    p.add_argument("--pitch-mm", type=float, default=9.0)
    p.add_argument("--margin-mm", type=float, default=18.0)
    p.add_argument("--top-mm", type=float, default=25.0)
    p.add_argument("--bottom-mm", type=float, default=20.0)
    p.add_argument("--line-color", choices=["green", "red", "blue"],
                   default="green")
    p.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    {"paper": cmd_paper, "render": cmd_render, "styles": cmd_styles}[args.cmd](args)


if __name__ == "__main__":
    main()
