#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_core.py — 字形与纸张底层引擎（供 write_core / server 使用）

只做两件事: ①按参数画标准稿纸(方格/横线) ②把单个字画成贴图(粗细/墨色/墨底实测)。
排版与坐标全部由前端决定; 本模块不再包含识别/排版逻辑。
"""
import io

from PIL import Image, ImageDraw, ImageFilter, ImageFont

INKS = {"black": (28, 28, 32), "blue": (30, 46, 100),
        "blueblack": (32, 48, 78), "pencil": (74, 74, 82),
        "red": (188, 39, 50), "green": (24, 116, 66), "sepia": (122, 74, 40)}
LINE_COLORS = {"green": (0, 150, 60), "red": (220, 80, 80), "blue": (70, 130, 200)}
NO_LINE_START = set("，。、；：？！）】》”’…—％%°℃,.%;:?!)]}>")
NO_LINE_END = set("（【《“‘([{<")
BASE_K = 0.47   # 兜底值: 字心 = 底线 - BASE_K×字号(墨迹底贴线); 实际值按字体实测, 见 ink_bottom_ratio

# ---------------- 字体墨底实测 ----------------
_INK_RATIO_CACHE = {}   # (font_path, weight) -> 墨底相对字心的偏移 / 字号
_PROBE_CHARS = "永国写作0123文字"


def ink_bottom_ratio(font_path, weight):
    """实测当前字体的墨迹底位置: 探针字按字号100渲染(anchor=mm 字心对齐),
    合并 alpha 包围盒, 墨底相对字心的偏移/字号。每款字体的字形在字身框里的
    位置不同, 固定常数只对校准过的字体成立, 换字体就会整体偏高/偏低。"""
    key = (font_path, int(weight))
    if key in _INK_RATIO_CACHE:
        return _INK_RATIO_CACHE[key]
    try:
        gf = GlyphFactory(font_path, (0, 0, 0), weight)
        top = bottom = None
        for ch in _PROBE_CHARS:
            t = gf.tile(ch, 100)
            bbox = t.getchannel("A").getbbox()
            if bbox:
                top = bbox[1] if top is None else min(top, bbox[1])
                bottom = bbox[3] if bottom is None else max(bottom, bbox[3])
        if bottom is None or top is None:
            ratio = BASE_K
        else:
            ratio = max(0.0, min(1.0, (bottom - t.height / 2) / 100.0))
    except Exception:
        ratio = BASE_K
    _INK_RATIO_CACHE[key] = ratio
    return ratio


def is_punct(ch):
    return ch in NO_LINE_START or ch in NO_LINE_END


def mm2px(mm, dpi):
    return int(round(mm / 25.4 * dpi))


def parse_text(t):
    lines = [s.strip() for s in t.replace("\r", "").split("\n") if s.strip()]
    paras = list(lines)
    title = None
    if len(paras) > 1 and len(paras[0]) <= 30:
        title = paras.pop(0)
    return title, paras


# ---------------- 字形工厂（离屏渲染 + 缓存） ----------------
_TILE_CACHE = {}          # 全局字贴缓存: 跨请求复用 (调参重渲时只重合成, 不重刻字)
_TILE_CACHE_MAX = 1200


class GlyphFactory:
    """单字渲染为 RGBA 贴图（含粗细/柔化）；旋转/透明度在贴图时应用。"""

    def __init__(self, font_path, ink, weight):
        self.path = font_path
        self.ink = ink
        self.weight = int(weight)
        self._fonts = {}

    def font(self, size):
        f = self._fonts.get(size)
        if f is None:
            f = ImageFont.truetype(self.path, size)
            self._fonts[size] = f
        return f

    def width(self, ch, size):
        return max(1.0, self.font(int(size)).getlength(ch))

    def tile(self, ch, size):
        size = round(size / 2) * 2            # 字号量化: 减少 sizeVar 引起的变体
        key = (self.path, self.ink, self.weight, ch, size)
        g = _TILE_CACHE.get(key)
        if g is not None:
            return g
        # 加粗/减细在 4× 超采样上做再缩回: 原分辨率腐蚀会把细笔画吃断成糊斑
        SS = 4 if self.weight else 1
        s = max(8, int(size)) * SS
        f = self.font(s)
        sw = max(0, round(self.weight * max(0.7, s * 0.012)))
        pad = int(s * 0.35) + 8 + sw * 2
        w, h = int(s * 1.3) + pad * 2, int(s * 1.7) + pad * 2
        tile = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(tile)
        d.text((w // 2, h // 2), ch, font=f, fill=self.ink + (255,),
               anchor="mm", stroke_width=sw, stroke_fill=self.ink + (255,))
        if self.weight < 0:
            k = 5 if self.weight == -1 else 9    # 4×图上腐蚀 ≈ 减细 0.6 / 1.1px
            a = tile.getchannel("A")
            bbox = a.getbbox()
            if bbox:
                # 只腐蚀字迹包围盒: 画布大部分是空白, 全幅腐蚀浪费 ~7 倍时间
                x0 = max(0, bbox[0] - k); y0 = max(0, bbox[1] - k)
                x1 = min(w, bbox[2] + k); y1 = min(h, bbox[3] + k)
                a.paste(a.crop((x0, y0, x1, y1)).filter(ImageFilter.MinFilter(k)),
                        (x0, y0))
            tile.putalpha(a)
        if SS > 1:
            tile = tile.resize((w // SS, h // SS), Image.LANCZOS)
        tile = tile.filter(ImageFilter.GaussianBlur(0.45))
        if len(_TILE_CACHE) >= _TILE_CACHE_MAX:
            _TILE_CACHE.clear()
        _TILE_CACHE[key] = tile
        return tile


def paste_glyph(page, tile, cx, cy, rot_deg, alpha):
    t = tile.rotate(rot_deg, resample=Image.BICUBIC, expand=True) if abs(rot_deg) > 0.01 else tile
    if alpha < 1.0:
        t = t.copy()
        t.putalpha(t.getchannel("A").point(lambda v: int(v * alpha)))
    x = max(0, min(page.width - t.width, int(round(cx - t.width / 2))))
    y = max(0, min(page.height - t.height, int(round(cy - t.height / 2))))
    page.alpha_composite(t, (x, y))


def scribble(draw, cx, cy, size, ink, rng):
    w = max(1, int(size * 0.07))
    for sgn in (1, -1):
        y1 = cy + sgn * size * .15 + rng.uniform(-2, 2)
        y2 = cy - sgn * size * .15 + rng.uniform(-2, 2)
        draw.line([(cx - size * .55, y1), (cx + size * .55, y2)],
                  fill=ink + (210,), width=w)
    draw.line([(cx - size * .4, cy - size * .26), (cx + size * .44, cy + size * .26)],
              fill=ink + (180,), width=max(1, int(size * 0.05)))


# ---------------- 稿纸 ----------------
def draw_grid_paper(dpi, cols, rows, cell_mm, color):
    W, H = mm2px(210, dpi), mm2px(297, dpi)
    page = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(page)
    cell = mm2px(cell_mm, dpi)
    x0 = (W - cols * cell) // 2
    y0 = mm2px(20, dpi)
    lw = max(1, round(dpi / 120))
    for i in range(cols + 1):
        x = x0 + i * cell
        d.line([(x, y0), (x, y0 + rows * cell)], fill=color, width=lw)
    for j in range(rows + 1):
        y = y0 + j * cell
        d.line([(x0, y), (x0 + cols * cell, y)], fill=color, width=lw)
    d.rectangle([x0, y0, x0 + cols * cell, y0 + rows * cell],
                outline=color, width=max(2, round(dpi / 80)))
    layout = {"kind": "grid", "x0": x0, "y0": y0, "cell": cell,
              "cols": cols, "rows": rows, "cellMM": cell_mm, "W": W, "H": H}
    return page, layout


def draw_lined_paper(dpi, pitch_mm, color, rows=None):
    W, H = mm2px(210, dpi), mm2px(297, dpi)
    page = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(page)
    x0, x1 = mm2px(18, dpi), W - mm2px(18, dpi)
    y0 = mm2px(24, dpi)
    y_end = H - mm2px(18, dpi)
    pitch = mm2px(pitch_mm, dpi)
    if rows:
        pitch = (y_end - y0) // int(rows)              # 行数优先: 均分行距
        row_ys = [y0 + i * pitch for i in range(int(rows))]
        lw = max(1, round(dpi / 120))
        for yy in row_ys:
            d.line([(x0, yy), (x1, yy)], fill=color, width=lw)
    else:
        lw = max(1, round(dpi / 120))
        row_ys = []
        y = y0
        while y <= y_end:
            d.line([(x0, y), (x1, y)], fill=color, width=lw)
            row_ys.append(y)
            y += pitch
    d.line([(mm2px(10, dpi), mm2px(8, dpi)), (mm2px(10, dpi), H - mm2px(8, dpi))],
           fill=(215, 90, 90), width=max(1, round(dpi / 150)))
    layout = {"kind": "lined", "x0": x0, "x1": x1, "rowYs": row_ys,
              "pitch": pitch, "W": W, "H": H}
    return page, layout


# ---------------- 排版 ----------------
# ---------------- 上传稿纸检测 ----------------
# ---------------- 渲染主流程 ----------------
# ---------------- 导出辅助 ----------------
def pages_to_pdf_bytes(pages, dpi):
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True,
                  append_images=pages[1:], resolution=dpi)
    return buf.getvalue()


def page_png_bytes(page):
    buf = io.BytesIO()
    page.save(buf, format="PNG")
    return buf.getvalue()


def preview_b64(page, width=720):
    k = min(1.0, width / page.width)
    small = page.resize((int(page.width * k), int(page.height * k)),
                        Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=88)   # 预览仅展示: JPEG 编码快、体积小
    import base64
    return base64.b64encode(buf.getvalue()).decode()


# ---------------- 标尺预览 ----------------
