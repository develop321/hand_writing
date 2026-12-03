#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_core.py — 誊写渲染引擎（后端核心）

把电子文本按参数"誊写"到稿纸（方格/横线/上传稿纸），输出逐页图像。
与浏览器无关：同参数同种子 → 输出一致。

规则: 首行较短=标题(居中)；段首缩进两格；行首标点悬挂到上行末；
      涂改率=写错→划掉→旁补正确字；凌乱度=行波浪+漂移+字距松紧。
"""
import io
import math
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "pipeline")
if PIPE not in sys.path:
    sys.path.insert(0, PIPE)
from make_font import strong_centers, lattice_fit, line_centers  # 网格检测复用

NO_LINE_START = set("，。、；：？！）】》”’…—％%°℃,.%;:?!)]}>")
NO_LINE_END = set("（【《“‘([{<")
INKS = {"black": (28, 28, 32), "blue": (30, 46, 100),
        "blueblack": (32, 48, 78), "pencil": (74, 74, 82),
        "red": (188, 39, 50), "green": (24, 116, 66), "sepia": (122, 74, 40)}
LINE_COLORS = {"green": (0, 150, 60), "red": (220, 80, 80), "blue": (70, 130, 200)}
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
def flow_grid_slots(title, paras, rows, cols):
    """方格槽位: [{page,row,col,ch,hang?/title?}]（跨页续写不缩进；段首缩进两格）"""
    slots = []
    page, r, c, first = 0, 1 if title else 0, 0, True
    if title:
        for ch in title:
            slots.append({"page": 0, "row": 0, "col": -1, "ch": ch, "title": True})
    for para in paras:
        if not first:
            r += 1
        first = False
        if r >= rows:
            page += 1; r = 0
        c = 2
        for ch in para:
            if c >= cols:
                r += 1; c = 0
                if r >= rows:
                    page += 1; r = 0
            if ch in NO_LINE_START and c == 0:
                slots.append({"page": page, "row": r - 1, "col": cols - 1,
                              "ch": ch, "hang": True})
                continue
            slots.append({"page": page, "row": r, "col": c, "ch": ch})
            c += 1
    return slots


def flow_lined_seq(title, paras, layout, gf, base_size, P2, rng):
    """横线序列: [{page,line,x,ch,big?/small?}]
    layout.cpr=每行字数: 固定字距均匀落格, 字居中于格; 无则按笔迹自然字宽推进"""
    seq = []
    row_ys = layout["rowYs"]
    n_lines = len(row_ys)
    cpr = layout.get("cpr") or 0
    x0, x1 = layout["x0"], layout["x1"]
    cell = (x1 - x0) / cpr if cpr else 0
    page, line = 0, (1 if title else 0)
    if title:
        tsize = base_size * 1.12
        tw = sum(gf.width(ch, tsize) * 1.15 for ch in title)
        tx = max(x0, (layout["W"] - tw) / 2)
        for ch in title:
            seq.append({"page": 0, "line": 0, "x": tx, "ch": ch, "big": True})
            tx += gf.width(ch, tsize) * 1.15
    first = True
    for para in paras:
        if not first:
            line += 1
        first = False
        if line >= n_lines:
            page += 1; line = 0
        col = 0
        if cell:
            col = 2                                  # 段首缩进两格
        else:
            x = x0 + base_size * 2
        i = 0
        while i < len(para):
            ch = para[i]
            w = gf.width(ch, base_size)
            if cell:
                if col >= cpr or (ch == " " and col > 0 and col + 0.5 > cpr):
                    col = 0
                    line += 1
                    if line >= n_lines:
                        page += 1; line = 0
                if ch == " ":
                    col += 0.5; i += 1; continue
                if col == 0 and line > 0 and ch in NO_LINE_START:
                    # 行首标点: 悬挂到上行末格
                    seq.append({"page": page, "line": line - 1, "small": True,
                                "x": x0 + (cpr - 1) * cell + (cell - w) / 2, "ch": ch})
                    i += 1; continue
                seq.append({"page": page, "line": line,
                            "x": x0 + col * cell + (cell - w) / 2, "ch": ch})
                col += 1
                i += 1
                continue
            if ch == " ":
                x += base_size * 0.5; i += 1; continue
            if x + w * 1.15 > x1:
                line += 1
                if line >= n_lines:
                    page += 1; line = 0
                x = x0
                if ch in NO_LINE_START:
                    seq.append({"page": page, "line": line - 1,
                                "x": x1 - w * 0.6, "ch": ch, "small": True})
                    i += 1; continue
            seq.append({"page": page, "line": line, "x": x, "ch": ch})
            x += w * (1 + rng.gauss(0, P2["spaceVar"] / 2)) + rng.uniform(0, base_size * 0.03)
            i += 1
    return seq


# ---------------- 上传稿纸检测 ----------------
def crop_white_page(gray, frac=0.30):
    """扫描件黑边/照片深色背景: 裁出中间的白色页面区域。
    按行/列统计亮像素占比, 取最大连续超阈值区段(扫描白边/噪点不会截断页面);
    首选阈值找不到占半幅以上的区段时, 降低阈值重试(偏灰的照片纸)。
    区段判定前做闭运算: 彩色/黑色格线行自身是暗的, 会把白页切成碎段。"""
    h, w = gray.shape
    best = None
    for thr in (170, 140, 120):
        mask = gray > thr

        def widest(profile):
            good = (profile > frac).astype(float)
            k = 11                                    # 闭运算: 桥接 ≤10px 的线行缺口
            good = np.convolve(good, np.ones(k), mode="same") > 0
            runs, start = [], None
            for i, v in enumerate(list(good) + [False]):
                if v and start is None:
                    start = i
                elif not v and start is not None:
                    runs.append((start, i))
                    start = None
            return max(runs, key=lambda r: r[1] - r[0]) if runs else None

        rs = widest(mask.mean(axis=1))
        cs = widest(mask.mean(axis=0))
        if rs and cs and rs[1] - rs[0] >= h * .5 and cs[1] - cs[0] >= w * .5:
            best = (rs, cs)
            break
    if not best:
        return gray
    (y0, y1), (x0, x1) = best
    pad = 3                                  # 内缩: 避开扫描边缘暗晕
    y0, y1 = max(0, y0 + pad), min(h, y1 - pad)
    x0, x1 = max(0, x0 + pad), min(w, x1 - pad)
    if y1 - y0 < 100 or x1 - x0 < 100:
        return gray
    return gray[y0:y1, x0:x1]


def band_rows(lines):
    """长短间隔交替的稿纸(格行+缝/辅助行): 等距晶格会把行数加倍。
    对间隔做 3px 分箱, 只看占比≥8%的众数箱(漏检造成的稀疏倍间隔不参与),
    相邻众数箱之间的最大空隙即两簇分界; 两簇各占≥25%且长/短≥1.45 时判为辅助行式。
    返回(格顶线, 是否辅助行式, 格高)。"""
    lines = list(lines)
    if len(lines) < 5:
        return lines, False, 0.0
    iv = np.diff(np.asarray(lines, dtype=float))
    n = len(iv)
    bins = (iv // 3).astype(int) * 3
    vals, counts = np.unique(bins, return_counts=True)
    pop = [(int(v), int(c)) for v, c in zip(vals, counts) if c >= max(2, n * 0.08)]
    if len(pop) < 2:
        return lines, False, 0.0
    gaps = [(pop[i + 1][0] - pop[i][0], i) for i in range(len(pop) - 1)]
    _, j = max(gaps)
    lo_pop, hi_pop = pop[:j + 1], pop[j + 1:]
    c_lo = sum(c for _, c in lo_pop); c_hi = sum(c for _, c in hi_pop)
    lo_bin = max(v for v, _ in lo_pop); hi_bin = min(v for v, _ in hi_pop)
    sep = (lo_bin + hi_bin) / 2
    lo_core = iv[iv <= sep]
    hi_core = iv[(iv > sep) & (iv < hi_bin * 1.5)]
    if len(lo_core) == 0 or len(hi_core) == 0:
        return lines, False, 0.0
    lo_mean, hi_mean = float(lo_core.mean()), float(hi_core.mean())
    if c_lo < n * 0.25 or c_hi < n * 0.25 or hi_mean < lo_mean * 1.45:
        return lines, False, 0.0
    tall = float(np.median(hi_core))
    keep = [lines[i] for i in range(len(lines) - 1) if iv[i] > sep]
    if len(keep) < 2:
        return lines, False, 0.0
    return keep, True, tall


def band_group_lines(lines):
    """多细线带稿纸(每书写行内含2~5条细线): 对间隔序列的**差分**做自相关找重复周期,
    按周期取带首线作为书写行。返回带首线列表或 None(无显著周期)。
    用差分是因为透视渐变会让间隔单调爬坡, 原序列自相关≈1 必然误判。"""
    iv = np.diff(np.asarray(lines, dtype=float))
    n = len(iv)
    if n < 8:
        return None
    # 均匀性门槛: 间隔近似恒定的普通晶格没有"带"结构, 不做分组
    if float(np.std(iv)) / max(1e-6, float(np.mean(iv))) < 0.08:
        return None
    # 多线带必须是真正的多众数结构: 至少两个间隔众数箱各占 ≥25%
    # (少数孤立的段缝/漏检倍间隔会让两条尖峰在某个 lag 偶然对齐, 不得触发分组)
    bins_g = (iv // 3).astype(int) * 3
    vals_g, counts_g = np.unique(bins_g, return_counts=True)
    big = int((counts_g >= n * 0.25).sum())
    if big < 2:
        return None
    div = np.diff(iv)                        # 去趋势: 爬坡序列的差分≈常数
    if float(np.std(div)) < 1e-6:
        return None
    best_lag, best_score = None, 0.0
    for lag in range(2, min(9, n // 2)):
        a, b = div[:-lag], div[lag:]
        va, vb = a - a.mean(), b - b.mean()
        denom = float(np.sqrt((va ** 2).sum() * (vb ** 2).sum()))
        if denom == 0:
            continue
        score = float((va * vb).sum() / denom)
        if score > best_score:
            best_score, best_lag = score, lag
    if best_lag is None or best_score < 0.55:
        return None
    period = float(np.median([lines[i + best_lag] - lines[i]
                              for i in range(len(lines) - best_lag)]))
    if period < 20:
        return None
    tops = list(lines[0::best_lag])
    if len(tops) < 4:
        return None
    # 方格实际高度 = 组首线到组内下一条线(格底), 不含辅助空隙
    cell_h = float(np.median([lines[i + 1] - lines[i]
                              for i in range(0, len(lines) - 1, best_lag)]))
    return tops, cell_h


def ruled_extent(work, ry, k_back):
    """横线纸: 检出横线的横向范围 → (左端, 右端), work 像素。"""
    dark = work < 170
    ls, rs = [], []
    for y in ry:
        y = int(round(y))
        band = dark[max(0, y - 1):y + 2, :]
        if band.size == 0:
            continue
        on = np.where(band.mean(axis=0) >= 0.6)[0]
        if len(on) > 20:
            ls.append(on[0]); rs.append(on[-1])
    if len(ls) < max(2, len(ry) // 3):
        return None
    return float(np.median(ls)), float(np.median(rs))


def _row_ink(work, y, bg=None):
    """该行的相对暗度: 相对背景的暗像素量(0..1). 淡线(仅比背景暗十来级)也能计到。"""
    y = int(round(y))
    band = work[max(0, y - 2):y + 3, :]
    if band.size == 0:
        return 0.0
    if bg is None:
        bg = int(np.median(work))
    return float(np.clip(bg - band.astype(int) - 3, 0, None).sum() / (band.size * max(1, bg)))


def fill_line_gaps(lines, work=None):
    """漏检补线: 浅色线部分漏检时, 间隔成倍空洞(≈中位数整数倍)处按倍数均匀补插。
    给出 work 图时, 只在空洞分点处确有(淡)线墨迹才补——纯空白是稿纸刻意的段间空隙。
    辅助行式的交替间隔由调用方先行判定, 不会走到这里。"""
    lines = list(lines)
    if len(lines) < 3:
        return lines
    med = float(np.median(np.diff(lines)))
    if med <= 0:
        return lines
    ref = 0.0
    if work is not None:
        ref = float(np.median([_row_ink(work, y) for y in lines]))
    out = [lines[0]]
    for a, b in zip(lines[:-1], lines[1:]):
        gap = b - a
        k = int(round(gap / med))
        if k > 1 and abs(gap - k * med) <= 0.55 * med:
            for j in range(1, k):
                pos = a + gap * j / k
                if work is not None and ref > 0 and _row_ink(work, pos) < 0.08 * ref:
                    continue                       # 空白段缝: 不补
                out.append(int(round(pos)))
        out.append(b)
    return out


def detect_paper(image_path, paper_w_mm=210.0, deskew_out=None):
    """检测上传稿纸: 裁白页 → 去斜 → (输出 deskew_out) → 对比度自适应+放大 → 栅格检测。
    返回坐标均相对裁剪后的页面; pitchV/H 为毫米。"""
    from PIL import ImageOps
    orig = Image.open(image_path).convert("L")
    gray = crop_white_page(np.asarray(orig))
    orig = Image.fromarray(gray)
    skew = estimate_skew(gray)
    if abs(skew) > 0.05:
        orig = orig.rotate(skew, resample=Image.BILINEAR, fillcolor=252)
        gray = np.asarray(orig)
    if deskew_out:
        orig.convert("RGB").save(deskew_out)
    work = gray
    if work.shape[1] < 1200:                 # 小图放大: 细线更易检出
        k = 1200.0 / work.shape[1]
        work = np.asarray(Image.fromarray(work).resize(
            (int(work.shape[1] * k), int(work.shape[0] * k)), Image.BILINEAR))
    work = np.asarray(ImageOps.autocontrast(Image.fromarray(work), cutoff=1))
    ry, band_v, tall_v = band_rows(lattice_fit(strong_centers(line_centers(work, 0, 0.22))))
    cx, band_h, tall_h = band_rows(lattice_fit(strong_centers(line_centers(work, 1, 0.22))))
    cell_h_work = tall_v if band_v else 0.0
    cell_h_px = 0
    cell_w_px = 0
    if band_v:
        ry = fill_line_gaps(ry)              # 格顶序列里的倍间隔 = 漏检行, 补插
    if not band_v:
        ry = fill_line_gaps(ry, work)        # 浅色线漏检: 空洞处有淡线才补(段缝不补)
        grp = band_group_lines(ry)           # 多细线带稿纸: 按周期取书写行
        if grp:
            ry, cell_h_work = grp
    if not band_h:
        cx = fill_line_gaps(cx)
        grp = band_group_lines(cx)
        if grp:
            cx, _ = grp
    # 页框线剔除: 首线若紧挨下一条线(<0.8×间距), 它是纸张边框而非格线
    # (边框贴着首行格; 正常格线相邻间距恒为 1×行距), 只剔首条, 不伤正常格线
    if len(ry) > 2:
        med_y = float(np.median(np.diff(ry)))
        if med_y > 0 and ry[1] - ry[0] < 0.8 * med_y:
            ry = ry[1:]
    if len(cx) > 2:
        med_x = float(np.median(np.diff(cx)))
        if med_x > 0 and cx[1] - cx[0] < 0.8 * med_x:
            cx = cx[1:]
    pxmm = orig.width / float(paper_w_mm)
    det_w = work.shape[1]
    k_back = orig.width / float(det_w)
    h, w = gray.shape
    bg = float(np.median(gray))
    central = gray[int(h*.15):int(h*.85), int(w*.15):int(w*.85)]
    if float((central < bg - 40).mean()) < 0.004:
        # 白纸/纸条/合同页等无(明显)格线: 默认横线布局, 行数按页高估算
        pitch_mm = 9.0
        pitch_px = pitch_mm * pxmm
        top = int(orig.height * 0.08)
        left = int(orig.width * 0.10)
        rows = max(8, min(40, int((orig.height * 0.84) / max(20, pitch_px))))
        row_ys_px = [top + int(i * pitch_px) for i in range(rows)]
        return {"kind": "lined", "rows": rows, "cols": 0,
                "pitchV_mm": pitch_mm, "pitchH_mm": 0,
                "left_px": left, "top_px": top,
                "row_ys_px": row_ys_px, "col_xs_px": [], "cell_h_px": 0, "cell_w_px": 0,
                "w_px": orig.width, "h_px": orig.height, "skew": round(skew, 2)}
    if len(cx) >= 4:
        kind = "grid"
        # 简化模型: 网格 = 一张均匀大格子, row_ys 直接给"书写线"(实线格底)。
        # 成对纸(虚线顶+实线底): 书写线 = 格顶+格高; 普通纸: 每条线的下一格底。
        # 前端不再建模格高/缝隙, 用户拖框拟合 左/右/下 三面即可。
        pitchV = (np.median(np.diff(ry)) * k_back / pxmm) if len(ry) > 1 else 8.0
        pitchH = (np.median(np.diff(cx)) * k_back / pxmm) if len(cx) > 1 else 8.0
        left = int(round(cx[0] * k_back))
        if band_v:
            ch = int(round(cell_h_work * k_back))
            row_ys_px = [int(round(y * k_back)) + ch for y in ry]
        else:
            row_ys_px = [int(round(y * k_back)) for y in ry[1:]]
        col_xs_px = [int(round(x * k_back)) for x in (cx if band_h else cx[:-1])]
        rows = max(1, len(row_ys_px))
        cols = max(1, len(col_xs_px))
        # 超出纸面的尾"行"是页边截断的残行, 剔除
        while len(row_ys_px) > 1 and row_ys_px[-1] > orig.height:
            row_ys_px.pop()
        rows = len(row_ys_px)
        pitchV_px = float(np.median(np.diff(row_ys_px))) if len(row_ys_px) > 1 else pitchV * pxmm
        top = int(round(row_ys_px[0] - pitchV_px))   # 框顶 = 首行书写线的格顶(推导, 非拟合面)
        cell_h_px = 0
        cell_w_px = 0
    else:
        kind = "lined"
        # 首/末"线"若是孤立框线 → 剔除: 与相邻线间距>1.5×行距, 或贴着页边(<0.5×行距)
        if len(ry) > 2:
            med_r = float(np.median(np.diff(ry)))
            if (ry[-1] - ry[-2] > 1.5 * med_r) or (work.shape[0] - ry[-1] < 0.5 * med_r):
                ry = ry[:-1]
            if len(ry) > 2 and ((ry[1] - ry[0] > 1.5 * med_r) or ry[0] < 0.5 * med_r):
                ry = ry[1:]
        rows = max(1, len(ry)); cols = 0
        pitchV = (np.median(np.diff(ry)) * k_back / pxmm) if len(ry) > 1 else 9.0
        # 横线纸按用户模型均等化: 首末真实线锚定, 中间均匀分布
        # (个别淡线漏检/段缝不再影响线位——拟合一条线, 全部跟着对)
        if len(ry) > 2:
            first, last = float(ry[0]), float(ry[-1])
            ry = [first + (last - first) * i / (len(ry) - 1) for i in range(len(ry))]
        ext = ruled_extent(work, ry, k_back)         # 横线的横向范围
        if ext:
            left = int(round(ext[0] * k_back))
            pitchH = (ext[1] - ext[0]) * k_back / pxmm   # 横线宽 mm
        else:
            left = int(round(orig.width * 0.12)); pitchH = 0
        top = int(round(ry[0] * k_back)) if ry else 0
        row_ys_px = [int(round(y * k_back)) for y in ry]
        col_xs_px = []
    return {"kind": kind, "rows": rows, "cols": cols,
            "pitchV_mm": round(float(pitchV), 2), "pitchH_mm": round(float(pitchH), 2),
            "left_px": left, "top_px": top,
            "row_ys_px": row_ys_px, "col_xs_px": col_xs_px,
            "cell_h_px": cell_h_px, "cell_w_px": cell_w_px,
            "w_px": orig.width, "h_px": orig.height, "skew": round(skew, 2)}


def estimate_skew(gray):
    small = Image.fromarray(gray).resize((max(2, gray.shape[1] // 4),
                                          max(2, gray.shape[0] // 4)))
    best, best_score = 0.0, -1.0
    for ang in np.arange(-3, 3.01, 0.25):
        rot = small.rotate(float(ang), resample=Image.BILINEAR, fillcolor=255)
        g = np.asarray(rot)
        bg = float(np.median(g))
        prof = np.minimum(np.clip(bg - g.astype(np.float32) - 8, 0, None) / 70.0,
                          1.0).mean(axis=1)
        score = float(np.sort(prof)[-60:].sum())
        if score > best_score:
            best_score, best = score, float(ang)
    return best


def pdf_first_page_png(pdf_path, png_path, dpi=200):
    """macOS sips: PDF 第1页 → PNG"""
    r = subprocess.run(["sips", "-s", "format", "png", "-s", "dpiHeight", str(dpi),
                        "-s", "dpiWidth", str(dpi), pdf_path, "--out", png_path],
                       capture_output=True, timeout=120)
    return r.returncode == 0 and os.path.exists(png_path)


# ---------------- 渲染主流程 ----------------
def render(params):
    """params(dict) → {"pages": [RGB Image], "layouts": [...], "status": str}"""
    text = params.get("text", "")
    title, paras = parse_text(text)   # 空正文 = 仅稿纸预览

    dpi = int(params.get("dpi", 200))
    ink = INKS.get(params.get("ink", "blueblack"), INKS["blueblack"])
    weight = int(params.get("weight", 0))
    sscale = max(0.3, min(1.5, float(params.get("sizeScale", 1.0))))   # 字体大小(占格比)
    seed_str = str(params.get("seed", "42"))
    seed = 42
    for c in seed_str:
        seed = (seed * 31 + ord(c)) & 0xFFFFFFFF
    rng = random.Random(seed)
    phase = rng.uniform(0, math.tau)

    P = {"sizeVar": params.get("sizeVar", 0.05), "rotVar": params.get("rotVar", 1.8),
         "driftVar": params.get("driftVar", 0.06), "spaceVar": params.get("spaceVar", 0.1),
         "alphaMin": params.get("alphaMin", 185), "corrRate": params.get("corrRate", 0) / 100.0,
         "messy": params.get("messy", 0) / 100.0}
    m = P["messy"]
    P2 = dict(P)
    P2["rotVar"] = P["rotVar"] * (1 + m * 1.6)
    P2["driftVar"] = P["driftVar"] * (1 + m * 2.5)
    P2["spaceVar"] = P["spaceVar"] * (1 + m * 2.0)

    gf = GlyphFactory(params["font_path"], ink, weight)
    b_k = ink_bottom_ratio(params["font_path"], weight)   # 本字体的墨底实测值
    pool = sorted({c for c in (title or "") + "".join(paras)
                   if not is_punct(c) and c != " "})

    def should_correct():
        return (P["corrRate"] > 0 and len(pool) > 1 and rng.random() < P["corrRate"])

    def wrong_char():
        return pool[rng.randrange(len(pool))] if pool else "x"

    paper = params.get("paper", {})
    kind = paper.get("kind", "grid")
    color = LINE_COLORS.get(paper.get("lineColor", "green"), LINE_COLORS["green"])

    pages = []   # RGBA
    layouts = []

    if kind == "grid":
        page, layout = draw_grid_paper(dpi, int(paper.get("cols", 22)),
                                       int(paper.get("rows", 24)),
                                       float(paper.get("cellMM", 8)), color)
        layouts.append(layout)
        slots = flow_grid_slots(title, paras, layout["rows"], layout["cols"])
        n_pages = max([1] + [x["page"] + 1 for x in slots])
        while len(pages) < n_pages:
            np_, nl = draw_grid_paper(dpi, layout["cols"], layout["rows"],
                                      layout["cellMM"], color)
            pages.append(np_.convert("RGBA")); layouts.append(nl)
        size0 = layout["cell"] * 0.78 * sscale
        for s in slots:
            pg = pages[min(s["page"], len(pages) - 1)]
            L = layouts[min(s["page"], len(pages) - 1)]
            cell = L["cell"]
            d = ImageDraw.Draw(pg)
            if s.get("title"):
                continue
            cx = L["x0"] + s["col"] * cell + cell / 2 + math.sin(s["row"] * .8 + phase) * m * .15 * cell
            cy = (L["y0"] + (s["row"] + 1) * cell - size0 * b_k     # 贴格底线
                  + math.sin(s["row"] * 1.9 + phase) * m * .30 * cell
                  + rng.gauss(0, P2["driftVar"]) * cell)
            if s.get("hang"):
                tile = gf.tile(s["ch"], cell * 0.5)
                paste_glyph(pg, tile, L["x0"] + (s["col"] + .72) * cell,
                            L["y0"] + (s["row"] + 1) * cell - cell * 0.5 * b_k, 0, 1)
                continue
            rot = rng.gauss(0, P2["rotVar"])
            alpha = P["alphaMin"] / 255 + rng.random() * (1 - P["alphaMin"] / 255)
            if should_correct():
                wc = wrong_char()
                tile_w = gf.tile(wc, size0)
                paste_glyph(pg, tile_w, cx, cy, rot, 1)
                scribble(d, cx, cy, size0, ink, rng)
                paste_glyph(pg, gf.tile(s["ch"], size0 * 0.55),
                            cx + cell * .06, cy - size0 * .85, 0, 1)
                continue
            paste_glyph(pg, gf.tile(s["ch"], size0), cx, cy, rot, alpha)
        if title:
            L = layouts[0]
            tsize = size0 * 1.05
            tw = sum(gf.width(ch, tsize) * 1.1 for ch in title)
            tx = L["x0"] + (L["cols"] * L["cell"] - tw) / 2
            for ch in title:
                paste_glyph(pages[0], gf.tile(ch, tsize),
                            tx + gf.width(ch, tsize) / 2, L["y0"] + L["cell"] - tsize * b_k,
                            rng.gauss(0, P2["rotVar"]), 1)
                tx += gf.width(ch, tsize) * 1.1
    elif kind == "lined":
        page, layout = draw_lined_paper(dpi, float(paper.get("pitchMM", 9)), color,
                                        rows=int(paper.get("rows", 0)) or None)
        layouts.append(layout)
        base_size = layout["pitch"] * 0.70 * sscale
        seq = flow_lined_seq(title, paras, layout, gf, base_size, P2, rng)
        n_pages = max([1] + [x["page"] + 1 for x in seq])
        while len(pages) < n_pages:
            np_, nl = draw_lined_paper(dpi, float(paper.get("pitchMM", 9)), color,
                                       rows=int(paper.get("rows", 0)) or None)
            pages.append(np_.convert("RGBA")); layouts.append(nl)
        for s in seq:
            pg = pages[min(s["page"], len(pages) - 1)]
            L = layouts[min(s["page"], len(pages) - 1)]
            pitch = L["pitch"]
            d = ImageDraw.Draw(pg)
            size = base_size * (1.12 if s.get("big") else (0.7 if s.get("small") else 1))
            y = (L["rowYs"][s["line"]] - size * b_k          # 贴行线(底线)
                 + math.sin(s["line"] * 1.9 + phase) * m * .22 * pitch
                 + rng.gauss(0, P2["driftVar"]) * pitch)
            if not s.get("big") and not s.get("small") and should_correct():
                wc = wrong_char()
                w = gf.width(s["ch"], base_size)
                paste_glyph(pg, gf.tile(wc, base_size), s["x"] + w / 2, y, 0, 1)
                scribble(d, s["x"] + w / 2, y, base_size, ink, rng)
                paste_glyph(pg, gf.tile(s["ch"], base_size * .55),
                            s["x"] + w / 2, y - base_size * .85, 0, 1)
                continue
            rot = 0 if (s.get("big") or s.get("small")) else rng.gauss(0, P2["rotVar"])
            alpha = P["alphaMin"] / 255 + rng.random() * (1 - P["alphaMin"] / 255)
            tile = gf.tile(s["ch"], size)
            paste_glyph(pg, tile, s["x"] + gf.width(s["ch"], base_size) / 2, y, rot, alpha)
    else:  # upload
        up = paper.get("upload_path")
        if not up or not os.path.exists(up):
            raise ValueError("未找到上传的稿纸图片")
        base_img = Image.open(up).convert("RGB")
        kind_u = paper.get("d_kind", "grid")
        pxmm = base_img.width / float(paper.get("paper_w_mm", 210) or 210)
        pitch_px = max(20, float(paper.get("d_pitchV", paper.get("d_pitch", 8))) * pxmm)
        pitchH_px = max(20, float(paper.get("d_pitchH", paper.get("d_pitch", 8))) * pxmm)
        top = int(paper.get("d_top", 0)) or int(base_img.height * 0.07)
        left = int(paper.get("d_left", 0)) or int(base_img.width * 0.10)
        d_rows = max(2, int(paper.get("d_rows", 0) or
                            (base_img.height - top) / pitch_px))
        # 真实线位优先(逐条检测线, 非均匀行距也能贴合); 无则退回均匀重建
        rys_in = paper.get("d_row_ys") or []
        if len(rys_in) >= 2:
            row_ys = [max(0, int(round(float(v)))) for v in rys_in]
        else:
            row_ys = [int(top + i * pitch_px) for i in range(d_rows)]
        if kind_u == "grid":
            cxs_in = paper.get("d_col_xs") or []
            if len(cxs_in) >= 2:
                col_xs = [max(0, int(round(float(v)))) for v in cxs_in]
            else:
                d_cols = max(2, int(paper.get("d_cols", 0) or
                                    (base_img.width - left) / pitchH_px))
                col_xs = [int(left + i * pitchH_px) for i in range(d_cols)]
            layout = {"kind": "grid", "rowYs": row_ys, "colXs": col_xs,
                      "pitchV": pitch_px, "pitchH": pitchH_px,
                      "left": left, "top": top,
                      "rows": len(row_ys), "cols": len(col_xs)}
            slots = flow_grid_slots(title, paras, len(row_ys), len(col_xs))
            n_pages = max([1] + [x["page"] + 1 for x in slots])
            for i in range(n_pages):
                if i == 0:
                    pages.append(base_img.convert("RGBA")); layouts.append(layout)
                else:
                    c2 = base_img.copy()
                    pages.append(c2.convert("RGBA")); layouts.append(layout)
            xs, ys = layout["colXs"], layout["rowYs"]
            pH_m = float(np.median(np.diff(xs))) if len(xs) > 1 else float(layout["pitchH"])
            pV_m = float(np.median(np.diff(ys))) if len(ys) > 1 else float(layout["pitchV"])
            size = min(pV_m, pH_m) * 0.80 * sscale      # 占大格 80%, 字底贴书写线
            for s in slots:
                pg = pages[min(s["page"], len(pages) - 1)]
                d = ImageDraw.Draw(pg)
                if s.get("title"):
                    continue
                cx = xs[s["col"]] + pH_m / 2
                cy = (ys[s["row"]] - size * b_k      # ys=书写线(实线格底), 字底贴线
                      + math.sin(s["row"] * 1.9 + phase) * m * .30 * pV_m
                      + rng.gauss(0, P2["driftVar"]) * size)
                if s.get("hang"):
                    paste_glyph(pg, gf.tile(s["ch"], size * .55),
                                xs[s["col"]] + pH_m * .72,
                                ys[s["row"]] - size * .55 * b_k, 0, 1)
                    continue
                rot = rng.gauss(0, P2["rotVar"])
                alpha = P["alphaMin"] / 255 + rng.random() * (1 - P["alphaMin"] / 255)
                if should_correct():
                    wc = wrong_char()
                    paste_glyph(pg, gf.tile(wc, size), cx, cy, rot, 1)
                    scribble(d, cx, cy, size, ink, rng)
                    paste_glyph(pg, gf.tile(s["ch"], size * .55),
                                cx + pH_m * .06, cy - size * .85, 0, 1)
                    continue
                paste_glyph(pg, gf.tile(s["ch"], size), cx, cy, rot, alpha)
            if title:
                tsize = size * 1.02
                tw = sum(gf.width(ch, tsize) * 1.1 for ch in title)
                spanW = (xs[-1] + pH_m) - xs[0]
                tx = xs[0] + (spanW - tw) / 2
                ty = ys[0] - tsize * b_k
                for ch in title:
                    paste_glyph(pages[0], gf.tile(ch, tsize),
                                tx + gf.width(ch, tsize) / 2, ty, 0, 1)
                    tx += gf.width(ch, tsize) * 1.1
        else:
            w_line = float(paper.get("d_pitchH", 0) or 0) * pxmm   # 横线宽 mm
            cpr = int(paper.get("d_cpr", 0) or 0)                  # 行内字数
            cpr = min(200, max(4, cpr)) if cpr else 0
            layout = {"kind": "lined", "rowYs": row_ys, "pitchV": pitch_px,
                      "cpr": cpr,
                      "x0": left,
                      "x1": int(left + w_line) if w_line > 20 else
                            min(base_img.width - 15, int(base_img.width * .94)),
                      "W": base_img.width}
            base_size = layout["pitchV"] * 0.70 * sscale
            seq = flow_lined_seq(title, paras, layout, gf, base_size, P2, rng)
            n_pages = max([1] + [x["page"] + 1 for x in seq])
            for i in range(n_pages):
                pages.append(base_img.convert("RGBA") if i == 0 else
                             base_img.copy().convert("RGBA"))
                layouts.append(layout)
            for s in seq:
                pg = pages[min(s["page"], len(pages) - 1)]
                d = ImageDraw.Draw(pg)
                ln = s["line"]
                loc = (layout["rowYs"][ln + 1] - layout["rowYs"][ln]
                       if ln + 1 < len(layout["rowYs"]) else layout["pitchV"])
                # 段间空隙处的"局部行距"是两倍, 不能用来定字号/偏移: 异常时用平均行距
                if loc > layout["pitchV"] * 1.25:
                    loc = layout["pitchV"]
                # 字号随局部行距: 偏移量与字号同步, 字底始终坐在本行线上
                # (透视纸行距越往下越大, 若字号用全页平均, 后面的字会浮到线上方)
                local_size = loc * 0.70 * sscale
                y = (layout["rowYs"][ln] - local_size * b_k     # 贴行线(底线)
                     + math.sin(ln * 1.9 + phase) * m * .22 * loc
                     + rng.gauss(0, P2["driftVar"]) * loc)
                size = local_size * (1.12 if s.get("big") else (0.7 if s.get("small") else 1))
                if not s.get("big") and not s.get("small") and should_correct():
                    wc = wrong_char()
                    w = gf.width(s["ch"], local_size)
                    paste_glyph(pg, gf.tile(wc, local_size), s["x"] + w / 2, y, 0, 1)
                    scribble(d, s["x"] + w / 2, y, local_size, ink, rng)
                    paste_glyph(pg, gf.tile(s["ch"], local_size * .55),
                                s["x"] + w / 2, y - local_size * .85, 0, 1)
                    continue
                rot = 0 if (s.get("big") or s.get("small")) else rng.gauss(0, P2["rotVar"])
                tile = gf.tile(s["ch"], size)
                paste_glyph(pg, tile, s["x"] + gf.width(s["ch"], local_size) / 2, y, rot, 1)

    # 转 RGB 输出
    rgb_pages = [p.convert("RGB") for p in pages]
    return {"pages": rgb_pages, "layouts": layouts, "status": "ok",
            "n_pages": len(rgb_pages)}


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
def draw_ruler(page, paper, layout, circles=True):
    """把落笔标尺(红)直接烙进结果图: 标尺底线=文字落笔线, 同一像素矩阵, 永不错位。"""
    img = page.convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    red = (255, 60, 60, 160)
    rys = layout.get("rowYs") or []
    cxs = layout.get("colXs") or []
    if layout.get("kind") == "grid":
        for y in rys:
            d.line([(0, y), (img.width, y)], fill=red, width=2)
        for x in cxs:
            d.line([(x, 0), (x, img.height)], fill=red, width=2)
        if circles:
            for y in rys:
                for x in cxs:
                    r = 6
                    d.ellipse([x - r, y - r, x + r, y + r], outline=red, width=2)
    else:
        for y in rys:
            d.line([(layout.get("x0", 0), y), (layout.get("x1", img.width), y)],
                   fill=red, width=2)
    img = Image.alpha_composite(img, ov)
    return img.convert("RGB")
