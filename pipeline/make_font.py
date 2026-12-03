#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_font.py — 写字照片 → TTF 字体 → 自动内嵌进 handwrite.html

流程: 去斜 → 找格 → 抠字形 → 描轮廓 → fontTools 生成 TTF → fonts/

用法 (用 py312 环境的 python):
  /Users/sanpao/miniconda3/envs/py312/bin/python make_font.py
  /Users/sanpao/miniconda3/envs/py312/bin/python make_font.py --label 我的笔迹
  /Users/sanpao/miniconda3/envs/py312/bin/python make_font.py --ink-thr 150
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # 项目根: chart/photos/fonts 所在


# ---------------- 照片预处理 ----------------
def estimate_skew(gray):
    small = Image.fromarray(gray).resize((gray.shape[1] // 4, gray.shape[0] // 4))
    best, best_score = 0.0, -1.0
    for ang in np.arange(-3, 3.01, 0.25):
        rot = small.rotate(float(ang), resample=Image.BILINEAR, fillcolor=255)
        g = np.asarray(rot)
        bg = np.median(g)
        diff = np.clip(bg - g - 8, 0, None)
        prof = np.minimum(diff / 70.0, 1.0).mean(axis=1)
        score = float(np.sort(prof)[-60:].sum())
        if score > best_score:
            best_score, best = score, float(ang)
    return best


def line_centers(gray, axis, min_frac=0.22):
    """软投影找线(含强度): 越暗贡献越大, 模糊淡线也能累计出峰值; 3点平滑。
    返回 [{"p": 中心, "s": 峰值强度}]。"""
    bg = float(np.median(gray))
    diff = np.clip(bg - gray.astype(np.float32) - 8, 0, None)
    unit = np.minimum(diff / 70.0, 1.0)
    prof = unit.mean(axis=1 - axis)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = max(min_frac, float(prof.max()) * 0.30)
    idx = np.where(prof > thr)[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 4:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [{"p": float(np.mean(g)), "s": float(prof[g].max())} for g in groups]


def lattice_fit(lines, min_pitch=10):
    """等距栅格拟合: 合并分裂线, 以"真线覆盖率"挑最优格距。"""
    if len(lines) <= 2:
        return lines
    merged = []
    for p in lines:
        if merged and p - merged[-1] < 22:
            continue                     # 分裂线: 与前一条过近, 丢弃
        merged.append(p)
    if len(merged) <= 2:
        return merged
    last = merged[-1]
    diffs = sorted({round(merged[i+1] - merged[i]) for i in range(len(merged)-1)} |
                   {round(merged[i+2] - merged[i]) for i in range(len(merged)-2)},
                   reverse=True)
    best = None
    for pitch in diffs:
        if pitch < min_pitch:
            continue
        for start in merged[:3]:
            pts, x = [], start
            while x <= last + pitch * 0.5:
                pts.append(x); x += pitch
            if len(pts) < 2:
                continue
            matched, used, residual = 0, set(), 0.0
            for lx in pts:
                bi, bd = -1, 1e9
                for i, c in enumerate(merged):
                    if i in used:
                        continue
                    d = abs(c - lx)
                    if d < bd:
                        bd, bi = d, i
                if bi >= 0 and bd <= pitch * 0.28:
                    used.add(bi); matched += 1; residual += bd
            for i, c in enumerate(merged):        # 没对上栅格的线也要惩罚
                if i not in used:
                    residual += pitch * 0.5
            coverage = matched / len(merged)      # 真线覆盖率: 主指标
            res_per = residual / max(1, matched)
            cand = (-coverage, res_per, -matched)
            better = coverage >= 0.7 and (best is None or cand < best[0])
            if better:
                best = (cand, pitch, start)
    if best is None:
        return lines
    _, pitch, start = best
    out, x = [], start
    while x <= last + pitch * 0.5:
        bi, bd = -1, 1e9
        for c in merged:
            d = abs(c - x)
            if d < bd:
                bd, bi = d, c
        if bd <= pitch * 0.3:
            out.append(bi)
        x += pitch
    out.sort()
    return out


def strong_centers(groups):
    """过滤弱线(练习纸虚线中缝): 强度不足最强线55%的丢弃。"""
    if not groups:
        return []
    smax = max(g["s"] for g in groups)
    strong = [g["p"] for g in groups if g["s"] >= smax * 0.55]
    return strong if len(strong) >= 2 else [g["p"] for g in groups]


def find_grid(gray, cols, rows):
    # 注意轴向: axis=0 → 逐行暗度均值 → 行线; axis=1 → 逐列 → 列线
    ry = lattice_fit(strong_centers(line_centers(gray, 0, 0.22)))
    cx = lattice_fit(strong_centers(line_centers(gray, 1, 0.22)))
    if len(ry) < 2 or len(cx) < 2:
        return None
    return ry, cx


def extract_glyphs(gray, ry, cx, chars, ink_thr):
    """逐格抠字形。返回 {字: bool数组(行,列)}。"""
    glyphs, empty = {}, 0
    n = 0
    pitch = float(np.median(np.diff(ry))) if len(ry) > 1 else 100
    inset = max(6, int(pitch * 0.08))   # 内缩避开格线黑边与抗锯齿
    for j in range(len(ry) - 1):
        for i in range(len(cx) - 1):
            if n >= len(chars):
                break
            ch = chars[n]
            n += 1
            y0, y1 = int(ry[j]) + inset, int(ry[j + 1]) - inset
            x0, x1 = int(cx[i]) + inset, int(cx[i + 1]) - inset
            if y1 - y0 < 20 or x1 - x0 < 20:
                continue
            cell = gray[y0:y1, x0:x1]
            mask = cell < ink_thr
            cnt = int(mask.sum())
            if cnt < 30:
                empty += 1
                continue          # 空格
            if cnt > mask.size * 0.55:
                continue          # 脏块
            ys, xs = np.where(mask)
            crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            glyphs[ch] = crop
    return glyphs, empty


# ---------------- 轮廓提取 ----------------
def _rdp(points, eps):
    """Ramers-Douglas-Peucker 折线简化。"""
    if len(points) < 3:
        return points
    (x1, y1), (x2, y2) = points[0], points[-1]
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy) or 1e-9
    dmax, imax = -1.0, -1
    for i in range(1, len(points) - 1):
        px, py = points[i]
        d = abs(dy * (px - x1) - dx * (py - y1)) / norm
        if d > dmax:
            dmax, imax = d, i
    if dmax > eps:
        left = _rdp(points[:imax + 1], eps)
        right = _rdp(points[imax:], eps)
        return left[:-1] + right
    return [points[0], points[-1]]


def _rdp_closed(points, eps):
    """闭合轮廓简化: 以距起点最远的点分段, 避免零弦长导致整环被压没。"""
    if len(points) < 4:
        return points
    (x0, y0) = points[0]
    k = max(range(1, len(points) - 1),
            key=lambda i: math.hypot(points[i][0] - x0, points[i][1] - y0))
    first = _rdp(points[:k + 1], eps)
    second = _rdp(points[k:], eps)
    return first[:-1] + second


def trace_contours(mask, max_side=180):
    """二值图 → 轮廓点列(marching squares, 未定向), 已简化。"""
    h, w = mask.shape
    scale = max(h, w) / max_side
    if scale > 1:
        im = Image.fromarray((mask * 255).astype(np.uint8))
        im = im.resize((max(2, int(w / scale)), max(2, int(h / scale))))
        mask = np.asarray(im) > 100
    m = np.pad(mask.astype(np.uint8), 2)
    segs = []
    H, W = m.shape
    for y in range(H - 1):
        row, nxt = m[y], m[y + 1]
        for x in range(W - 1):
            tl, tr, br, bl = row[x], row[x + 1], nxt[x + 1], nxt[x]
            case = tl | (tr << 1) | (br << 2) | (bl << 3)
            if case in (0, 15):
                continue
            top, bottom = (x + .5, y), (x + .5, y + 1)
            left, right = (x, y + .5), (x + 1, y + .5)
            edges = {1: [(left, top)], 2: [(top, right)], 3: [(left, right)],
                     4: [(right, bottom)], 6: [(top, bottom)], 7: [(left, bottom)],
                     8: [(bottom, left)], 9: [(bottom, top)], 11: [(bottom, right)],
                     12: [(right, left)], 13: [(right, top)], 14: [(top, left)]}
            if case == 5:
                edges = [(left, top), (right, bottom)]
            elif case == 10:
                edges = [(top, right), (bottom, left)]
            else:
                edges = edges[case]
            for a, b in edges:
                segs.append(((round(a[0] * 2) / 2, round(a[1] * 2) / 2),
                             (round(b[0] * 2) / 2, round(b[1] * 2) / 2)))
    if not segs:
        return []
    adj = defaultdict(list)
    for si, (a, b) in enumerate(segs):
        adj[a].append((b, si))
        adj[b].append((a, si))
    used, loops = set(), []
    for si0, (a, b) in enumerate(segs):
        if si0 in used:
            continue
        used.add(si0)
        loop = [a, b]
        for end in (b, a):        # 向两端延伸
            cur = end
            while True:
                cand = [(nb, si) for nb, si in adj[cur] if si not in used]
                if not cand:
                    break
                nb, si = cand[0]
                used.add(si)
                if cur == loop[-1]:
                    loop.append(nb); cur = nb
                else:
                    loop.insert(0, nb); cur = nb
                if cur == loop[0]:
                    break
        if len(loop) >= 4 and loop[0] == loop[-1]:
            loop = loop[:-1]
        if len(loop) >= 3:
            loops.append([(p[0] - 2, p[1] - 2) for p in loop])
    # 简化
    simplified = []
    for lp in loops:
        lp = _rdp_closed(lp + [lp[0]], 1.15)
        if len(lp) >= 3:
            simplified.append(lp)
    return simplified


def point_in(pt, poly):
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi:
            inside = not inside
        j = i
    return inside


def contours_to_font_units(contours):
    """位图轮廓 → 字体单位(1000/em, y向上), 处理嵌套与方向。"""
    if not contours:
        return []
    xs = [p[0] for lp in contours for p in lp]
    ys = [p[1] for lp in contours for p in lp]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    scale = min(880 / bw, 800 / bh)
    ox = 60 + (880 - bw * scale) / 2

    def to_font(lp):
        return [((x - x0) * scale + ox, (y1 - y) * scale - 60) for x, y in lp]

    font_loops = [to_font(lp) for lp in contours]
    # 嵌套深度 → 外圈顺时针(面积<0), 洞逆时针(面积>0)  [TrueType 非零环绕]
    result = []
    for i, lp in enumerate(font_loops):
        depth = sum(1 for j, other in enumerate(font_loops)
                    if j != i and point_in(lp[0], other))
        area2 = sum((lp[k][0] * lp[(k + 1) % len(lp)][1]
                     - lp[(k + 1) % len(lp)][0] * lp[k][1])
                    for k in range(len(lp)))
        want_cw = (depth % 2 == 0)
        is_cw = area2 < 0
        if want_cw != is_cw:
            lp = lp[::-1]
        result.append(lp)
    return result


# ---------------- 字体构建 ----------------
def build_ttf(glyphs, out_path, family):
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    chars = sorted(glyphs.keys())
    order = [".notdef", "space"] + [f"g{i}" for i in range(len(chars))]
    cmap = {}
    glyf = {}
    metrics = {}
    glyf[".notdef"] = TTGlyphPen(None).glyph()
    glyf["space"] = TTGlyphPen(None).glyph()
    metrics[".notdef"] = (500, 0)
    metrics["space"] = (500, 0)
    for i, ch in enumerate(chars):
        name = f"g{i}"
        cmap[ord(ch)] = name
        loops = contours_to_font_units(trace_contours(glyphs[ch]))
        pen = TTGlyphPen(None)
        for lp in loops:
            if len(lp) < 3:
                continue
            pen.moveTo(lp[0])
            for pt in lp[1:]:
                pen.lineTo(pt)
            pen.closePath()
        g = pen.glyph()
        glyf[name] = g
        metrics[name] = (1000, 0)
    fb = FontBuilder(unitsPerEm=1000, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": family, "styleName": "Regular",
                       "fullName": family, "psName": family.replace(" ", "")})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, sTypoLineGap=0,
                usWinAscent=880, usWinDescent=120, usWeightClass=400)
    fb.setupPost()
    fb.save(out_path)


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser(description="写字照片 → TTF 字体")
    ap.add_argument("--photos", default=os.path.join(ROOT, "photos"))
    ap.add_argument("--chart", default=os.path.join(ROOT, "chart", "meta.json"))
    ap.add_argument("--out", default=None, help="输出ttf路径(默认 fonts/<label>.ttf)")
    ap.add_argument("--label", default="我的手写体")
    ap.add_argument("--ink-thr", type=int, default=135,
                    help="笔迹亮度阈值(笔迹淡调高, 如150)")
    args = ap.parse_args()

    with open(args.chart, encoding="utf-8") as f:
        meta = json.load(f)

    photos = sorted(glob.glob(os.path.join(args.photos, "*.jpg"))
                    + glob.glob(os.path.join(args.photos, "*.jpeg"))
                    + glob.glob(os.path.join(args.photos, "*.png"))
                    + glob.glob(os.path.join(args.photos, "*.heic")))
    if not photos:
        raise SystemExit(f"photos/ 目录({args.photos})里没有照片。"
                         "请把写好的字表照片放进去(按文件名排序对应字表页序)。")
    # 只处理与字表页数相同数量的照片(按文件名排序对应页序)
    photos = photos[:len(meta["pages"])]

    glyphs = {}
    for pi, photo in enumerate(photos):
        page = meta["pages"][pi]
        img = Image.open(photo).convert("L")
        gray = np.asarray(img)
        skew = estimate_skew(gray)
        if abs(skew) > 0.15:
            img = img.rotate(skew, resample=Image.BILINEAR, fillcolor=255)
            gray = np.asarray(img)
        grid = find_grid(gray, meta["cols"], meta["rows"])
        if grid is None:
            print(f"  [跳过] {os.path.basename(photo)}: 未检测到网格线")
            continue
        ry, cx = grid
        g, empty = extract_glyphs(gray, ry, cx, page["chars"], args.ink_thr)
        glyphs.update(g)
        print(f"  {os.path.basename(photo)} (页{pi+1}): 抠出 {len(g)} 字, "
              f"空格/未写 {empty} 格, 去斜 {skew:+.2f}°")

    if not glyphs:
        raise SystemExit("没有抠到任何字形。检查: ①拍的是字表页 ②笔迹是黑色 ③用 --ink-thr 调阈值")

    with open(args.chart, encoding="utf-8") as f:
        total = json.load(f)["total"]
    missing = 0
    with open(os.path.join(HERE, "chars.txt"), encoding="utf-8") as f:
        all_chars = list(dict.fromkeys(c for c in f.read() if not c.isspace()))
    missing_chars = [c for c in all_chars if c not in glyphs]
    coverage = len(glyphs) / len(all_chars) * 100

    out = args.out or os.path.join(ROOT, "fonts", f"{args.label}.ttf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"生成字体: {len(glyphs)} 字 → {out}")
    build_ttf(glyphs, out, args.label)
    print(f"✓ TTF 已生成。覆盖 {coverage:.1f}% ({len(glyphs)}/{len(all_chars)} 常用字)")
    if missing_chars:
        preview = "".join(missing_chars[:60])
        print(f"  未覆盖 {len(missing_chars)} 字(文中会回退为系统字体): {preview}...")

    print("✓ 完成! 字体已保存到 fonts/，服务会通过 /api/fonts 自动提供。")


if __name__ == "__main__":
    main()
