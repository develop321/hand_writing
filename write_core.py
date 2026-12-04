#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
write_core.py — 落笔引擎（只按坐标画字，不识别、不拟合、不改坐标）

分工: 识别/拟合/排版/算坐标全在前端; 本模块只负责把每个字画在给定坐标上,
并施加笔迹风格(字号微变/旋转/漂移/墨色浓淡/错字涂改/全篇潦草度)。

新契约(前端已排版):
  params.paper_path            底图(与前端预览/识别同一文件)
  params.geometry              {kind, row_ys, col_xs, x0, x1, cpr} —— 用于基准字号/潦草波/自检回显
  params.title                 标题字符串("" = 无标题); 标题居中仍用字体实测宽度, 由本模块排
  params.pages                 [{slots: [{x, y, r, ch, h?}]}]  每页每个字的坐标:
                                 x = 字底中心 x, y = 书写线 y, r = 行号(潦草波用), h = 悬挂标点
  其余: text(错字候选池), font_path, ink, seed, dpi, weight, sizeScale, sizeVar, rotVar,
        driftVar, spaceVar, alphaMin, corrRate, messy

"""
import base64
import math
import os
import random

from PIL import Image, ImageDraw

from render_core import (INKS, GlyphFactory, ink_bottom_ratio, is_punct,
                         page_png_bytes, pages_to_pdf_bytes, paste_glyph,
                         preview_b64, scribble)


def _med(a):
    if not a:
        return 0.0
    s = sorted(a)
    return float(s[len(s) // 2])


def _style(params):
    ink = INKS.get(params.get("ink", "blueblack"), INKS["blueblack"])
    weight = int(params.get("weight", 0))
    sscale = max(0.3, min(1.5, float(params.get("sizeScale", 1.0))))
    seed = 42
    for c in str(params.get("seed", "42")):
        seed = (seed * 31 + ord(c)) & 0xFFFFFFFF
    rng = random.Random(seed)
    phase = rng.uniform(0, math.tau)
    P = {"sizeVar": params.get("sizeVar", 0.05),
         "rotVar": params.get("rotVar", 1.8),
         "driftVar": params.get("driftVar", 0.06),
         "alphaMin": params.get("alphaMin", 185),
         "corrRate": params.get("corrRate", 0) / 100.0,
         "messy": params.get("messy", 0) / 100.0}
    m = P["messy"]
    P2 = dict(P)
    P2["rotVar"] = P["rotVar"] * (1 + m * 1.6)
    P2["driftVar"] = P["driftVar"] * (1 + m * 2.5)
    return ink, weight, sscale, rng, phase, P, P2


class _Ctx:
    """一次落笔的共享上下文: 底图/几何/风格/字形工厂/错字池/页面缓存"""

    def __init__(self, params):
        paper_path = params.get("paper_path")
        if not paper_path or not os.path.exists(paper_path):
            raise ValueError("未找到稿纸图片，请重新上传")
        self.base = Image.open(paper_path).convert("RGB")
        geom = params.get("geometry") or {}
        self.kind = geom.get("kind", "lined")
        self.row_ys = [max(0, int(round(float(y)))) for y in (geom.get("row_ys") or [])]
        if len(self.row_ys) < 2:
            raise ValueError("几何数据不完整：书写线少于 2 条")
        self.rows = len(self.row_ys)
        self.pitch_v = _med([self.row_ys[i + 1] - self.row_ys[i] for i in range(self.rows - 1)])
        if self.pitch_v < 8:
            raise ValueError("几何数据异常：行距过小")
        self.col_xs = [max(0, int(round(float(x)))) for x in (geom.get("col_xs") or [])]
        self.x0 = float(geom.get("x0", 0) or 0)
        self.x1 = float(geom.get("x1", 0) or 0)
        self.cpr = int(geom.get("cpr", 0) or 0) or len(self.col_xs)
        if self.kind == "grid":
            if len(self.col_xs) < 2:
                raise ValueError("方格几何不完整：列位少于 2 个")
            self.pitch_h = _med([self.col_xs[i + 1] - self.col_xs[i] for i in range(len(self.col_xs) - 1)])
            if self.pitch_h < 8:
                raise ValueError("几何数据异常：列距过小")
            self.cell = 0.0
        else:
            if self.x1 - self.x0 < 40 or self.cpr < 1:
                raise ValueError("横线几何不完整：书写区或每行字数缺失")
            self.pitch_h = 0.0
            self.cell = (self.x1 - self.x0) / self.cpr

        self.title = params.get("title") or ""
        (self.ink, self.weight, self.sscale, self.rng, self.phase,
         self.P, self.P2) = _style(params)
        self.gf = GlyphFactory(params.get("font_path"), self.ink, self.weight)
        self.b_k = ink_bottom_ratio(params.get("font_path"), self.weight)
        self.pool = sorted({c for c in (self.title or "") + params.get("text", "")
                            if not is_punct(c) and c != " "})
        self.pages = [self.base.convert("RGBA")]

    def pg(self, i):
        while len(self.pages) <= i:
            self.pages.append(self.base.copy().convert("RGBA"))
        return self.pages[i]

    def base_size(self):
        if self.kind == "grid":
            return max(8.0, min(self.pitch_v, self.pitch_h) * 0.80 * self.sscale)
        # 横线: 字号随行距, 但不得超过字格宽(每行字数多时以免字压字/出格)
        return max(8.0, min(self.pitch_v * 0.70, self.cell * 0.95) * self.sscale)

    def should_correct(self):
        return self.P["corrRate"] > 0 and len(self.pool) > 1 and self.rng.random() < self.P["corrRate"]

    def wrong_char(self):
        return self.pool[self.rng.randrange(len(self.pool))] if self.pool else "x"

    # ---- 单字落笔(风格施加的唯一入口, 新旧契约共用) ----
    def place_char(self, page_i, x, y, row, ch):
        """正文字: x=字底中心, y=书写线, row=行号(潦草波)"""
        size = self.base_size()
        m = self.P["messy"]
        if self.kind == "grid":
            cx = x + math.sin(row * 0.8 + self.phase) * m * 0.15 * self.pitch_h
            wave_y = math.sin(row * 1.9 + self.phase) * m * 0.30 * self.pitch_v
        else:
            cx = x + math.sin(row * 0.8 + self.phase) * m * 0.15 * self.cell
            wave_y = math.sin(row * 1.9 + self.phase) * m * 0.22 * self.pitch_v
        size_ch = size * (1 + self.rng.uniform(-self.P2["sizeVar"], self.P2["sizeVar"]))
        cy = y - size_ch * self.b_k + wave_y + self.rng.gauss(0, self.P2["driftVar"]) * self.pitch_v
        rot = self.rng.gauss(0, self.P2["rotVar"])
        alpha = self.P["alphaMin"] / 255 + self.rng.random() * (1 - self.P["alphaMin"] / 255)
        if self.should_correct():
            paste_glyph(self.pg(page_i), self.gf.tile(self.wrong_char(), size_ch), cx, cy, rot, 1)
            scribble(ImageDraw.Draw(self.pg(page_i)), cx, cy, size_ch, self.ink, self.rng)
            paste_glyph(self.pg(page_i), self.gf.tile(ch, size_ch * 0.55),
                        cx + (self.pitch_h or self.cell) * 0.06, cy - size_ch * 0.85, 0, 1)
            return
        paste_glyph(self.pg(page_i), self.gf.tile(ch, size_ch), cx, cy, rot, alpha)

    def place_hang(self, page_i, x, y, ch):
        """悬挂标点: 小字贴在上一行末格右侧"""
        size = self.base_size()
        paste_glyph(self.pg(page_i), self.gf.tile(ch, size * 0.55),
                    x, y - size * 0.55 * self.b_k, 0, 1)

    def draw_title(self):
        if not self.title:
            return
        size = self.base_size()
        if self.kind == "grid":
            tsize = size * 1.02
            tw = sum(self.gf.width(ch, tsize) * 1.1 for ch in self.title)
            span = (self.col_xs[-1] + self.pitch_h) - self.col_xs[0]
            tx = self.col_xs[0] + (span - tw) / 2
            step = 1.1
        else:
            tsize = size * 1.12
            tw = sum(self.gf.width(ch, tsize) * 1.15 for ch in self.title)
            tx = self.x0 + ((self.x1 - self.x0) - tw) / 2
            step = 1.15
        ty = self.row_ys[0] - tsize * self.b_k
        for ch in self.title:
            paste_glyph(self.pages[0], self.gf.tile(ch, tsize),
                        tx + self.gf.width(ch, tsize) / 2, ty,
                        self.rng.gauss(0, self.P2["rotVar"]), 1)
            tx += self.gf.width(ch, tsize) * step


def _render_slots(ctx, params):
    """新契约: 前端已排好每个字的坐标, 本模块只画"""
    pages_in = params.get("pages") or []
    if not pages_in:
        raise ValueError("缺少文字坐标(pages)")
    for pi, page in enumerate(pages_in):
        for s in page.get("slots", []):
            x, y, row, ch = float(s["x"]), float(s["y"]), int(s.get("r", 0)), s["ch"]
            if s.get("h"):
                ctx.place_hang(pi, x, y, ch)
            else:
                ctx.place_char(pi, x, y, row, ch)
    ctx.draw_title()
    layout = {"kind": ctx.kind, "rows": ctx.rows, "row_ys": ctx.row_ys,
              "size": round(ctx.base_size(), 1)}
    if ctx.kind == "grid":
        layout.update({"cpr": len(ctx.col_xs), "col_xs": ctx.col_xs})
    else:
        layout.update({"cpr": ctx.cpr, "x0": ctx.x0, "x1": ctx.x1})
    return {"pages": [p.convert("RGB") for p in ctx.pages], "layouts": [layout]}


def write(params):
    ctx = _Ctx(params)
    print(f"[write 收到] kind={ctx.kind} "
          f"底图={ctx.base.width}x{ctx.base.height} 行数={ctx.rows} "
          f"row_ys前3={ctx.row_ys[:3]} 后2={ctx.row_ys[-2:]} 间距中位={ctx.pitch_v:.2f}", flush=True)
    return _render_slots(ctx, params)


def write_response(params):
    """落笔并编码输出: 预览 JPEG 必回; 整页 PNG/PDF 由调用方按需取。"""
    result = write(params)
    return {"ok": True, "status": "ok", "n": len(result["pages"]),
            "layouts": result["layouts"],
            "paper_size": [result["pages"][0].width, result["pages"][0].height],
            "pages": result["pages"]}


def encode_previews(result):
    return [{"preview": preview_b64(p)} for p in result["pages"]]
