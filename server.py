#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
server.py — 手写作文誊写器 前后端服务

  前端: http://localhost:8410/handwrite.html （薄壳：参数+预览+标尺+展示）
  后端 API:
    GET  /api/ping          探活
    GET  /api/env           环境检测
    GET  /api/fonts         字体列表（随包 / 系统扫描 / 用户）
    POST /api/import_font   导入 ttf/otf 到 fonts/user/
    GET  /api/gen_chart     生成字表 PDF
    POST /api/upload_paper  上传稿纸图片/PDF → 自动识别纸型行列格宽
    POST /api/render        誊写渲染 → PNG 预览 + PNG 全图 + PDF

启动方式: 双击项目里的「启动.command」（自动检测环境并安装必要依赖）。
"""
import base64
import io
import json
import os
import re
import struct
import subprocess
import sys
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8410
PY = sys.executable
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

SYS_FONT_DIRS = [
    os.path.expanduser("~/Library/Fonts"),
    "/Library/Fonts",
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
]
_font_cache = {}


def run_python(args, timeout=900):
    r = subprocess.run([PY] + args, capture_output=True, text=True,
                       cwd=BASE, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def deps_check():
    return subprocess.run([PY, "-c", "import PIL, numpy, fontTools"],
                          capture_output=True).returncode == 0


def pdf_first_page_png(pdf_path, png_path, dpi=200):
    r = subprocess.run(["sips", "-s", "format", "png",
                        "-s", "dpiHeight", str(dpi), "-s", "dpiWidth", str(dpi),
                        pdf_path, "--out", png_path], capture_output=True,
                       timeout=120)
    return r.returncode == 0 and os.path.exists(png_path)


# ---------------- 字体族名解析（sfnt name 表） ----------------
def _decode(raw, pid):
    if pid in (0, 3):
        return raw.decode("utf-16-be", "ignore").replace("\x00", "").strip()
    return raw.decode("latin-1", "ignore").strip()


def _sfnt_families(f, base):
    try:
        f.seek(base)
        tag = f.read(4)
        if tag not in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"typ1"):
            return set()
        (num_tables,) = struct.unpack(">H", f.read(2))
        f.seek(base + 12)
        name_off = None
        for _ in range(num_tables):
            rec = f.read(16)
            if len(rec) < 16:
                return set()
            t, _c, off, _ln = struct.unpack(">4sIII", rec)
            if t == b"name":
                name_off = off
                break
        if name_off is None:
            return set()
        f.seek(name_off)
        nd = f.read(6 + 12 * 80 + 4096)
        count, string_off = struct.unpack(">HH", nd[2:6])
        if len(nd) < 6 + 12 * count:
            f.seek(name_off)
            nd = f.read(6 + 12 * count + 8192)
        best = {}
        prio = {(3, 1, 0x0804): 4, (3, 1, 0x0409): 3, (3, 10, 0x409): 3,
                (3, 1, 0): 2, (0, 0, 0): 1, (1, 0, 0): 0}
        for i in range(count):
            rec = nd[6 + 12 * i: 18 + 12 * i]
            if len(rec) < 12:
                break
            pid, eid, lid, nid, ln, off = struct.unpack(">6H", rec)
            if nid not in (1, 16):
                continue
            raw = nd[string_off + off: string_off + off + ln]
            text = _decode(raw, pid)
            if not text:
                continue
            pp = prio.get((pid, eid, lid), -1)
            if nid not in best or pp > best[nid][0]:
                best[nid] = (pp, text)
        fam = (best.get(16) or best.get(1) or (0, None))[1]
        return {fam} if fam else set()
    except Exception:
        return set()


def font_families(path):
    hit = _font_cache.get(path)
    if hit:
        try:
            if os.path.getmtime(path) == hit[0]:
                return hit[1]
        except OSError:
            return []
    fams = set()
    try:
        with open(path, "rb") as f:
            head = f.read(4)
            if head == b"ttcf":
                f.seek(8)
                (n,) = struct.unpack(">I", f.read(4))
                for _ in range(min(n, 20)):
                    (o,) = struct.unpack(">I", f.read(4))
                    fams |= _sfnt_families(f, o)
            else:
                fams |= _sfnt_families(f, 0)
    except Exception:
        pass
    fams = {x for x in fams if x and not x.startswith(".")}
    _font_cache[path] = (os.path.getmtime(path), sorted(fams))
    return _font_cache[path][1]


def collect_fonts():
    bundled, user = [], []
    fonts_dir = os.path.join(BASE, "fonts")
    user_dir = os.path.join(fonts_dir, "user")
    if os.path.isdir(fonts_dir):
        for fn in sorted(os.listdir(fonts_dir)):
            if fn.lower().endswith((".ttf", ".otf")):
                p = os.path.join(fonts_dir, fn)
                fams = font_families(p)
                label = sorted(fams)[0] if fams else os.path.splitext(fn)[0]
                bundled.append({"label": label, "file": fn,
                                "url": "/fonts/" + fn, "path": p})
    if os.path.isdir(user_dir):
        for fn in sorted(os.listdir(user_dir)):
            if fn.lower().endswith((".ttf", ".otf")):
                p = os.path.join(user_dir, fn)
                fams = font_families(p)
                label = sorted(fams)[0] if fams else os.path.splitext(fn)[0]
                user.append({"label": label, "file": "user/" + fn,
                             "url": "/fonts/user/" + fn, "path": p})
    system, seen = [], set()
    for d in SYS_FONT_DIRS:
        if not os.path.isdir(d):
            continue
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for fn in names:
            if fn.startswith(".") or not fn.lower().endswith((".ttf", ".otf", ".ttc")):
                continue
            p = os.path.join(d, fn)
            for fam in font_families(p):
                if fam in seen:
                    continue
                seen.add(fam)
                system.append({"label": fam + "（系统）", "family": fam, "path": p})
    return {"bundled": bundled, "user": user, "system": system}


# ---------------- 字表 ----------------
def ensure_chart():
    meta = os.path.join(BASE, "chart", "meta.json")
    if not os.path.exists(meta):
        code, out, err = run_python([os.path.join("pipeline", "gen_chart.py")])
        if code != 0 or not os.path.exists(meta):
            raise RuntimeError("字表生成失败: " + (err or out)[-400:])
    with open(meta, encoding="utf-8") as f:
        return json.load(f)


def chart_pdf_bytes():
    from PIL import Image
    meta = ensure_chart()
    pages = [Image.open(os.path.join(BASE, "chart", p["file"])).convert("RGB")
             for p in meta["pages"]]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:],
                  resolution=meta.get("dpi", 200))
    return buf.getvalue(), meta


# ---------------- 照片 → 字体 ----------------
def api_make_font(body, ctype):
    fields, files = parse_multipart(body, ctype)
    if not files:
        raise RuntimeError("没有收到写字照片")
    label = fields.get("label") or "我的手写体"
    pdir = os.path.join(BASE, "photos", "upload")
    os.makedirs(pdir, exist_ok=True)
    for old in os.listdir(pdir):
        os.remove(os.path.join(pdir, old))
    for i, f in enumerate(sorted(files, key=lambda x: x["filename"])):
        ext = os.path.splitext(f["filename"])[1] or ".jpg"
        dst = os.path.join(pdir, f"upload_{i:02d}{ext}")
        with open(dst, "wb") as fo:
            fo.write(f["data"])
        if ext.lower() == ".pdf":
            png = os.path.splitext(dst)[0] + ".png"
            pdf_first_page_png(dst, png, 200)
            os.remove(dst)
    code, out, err = run_python([os.path.join("pipeline", "make_font.py"),
                                 ["--photos", pdir, "--label", label]],
                                timeout=900)
    log = (out + "\n" + err)[-1800:]
    ttf = os.path.join(BASE, "fonts", f"{label}.ttf")
    m = re.search(r"覆盖 ([\d.]+%[^。\n]*)", out)
    return {"ok": os.path.exists(ttf), "label": label,
            "coverage": m.group(1) if m else "", "log": log}


# ---------------- multipart 解析 ----------------
def parse_multipart(body, ctype):
    m = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', ctype)
    if not m:
        raise RuntimeError("请求不是 multipart 格式")
    boundary = ("--" + (m.group(1) or m.group(2)).strip()).encode()
    fields, files = {}, []
    for chunk in body.split(boundary)[1:-1]:
        seg = chunk.strip(b"\r\n")
        head, _, data = seg.partition(b"\r\n\r\n")
        if not data:
            continue
        nm = re.search(rb'name="([^"]*)"', head)
        name = nm.group(1).decode("utf-8", "ignore") if nm else ""
        fm = re.search(rb'filename="([^"]*)"', head)
        if fm and fm.group(1):
            files.append({"filename": fm.group(1).decode("utf-8", "ignore"),
                          "data": data})
        elif name:
            fields[name] = data.decode("utf-8", "ignore").strip()
    return fields, files


# ---------------- HTTP ----------------
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=BASE, **kw)

    def end_headers(self):
        # 迭代频繁: 全站禁缓存, 刷新即最新
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send(self, code, ctype, body, download=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if download:
            from urllib.parse import quote
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(download)}")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(obj, ensure_ascii=False).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/ping":
            self._json({"ok": True})
            return
        if path == "/api/env":
            self._json({"ok": True, "deps_ok": deps_check(), "python": PY})
            return
        if path == "/api/fonts":
            try:
                self._json(collect_fonts())
            except Exception as e:
                self._json({"error": str(e)}, 500)
            return
        if path == "/api/gen_chart":
            try:
                data, _ = chart_pdf_bytes()
                self._send(200, "application/pdf", data, download="手写字表.pdf")
            except Exception as e:
                self._json({"error": str(e)}, 500)
            return
        super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/import_font":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                fields, files = parse_multipart(body, self.headers.get("Content-Type", ""))
                if not files:
                    raise RuntimeError("没有文件")
                udir = os.path.join(BASE, "fonts", "user")
                os.makedirs(udir, exist_ok=True)
                saved = []
                for f in files:
                    safe = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", f["filename"])
                    if not safe.lower().endswith((".ttf", ".otf")):
                        safe += ".ttf"
                    with open(os.path.join(udir, safe), "wb") as fo:
                        fo.write(f["data"])
                    saved.append(safe)
                self._json({"ok": True, "saved": saved})
            except Exception as e:
                self._json({"error": str(e)}, 500)
            return
        if path == "/api/upload_paper":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                fields, files = parse_multipart(body, self.headers.get("Content-Type", ""))
                if not files:
                    raise RuntimeError("没有文件")
                f = files[0]
                fid = uuid.uuid4().hex[:10]
                ext = os.path.splitext(f["filename"])[1].lower() or ".png"
                raw = os.path.join(UPLOAD_DIR, fid + ext)
                with open(raw, "wb") as fo:
                    fo.write(f["data"])
                if ext == ".pdf":
                    png = os.path.join(UPLOAD_DIR, fid + ".png")
                    dpi = int(float(fields.get("dpi", 200)))
                    if not pdf_first_page_png(raw, png, dpi):
                        raise RuntimeError("PDF 转 PNG 失败（sips）")
                    os.remove(raw)
                    path_png = png
                else:
                    path_png = raw
                paper_w = float(fields.get("paperWmm", 210) or 210)
                deskew = os.path.join(UPLOAD_DIR, fid + "_d.png")
                sys.path.insert(0, BASE)
                import render_core
                det = render_core.detect_paper(path_png, paper_w, deskew_out=deskew)
                path_png = deskew          # 渲染与预览统一使用去斜图, 保证标尺重合
                self._json({"ok": True,
                            "url": "/uploads/" + os.path.basename(path_png),
                            "path": path_png, **det})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json({"error": str(e), "trace": traceback.format_exc()[-500:]}, 500)
            return
        if path == "/api/render":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                fields, files = parse_multipart(body, self.headers.get("Content-Type", ""))
                params = json.loads(fields.get("params", "{}"))
                preview_only = fields.get("preview") == "1"
                if files:
                    f = files[0]
                    fid = uuid.uuid4().hex[:10]
                    ext = os.path.splitext(f["filename"])[1].lower() or ".png"
                    saved = os.path.join(UPLOAD_DIR, fid + ext)
                    with open(saved, "wb") as fo:
                        fo.write(f["data"])
                    if ext == ".pdf":
                        png = os.path.join(UPLOAD_DIR, fid + ".png")
                        pdf_first_page_png(saved, png, int(params.get("dpi", 200)))
                        saved = png
                    params.setdefault("paper", {})["upload_path"] = saved
                sys.path.insert(0, BASE)
                import render_core
                result = render_core.render(params)
                pages = result["pages"]
                dpi = int(params.get("dpi", 200))
                resp = {"ok": True, "status": result["status"], "n": len(pages),
                        "layouts": result["layouts"],
                        "pages": [{"preview": render_core.preview_b64(p)} for p in pages]}
                if not preview_only:             # 预览跳过整页PNG与PDF编码
                    pdf = render_core.pages_to_pdf_bytes(pages, dpi)
                    for i, p in enumerate(pages):
                        resp["pages"][i]["png"] = base64.b64encode(
                            render_core.page_png_bytes(p)).decode()
                    resp["pdf"] = base64.b64encode(pdf).decode()
                self._json(resp)
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    up = (params.get("paper") or {}).get("upload_path", "<missing>")
                    exists = os.path.exists(up) if isinstance(up, str) and up else False
                    print(f"[render失败] upload_path={up!r} exists={exists} "
                          f"d_kind={(params.get('paper') or {}).get('d_kind')!r}", flush=True)
                except Exception:
                    pass
                self._json({"error": str(e), "trace": traceback.format_exc()[-600:]}, 500)
            return
        self._send(404, "text/plain", b"not found")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"✓ 服务已启动  前端: http://localhost:{PORT}/handwrite.html")
    print("  后端 API: ping/env/fonts/import_font/gen_chart/upload_paper/render")
    print("  关闭本终端/进程即停止服务。Ctrl+C 退出。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
