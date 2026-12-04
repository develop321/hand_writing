#!/bin/bash
# 手写作文誊写器 一键启动
# · 主页流程（誊写页面）: 仅需 Python 3, 无第三方依赖 —— 永远优先启动
# · 字体制作功能（写字照片→字体）: 可选依赖 pillow/numpy/fontTools
#   安装失败或选择跳过 → 跳过该功能, 主页不受影响
# 双击本文件即可; 关闭弹出的终端窗口即停止服务。
cd "$(dirname "$0")"
echo "== 手写作文誊写器 启动 =="

# 1) 必要检测: Python（主页流程的唯一硬性要求）
PY=""
for c in "$HOME/miniconda3/envs/py312/bin/python3" python3.12 \
         /usr/local/bin/python3.12 /opt/homebrew/bin/python3.12 python3; do
  if [ -x "$c" ]; then PY="$c"; break; fi
  if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
done
[ -z "$PY" ] && { echo "✗ 未找到 Python 3，请先安装 Python 3 再运行"; exit 1; }
echo "✓ Python: $PY ($("$PY" --version 2>&1))"

# 2) 必要依赖: 渲染引擎 (pillow/numpy/fontTools) —— 后端渲染必需, 自动安装
if "$PY" -c "import PIL, numpy, fontTools" 2>/dev/null; then
  echo "✓ 渲染引擎依赖已就绪 (pillow/numpy/fontTools)"
else
  echo "安装渲染引擎依赖 pillow numpy fonttools（必要，仅首次）..."
  "$PY" -m pip install --quiet pillow numpy fonttools 2>/dev/null \
    || "$PY" -m pip install --quiet --user --break-system-packages pillow numpy fonttools \
    || { echo "✗ 依赖安装失败，请手动执行: $PY -m pip install pillow numpy fonttools"; exit 1; }
  "$PY" -c "import PIL, numpy, fontTools" && echo "✓ 依赖安装完成"
fi

# 3) 清理旧服务端口, 启动服务（前端页面 + 字体制作后端 API）
lsof -ti :8410 2>/dev/null | xargs kill 2>/dev/null
echo "启动服务: http://localhost:8410/handwrite.html ..."
"$PY" server.py 8410 &
SERVER_PID=$!

# 4) 打开前端页面
sleep 1
open "http://localhost:8410/handwrite.html" 2>/dev/null || \
echo "请手动在浏览器打开: http://localhost:8410/handwrite.html"

echo "✓ 就绪。关闭本终端窗口即停止服务。"
wait $SERVER_PID
