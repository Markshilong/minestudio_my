#!/bin/bash
# 一键启动 MineStudio with VirtualGL (EGL backend)

echo "[INFO] 停掉旧的 Xvfb ..."
pkill Xvfb 2>/dev/null
rm -f /tmp/.X99-lock

echo "[INFO] 启动新的 Xvfb :99 ..."
Xvfb :99 -screen 0 1024x768x24 +extension GLX +render -noreset &
sleep 2

echo "[INFO] 设置 DISPLAY=:99"
export DISPLAY=:99

echo "[INFO] 启动 MineStudio with VirtualGL (EGL) ..."
vglrun -d egl python -m minestudio.simulator.entry
