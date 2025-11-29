#!/bin/bash

# ROCKET Gradio 关闭脚本
# 使用方法: ./stop_rocket_gradio.sh

set -e

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${YELLOW}🛑 正在停止 ROCKET Gradio 应用...${NC}"

# 查找所有 rocket_gradio.py 相关进程
PIDS=$(pgrep -f "rocket_gradio.py" || true)

if [ -z "$PIDS" ]; then
    echo -e "${YELLOW}⚠️  未找到运行中的 rocket_gradio 进程${NC}"
    exit 0
fi

echo -e "${YELLOW}📋 找到以下进程:${NC}"
ps aux | grep "[r]ocket_gradio" | grep -v grep || true

# 尝试优雅关闭
echo -e "${YELLOW}⏳ 发送 SIGTERM 信号 (优雅关闭)...${NC}"
pkill -TERM -f "rocket_gradio.py" || true

# 等待进程结束
sleep 3

# 检查是否还有进程在运行
REMAINING=$(pgrep -f "rocket_gradio.py" || true)

if [ -n "$REMAINING" ]; then
    echo -e "${RED}⚠️  进程仍在运行，强制关闭...${NC}"
    pkill -9 -f "rocket_gradio.py" || true
    sleep 1
    
    # 再次检查
    FINAL_CHECK=$(pgrep -f "rocket_gradio.py" || true)
    if [ -n "$FINAL_CHECK" ]; then
        echo -e "${RED}❌ 无法完全关闭进程，请手动检查${NC}"
        exit 1
    else
        echo -e "${GREEN}✅ 进程已强制关闭${NC}"
    fi
else
    echo -e "${GREEN}✅ 进程已优雅关闭${NC}"
fi

# 检查端口是否释放
if netstat -tlnp 2>/dev/null | grep -q ":7862 " || ss -tlnp 2>/dev/null | grep -q ":7862 "; then
    echo -e "${YELLOW}⚠️  端口 7862 仍被占用，可能需要等待几秒钟${NC}"
else
    echo -e "${GREEN}✅ 端口 7862 已释放${NC}"
fi

echo -e "${GREEN}🎉 关闭完成！${NC}"

