#!/bin/bash

# ROCKET Gradio 启动脚本
# 使用方法: ./start_rocket_gradio.sh

set -e

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}🚀 启动 ROCKET Gradio 应用...${NC}"

# 项目路径
PROJECT_DIR="/home/shilong/shilong_projects/MineStudio"
ROCKET_SAM_PATH="/home/shilong/shilong_projects/ROCKET-1/rocket/realtime_sam"
CONDA_ENV="/home/shilong/shilong_projects/anaconda3/envs/minestudio"
SCRIPT_PATH="minestudio/tutorials/inference/evaluate_rocket/rocket_gradio.py"
SAM_CHECKPOINTS="/home/shilong/shilong_projects/ROCKET-1/rocket/realtime_sam/checkpoints"

# 检查文件是否存在
if [ ! -f "$PROJECT_DIR/$SCRIPT_PATH" ]; then
    echo -e "${YELLOW}错误: 找不到脚本文件 $PROJECT_DIR/$SCRIPT_PATH${NC}"
    exit 1
fi

if [ ! -d "$SAM_CHECKPOINTS" ]; then
    echo -e "${YELLOW}错误: 找不到 SAM 检查点目录 $SAM_CHECKPOINTS${NC}"
    exit 1
fi

# 检查是否已经在运行
if pgrep -f "rocket_gradio.py" > /dev/null; then
    echo -e "${YELLOW}⚠️  检测到已有 rocket_gradio 进程在运行${NC}"
    echo -e "${YELLOW}   请先运行 stop_rocket_gradio.sh 停止现有进程${NC}"
    exit 1
fi

# 切换到项目目录
cd "$PROJECT_DIR"

# 设置环境变量
export PYTHONPATH="$ROCKET_SAM_PATH:$PYTHONPATH"
export LIBGL_DRIVERS_PATH="/usr/lib/x86_64-linux-gnu/dri"
export MESA_GL_VERSION_OVERRIDE=3.3
export MESA_GLSL_VERSION_OVERRIDE=330

# 日志文件
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/rocket_gradio_$(date +%Y%m%d_%H%M%S).log"

# 启动应用
echo -e "${GREEN}📦 使用 conda 环境: minestudio${NC}"
echo -e "${GREEN}🔧 设置环境变量...${NC}"
echo -e "${GREEN}🌐 启动 Gradio 服务 (端口: 7862)...${NC}"
echo -e "${GREEN}📝 日志文件: $LOG_FILE${NC}"
echo ""

# 后台运行并保存日志
nohup "$CONDA_ENV/bin/python" "$SCRIPT_PATH" \
    --sam-path "$SAM_CHECKPOINTS" \
    --port 7862 > "$LOG_FILE" 2>&1 &

# 获取进程 ID
PID=$!
sleep 3

# 检查进程是否还在运行
if ps -p $PID > /dev/null 2>&1; then
    echo -e "${GREEN}✅ 应用已启动！${NC}"
    echo -e "${GREEN}   PID: $PID${NC}"
    echo -e "${GREEN}   访问地址: http://127.0.0.1:7862${NC}"
    echo -e "${GREEN}   日志文件: $LOG_FILE${NC}"
    echo -e "${YELLOW}   使用 'tail -f $LOG_FILE' 查看实时日志${NC}"
    echo -e "${YELLOW}   使用 './stop_rocket_gradio.sh' 停止应用${NC}"
else
    echo -e "${RED}❌ 应用启动失败，请查看日志: $LOG_FILE${NC}"
    tail -20 "$LOG_FILE"
    exit 1
fi

