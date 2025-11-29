#!/bin/bash

# 设置新的 GitHub 仓库
# 使用方法: ./setup_github.sh your-username your-repo-name

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "使用方法: ./setup_github.sh <github-username> <repo-name>"
    echo "示例: ./setup_github.sh shilong minestudio_my"
    exit 1
fi

GITHUB_USER=$1
REPO_NAME=$2

echo "正在设置 GitHub 仓库: $GITHUB_USER/$REPO_NAME"

# 添加新的 remote
git remote add origin git@github.com:$GITHUB_USER/$REPO_NAME.git

# 检查 remote 是否添加成功
echo ""
echo "当前的 Git remote 配置:"
git remote -v

echo ""
echo "下一步操作:"
echo "1. 在 GitHub 上创建新仓库: $REPO_NAME"
echo "2. 运行以下命令提交并推送代码:"
echo "   git add ."
echo "   git commit -m 'Initial commit: renamed to minestudio_my'"
echo "   git push -u origin master"
echo ""
echo "或者如果你想使用 main 分支:"
echo "   git branch -M main"
echo "   git push -u origin main"

