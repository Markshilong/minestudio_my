#!/bin/bash

replaceable=0
port=0
seed="NONE"
maxMem="2G"
device="egl"
fatjar=build/libs/mcprec-6.13.jar

while [ $# -gt 0 ]
do
    case "$1" in
        -replaceable) replaceable=1;;
        -port) port="$2"; shift;;
        -seed) seed="$2"; shift;;
        -maxMem) maxMem="$2"; shift;;
        -device) device="$2"; shift;;
        -fatjar) fatjar="$2"; shift;;
        *) echo >&2 \
            "usage: $0 [-replaceable] [-port <port>] [-seed <seed>] [-maxMem <maxMem>] [-device <device>] [-fatjar <fatjar>]"
            exit 1;;
    esac
    shift
done

if ! [[ $port =~ ^-?[0-9]+$ ]]; then
    echo "Port value should be numeric"
    exit 1
fi


if [ \( $port -lt 0 \) -o \( $port -gt 65535 \) ]; then
    echo "Port value out of range 0-65535"
    exit 1
fi

# 修复GLIBCXX版本冲突问题：优先使用系统的libstdc++而不是conda的
# 构建新的LD_LIBRARY_PATH，完全排除conda环境的lib目录
NEW_LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu"

if [ -n "$CONDA_PREFIX" ]; then
    # 如果存在conda环境，从原始LD_LIBRARY_PATH中排除conda的lib目录
    if [ -n "$LD_LIBRARY_PATH" ]; then
        for path in $(echo "$LD_LIBRARY_PATH" | tr ':' ' '); do
            # 排除conda环境的lib目录
            if [ -n "$path" ] && [[ ! "$path" =~ ^${CONDA_PREFIX}/lib ]]; then
                NEW_LD_LIBRARY_PATH="${NEW_LD_LIBRARY_PATH}:${path}"
            fi
        done
    fi
else
    # 如果没有conda环境，保留原始的LD_LIBRARY_PATH
    if [ -n "$LD_LIBRARY_PATH" ]; then
        NEW_LD_LIBRARY_PATH="${NEW_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH}"
    fi
fi

# 使用LD_PRELOAD强制使用系统的libstdc++（如果存在）
SYSTEM_LIBSTDCXX="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if [ -f "$SYSTEM_LIBSTDCXX" ]; then
    export LD_PRELOAD="$SYSTEM_LIBSTDCXX"
fi

export LD_LIBRARY_PATH="$NEW_LD_LIBRARY_PATH"

if [ "$device" == "cpu" ]; then
    if [ "$(uname)" = "Darwin" ]; then
        java -Xmx$maxMem -XstartOnFirstThread -jar $fatjar --envPort=$port
    else
        # 在xvfb-run命令中显式传递环境变量
        env LD_LIBRARY_PATH="$NEW_LD_LIBRARY_PATH" LD_PRELOAD="${LD_PRELOAD:-}" \
            xvfb-run -a java -Xmx$maxMem -jar $fatjar --envPort=$port
    fi
else
    env LD_LIBRARY_PATH="$NEW_LD_LIBRARY_PATH" LD_PRELOAD="${LD_PRELOAD:-}" \
        vglrun -d $device java -Xmx$maxMem -jar $fatjar --envPort=$port
fi

[ $replaceable -gt 0 ]

