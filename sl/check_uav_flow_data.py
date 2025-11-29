import os
import sys
import json
import torch
import pandas as pd
import numpy as np
from PIL import Image
import io


def _describe(obj, f, indent: int = 0, max_list_preview: int = 5):
    """递归描述对象的结构和内容"""
    pad = '  ' * indent
    if hasattr(obj, 'shape') and hasattr(obj, 'dtype'):
        f.write(f"{pad}tensor, shape={tuple(obj.shape)}, dtype={obj.dtype}\n")
        # 直接使用 tensor 默认的打印方式
        try:
            f.write(f"{pad}  {obj}\n")
        except Exception as e:
            f.write(f"{pad}  tensor=<unable to print: {e}>\n")
        return
    if isinstance(obj, dict):
        f.write(f"{pad}dict {{\n")
        for k in sorted(obj.keys()):
            f.write(f"{pad}  {k}:\n")
            try:
                _describe(obj[k], f, indent + 2, max_list_preview)
            except Exception as e:
                f.write(f"{pad}    <unprintable: {e}>\n")
        f.write(f"{pad}}}\n")
        return
    if isinstance(obj, (list, tuple)):
        length = len(obj)
        f.write(f"{pad}{type(obj).__name__}(len={length})\n")
        preview = obj[:max_list_preview]
        for i, v in enumerate(preview):
            try:
                if isinstance(v, str):
                    # 字符串直接在同一行打印
                    f.write(f"{pad}  [{i}]: '{v}'\n")
                else:
                    # 非字符串，先打印索引，再递归打印内容
                    f.write(f"{pad}  [{i}]:\n")
                    _describe(v, f, indent + 1, max_list_preview)
            except Exception as e:
                f.write(f"{pad}  [{i}]: <unprintable: {e}>\n")
        if length > max_list_preview:
            f.write(f"{pad}  ... ({length - max_list_preview} more)\n")
        return
    if isinstance(obj, str):
        f.write(f"{pad}'{obj}'\n")
        return
    f.write(f"{pad}type={type(obj)}, value={obj}\n")


def read_first_parquet_row(data_dir):
    """从parquet文件读取第一条数据"""
    # 找到第一个parquet文件
    parquet_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.parquet')])
    if not parquet_files:
        raise ValueError(f"在 {data_dir} 中未找到parquet文件")
    
    first_file = os.path.join(data_dir, parquet_files[0])
    print(f"读取文件: {first_file}")
    
    # 读取parquet文件
    df = pd.read_parquet(first_file)
    if len(df) == 0:
        raise ValueError(f"文件 {first_file} 为空")
    
    # 获取第一条数据
    first_row = df.iloc[0]
    
    # 构建数据字典
    data_dict = {}
    
    # 处理id
    data_dict['id'] = first_row['id']
    data_dict['frame_idx'] = torch.tensor([first_row['frame_idx']], dtype=torch.int64)
    
    # 处理image
    image_data = first_row['image']
    if isinstance(image_data, dict):
        if 'bytes' in image_data and image_data['bytes'] is not None:
            # 从bytes解码图像
            try:
                img = Image.open(io.BytesIO(image_data['bytes']))
                img_array = np.array(img)
                # 转换为torch tensor，形状为 (H, W, C) -> (1, H, W, C)
                img_tensor = torch.from_numpy(img_array).unsqueeze(0)
                # 如果是RGB，转换为 (1, C, H, W)
                if len(img_tensor.shape) == 4 and img_tensor.shape[-1] == 3:
                    img_tensor = img_tensor.permute(0, 3, 1, 2)
                data_dict['image'] = img_tensor
            except Exception as e:
                print(f"警告: 无法解码图像: {e}")
                data_dict['image'] = torch.tensor([], dtype=torch.uint8)
        else:
            data_dict['image'] = torch.tensor([], dtype=torch.uint8)
    
    # 处理log
    log_data = first_row['log']
    if isinstance(log_data, str):
        log_data = json.loads(log_data)
    
    if isinstance(log_data, dict):
        # 转换raw_logs和preprocessed_logs为tensor
        for key in ['raw_logs', 'preprocessed_logs']:
            if key in log_data and isinstance(log_data[key], list):
                try:
                    # 转换为numpy array再转为tensor
                    arr = np.array(log_data[key])
                    data_dict[key] = torch.from_numpy(arr).unsqueeze(0)  # 添加batch维度
                except Exception as e:
                    print(f"警告: 无法转换 {key}: {e}")
                    data_dict[key] = log_data[key]
        
        # 保留instruction等字符串字段
        for key in ['instruction', 'instruction_unified']:
            if key in log_data:
                data_dict[key] = log_data[key]
    
    return data_dict


def print_first_row(data_dir, output_file=None):
    """读取并打印第一条数据"""
    # 读取第一条数据
    data_dict = read_first_parquet_row(data_dir)
    
    # 打印到标准输出或文件
    if output_file:
        f = open(output_file, 'w', encoding='utf-8')
    else:
        f = sys.stdout

    try:
        f.write("=" * 80 + "\n")
        f.write("First Row from UAV_Flow_data - Full Data Example\n")
        f.write("=" * 80 + "\n")
        f.write("\n")

        if isinstance(data_dict, dict):
            for key in sorted(data_dict.keys()):
                f.write(f"\n{'=' * 80}\n")
                f.write(f"Key: {key}\n")
                f.write(f"{'=' * 80}\n")
                _describe(data_dict[key], f, indent=0)
                f.write("\n")
        else:
            f.write(f"data type: {type(data_dict)}\n")

        f.write("\n")
        f.write("=" * 80 + "\n")
        f.write("End of First Row Data\n")
        f.write("=" * 80 + "\n")
    finally:
        if output_file:
            f.close()
            print(f"\n✓ First row data has been saved to: {output_file}\n")
        else:
            f.flush()


def main():
    # 默认使用UAV_Flow_data路径
    default_data_dir = os.path.expanduser("~/shilong_projects/UAV_Flow_data")
    # 默认输出文件路径
    default_output_file = "/home/shilong/shilong_projects/MineStudio/sl/UAV_Flow_data.log"
    
    # 尝试从命令行参数获取
    if len(sys.argv) > 1:
        data_dir = os.path.expanduser(sys.argv[1])
        print(f"从命令行参数读取数据路径: {data_dir}")
    else:
        data_dir = default_data_dir
        print(f"使用默认数据路径: {data_dir}")
    
    # 检查路径是否存在
    if not os.path.exists(data_dir):
        print(f"错误: 数据路径不存在: {data_dir}")
        print("用法: python check_uav_flow_data.py [数据路径] [输出文件]")
        sys.exit(1)
    
    # 如果提供了输出文件参数，使用它；否则使用默认文件
    output_file = sys.argv[2] if len(sys.argv) > 2 else default_output_file
    print_first_row(data_dir, output_file)


if __name__ == '__main__':
    main()

