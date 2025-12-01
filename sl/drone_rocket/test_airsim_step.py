"""
AirSim 步进模式测试脚本
功能：连接 AirSim，用户每按一次按键（Enter），步进一帧并保存 FPV 图像
"""

import airsim
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
import os
from datetime import datetime


def airsim_image_to_numpy(airsim_image):
    """将 AirSim 图像字节转换为 numpy 数组 (RGB 格式)"""
    if airsim_image is None:
        return None
    
    try:
        # AirSim 返回 PNG/JPEG 编码的字节，使用 PIL 解码
        img = Image.open(BytesIO(airsim_image))
        img_rgb = np.array(img)
        
        # 确保 RGB 格式 (PIL 默认返回 RGB)
        if len(img_rgb.shape) == 2:
            # 灰度图，转换为 RGB
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.shape[2] == 4:
            # RGBA，转换为 RGB
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)
        
        return img_rgb.astype(np.uint8)
    except Exception as e:
        print(f"图像解码失败: {e}")
        return None


def main():
    """主函数：连接 AirSim，实现步进模式"""
    print("=" * 60)
    print("AirSim 步进模式测试")
    print("=" * 60)
    
    # 创建保存图像的文件夹
    save_dir = "airsim_fpv_images"
    os.makedirs(save_dir, exist_ok=True)
    print(f"FPV 图像将保存到: {os.path.abspath(save_dir)}")
    
    try:
        # 1. 连接到 AirSim
        print("\n正在连接到 AirSim 模拟器...")
        client = airsim.MultirotorClient()
        client.confirmConnection()
        print("✓ 连接成功！")
        
        # 2. 启用 API 控制
        print("启用 API 控制...")
        client.enableApiControl(True)
        print("✓ API 控制已启用")
        
        # 3. 解锁无人机
        print("解锁无人机...")
        client.armDisarm(True)
        print("✓ 无人机已解锁")
        
        # 4. 起飞到 10 米高度
        print("起飞到 10 米高度...")
        client.takeoffAsync().join()
        client.moveToZAsync(-10, 5).join()  # NED 坐标系中，Z 向下为正，-10 表示向上 10 米
        print("✓ 起飞完成")
        
        
        # 5. 暂停仿真（关键步骤）
        print("\n暂停仿真，进入步进模式...")
        client.simPause(True)
        print("✓ 仿真已暂停")
        
        # 设置前进速度参数（在步进模式下使用）
        forward_velocity = 5.0  # 前进速度 (m/s)，可以根据需要调整
        
        # 6. 获取初始 FPV 图像
        print("\n获取初始 FPV 图像...")
        airsim_image = client.simGetImage("0", airsim.ImageType.Scene)
        img_rgb = airsim_image_to_numpy(airsim_image)
        if img_rgb is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = os.path.join(save_dir, f"fpv_step_000_{timestamp}.png")
            cv2.imwrite(filename, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            print(f"✓ 初始图像已保存: {filename}")
        
        # 7. 步进循环
        step_count = 0
        print("\n" + "=" * 60)
        print("步进模式说明：")
        print("  - 按 Enter 键：步进一帧，无人机前进并保存 FPV 图像")
        print("  - 输入 'q' 或 'quit'：退出程序")
        print(f"  - 前进速度: {forward_velocity} m/s")
        print("=" * 60 + "\n")
        
        while True:
            # 等待用户输入
            user_input = input(f"步骤 {step_count + 1}: 按 Enter 步进，输入 'q' 退出: ").strip().lower()
            
            if user_input in ['q', 'quit', 'exit']:
                print("\n退出步进模式...")
                break
            
            # 步进一帧
            try:
                # 在步进前，给无人机一个前进速度命令
                # NED 坐标系：vx 向前为正，vy 向右为正，vz 向下为正
                # 设置前进速度（vx），保持高度（vz=0），不侧移（vy=0）
                # 使用很短的持续时间，在步进模式下通过继续仿真来执行
                client.moveByVelocityAsync(
                    vx=forward_velocity,  # 前进速度
                    vy=0.0,               # 不侧移
                    vz=0.0,               # 保持高度
                    duration=0.01         # 很短的持续时间，实际执行由步进控制
                )
                
                # 继续仿真一小段时间，让无人机执行前进命令
                # 使用时间而不是帧数，更精确控制前进距离
                step_time = 0.1  # 每次步进的时间（秒），可以根据需要调整
                client.simContinueForTime(step_time)
                
                # 获取 FPV 图像
                airsim_image = client.simGetImage("0", airsim.ImageType.Scene)
                img_rgb = airsim_image_to_numpy(airsim_image)
                
                if img_rgb is not None:
                    step_count += 1
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    filename = os.path.join(save_dir, f"fpv_step_{step_count:04d}_{timestamp}.png")
                    
                    # # 保存图像（OpenCV 使用 BGR 格式）
                    # cv2.imwrite(filename, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
                    # print(f"  ✓ 步进完成，图像已保存: {filename}")
                    
                    # 获取无人机状态信息
                    state = client.getMultirotorState()
                    pos = state.kinematics_estimated.position
                    vel = state.kinematics_estimated.linear_velocity
                    print(f"  ✓ 位置: x={pos.x_val:.2f}, y={pos.y_val:.2f}, z={pos.z_val:.2f}")
                    print(f"  ✓ 速度: vx={vel.x_val:.2f}, vy={vel.y_val:.2f}, vz={vel.z_val:.2f}")
                else:
                    print("  ⚠ 警告: 无法获取图像")
                    
            except Exception as e:
                print(f"  ✗ 步进时出错: {e}")
                import traceback
                traceback.print_exc()
        
        # 8. 清理：降落并断开连接
        print("\n正在降落...")
        try:
            client.simPause(False)  # 恢复仿真
            client.landAsync().join()
            client.armDisarm(False)
            print("✓ 降落完成")
        except Exception as e:
            print(f"⚠ 降落时出错: {e}")
        
        print(f"\n总共保存了 {step_count + 1} 张 FPV 图像")
        print(f"图像保存在: {os.path.abspath(save_dir)}")
        print("\n程序结束。")
        
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n请确保 AirSim 模拟器正在运行！")


if __name__ == "__main__":
    main()

