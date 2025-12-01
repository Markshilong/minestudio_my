import re
import os
import cv2
import time
from pathlib import Path
import argparse
import requests
import gradio as gr
import torch
import numpy as np
from io import BytesIO
from PIL import Image, ImageDraw
import airsim
# from minestudio.utils.realtime_sam.sam2.build_sam import build_sam2_camera_predictor
from sam2.build_sam import build_sam2_camera_predictor
from minestudio.models import RocketPolicy, load_rocket_policy
from minestudio.utils.vpt_lib.actions import ActionTransformer, Buttons
from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping

# AirSim-based Session class for drone control
class Session:
    """Session class for AirSim drone integration.
    Handles AirSim connection, drone control, and FPV image capture.
    """
    def __init__(self, model_path=None, sam_path=None, name_file_mapping=None):
        self.model_path = model_path
        self.sam_path = sam_path
        self.name_file_mapping = name_file_mapping
        self.current_image = np.zeros((360, 640, 3), dtype=np.uint8)
        self.clear_points()
        
        self.sam_choice = "base"
        if self.sam_path:
            self.load_sam()
        
        self.tracking_flag = True
        self.points = []
        self.points_label = []
        self.able_to_track = False
        self.segment_type = "Approach"
        self.obj_mask = np.zeros((360, 640), dtype=np.uint8)
        self.num_steps = 0
        self.image_history = []
        self.client = None  # AirSim client, initialized in reset
        self.is_armed = False  # Track if drone is armed
        self.agent = None  # Agent model, loaded in reset
        self.state = None  # Agent state
        self.action_transformer = None  # Action transformer, initialized in reset
        self.action_mapper = None  # Action mapper, initialized in reset
        # Debug info for action tracking
        self.last_policy_action = None  # Last policy action from agent
        self.last_env_action = None  # Last env action (Minecraft format)
        self.last_airsim_action = None  # Last AirSim action
        self.last_conversion_debug = []  # Last conversion debug info
    
    def _execute_action(self, action):
        """Execute an action in AirSim. Helper method to avoid code duplication.
        This method waits for action completion (used for non-step mode).
        """
        state = self.client.getMultirotorState()
        velocity = 5.0  # m/s
        duration = 0.5  # seconds
        
        # Map action keys to AirSim commands
        if action.get("move_forward", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(velocity, 0, 0, duration).join()
        elif action.get("move_backward", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(-velocity, 0, 0, duration).join()
        elif action.get("move_left", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, -velocity, 0, duration).join()
        elif action.get("move_right", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, velocity, 0, duration).join()
        elif action.get("move_up", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, 0, -velocity, duration).join()
        elif action.get("move_down", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, 0, velocity, duration).join()
        elif action.get("rotate_left", 0) == 1:
            # Get current yaw from quaternion
            orientation = state.kinematics_estimated.orientation
            _, _, yaw = airsim.to_eularian_angles(orientation)
            current_yaw = yaw * 180 / np.pi
            self.client.rotateToYawAsync(current_yaw - 10).join()
        elif action.get("rotate_right", 0) == 1:
            # Get current yaw from quaternion
            orientation = state.kinematics_estimated.orientation
            _, _, yaw = airsim.to_eularian_angles(orientation)
            current_yaw = yaw * 180 / np.pi
            self.client.rotateToYawAsync(current_yaw + 10).join()
        elif action.get("hover", 0) == 1:
            self.client.hoverAsync().join()
        elif action.get("land", 0) == 1:
            self.client.landAsync().join()
            self.is_armed = False
        elif action.get("takeoff", 0) == 1:
            if not self.is_armed:
                self.client.armDisarm(True)
                self.is_armed = True
            self.client.takeoffAsync().join()
        else:
            # Default: hover
            self.client.hoverAsync().join()
    
    def _policy_action_to_airsim_action(self, policy_action, verbose=False):
        """Convert RocketPolicy output action to AirSim action format.
        完全模仿 env.step() 内部的 agent_action_to_env_action() 转换过程。
        
        Args:
            policy_action: Dict with 'buttons' and 'camera' tensors from RocketPolicy
                          When using input_shape="*", these are scalars or 1D arrays
            verbose: If True, print detailed conversion steps
            
        Returns:
            Tuple of (env_action, airsim_action, debug_info):
            - env_action: Dict with Minecraft action keys (forward, back, left, right, camera, etc.)
            - airsim_action: Dict with AirSim action keys (move_forward, move_backward, etc.)
            - debug_info: List of debug strings for printing
        """
        debug_info = []
        
        try:
            # Step 1: 打印原始 Rocket Model 输出
            if verbose:
                if isinstance(policy_action["buttons"], torch.Tensor):
                    buttons_str = f"tensor(shape={policy_action['buttons'].shape}, dtype={policy_action['buttons'].dtype})"
                else:
                    buttons_str = str(policy_action["buttons"])
                
                if isinstance(policy_action["camera"], torch.Tensor):
                    camera_str = f"tensor(shape={policy_action['camera'].shape}, dtype={policy_action['camera'].dtype})"
                else:
                    camera_str = str(policy_action["camera"])
                
                debug_info.append(f"🔹 Rocket Model: {{'buttons': {buttons_str}, 'camera': {camera_str}}}")
            
            # Step 2: 完全模仿 agent_action_to_env_action() 的转换过程
            # 参考 entry.py:147-169
            action = policy_action.copy()
            
            # Step 2.1: 处理 tuple 格式（如果需要）
            if isinstance(action, tuple):
                action = {
                    'buttons': action[0], 
                    'camera': action[1], 
                }
            
            # Step 2.2: 转换为 numpy（完全模仿 entry.py:162-166）
            if isinstance(action["buttons"], torch.Tensor):
                buttons_numpy = action["buttons"].cpu().numpy()
            else:
                buttons_numpy = action["buttons"]
                
            if isinstance(action["camera"], torch.Tensor):
                camera_numpy = action["camera"].cpu().numpy()
            else:
                camera_numpy = action["camera"]
            
            action_numpy = {
                "buttons": buttons_numpy,
                "camera": camera_numpy
            }
            
            # Step 2.3: 确保有正确的batch维度（用于action_mapper）
            # action_mapper.to_factored 需要batch维度
            if buttons_numpy.ndim == 0:
                buttons_numpy = buttons_numpy[None]  # scalar -> (1,)
            elif buttons_numpy.ndim == 1 and len(buttons_numpy) == 1:
                buttons_numpy = buttons_numpy  # Already (1,)
            else:
                # 如果是多维，取第一个
                buttons_numpy = buttons_numpy[0] if buttons_numpy.ndim > 0 else buttons_numpy
                buttons_numpy = np.array([buttons_numpy]) if np.isscalar(buttons_numpy) else buttons_numpy[None]
            
            if camera_numpy.ndim == 0:
                camera_numpy = camera_numpy[None]  # scalar -> (1,)
            elif camera_numpy.ndim == 1 and len(camera_numpy) == 1:
                camera_numpy = camera_numpy  # Already (1,)
            else:
                camera_numpy = camera_numpy[0] if camera_numpy.ndim > 0 else camera_numpy
                camera_numpy = np.array([camera_numpy]) if np.isscalar(camera_numpy) else camera_numpy[None]
            
            # Step 2.4: 转换为 factored action（完全模仿 entry.py:167）
            action_dict = {
                "buttons": buttons_numpy,
                "camera": camera_numpy
            }
            factored_action = self.action_mapper.to_factored(action_dict)
            
            # Step 2.5: 转换为环境格式（完全模仿 entry.py:168）
            env_action = self.action_transformer.policy2env(factored_action)
            
            if verbose:
                # 格式化Minecraft环境动作输出
                # policy2env() 返回的字典包含所有按键（Buttons.ALL）和 camera
                # 按键值应该是标量（单个值），因为 numpy_to_dict() 会从数组中提取单个值
                mc_actions = []
                
                # 先显示所有非零的按键动作
                button_actions = []
                for key, value in env_action.items():
                    if key == "camera":
                        continue  # camera 单独处理
                    
                    # 处理按键值（应该是标量，但可能是数组）
                    # 从 policy2env() 的实现看，按键值应该是标量（单个值）
                    # 因为 numpy_to_dict() 会从数组中提取单个值: out = {name: acs["buttons"][..., i] for ...}
                    if isinstance(value, np.ndarray):
                        # 如果是数组，提取标量值
                        if value.ndim == 0:
                            val = value.item()
                        elif value.size == 1:
                            val = value.item()
                        else:
                            # 如果是多维数组，取第一个元素
                            val = value.flat[0]
                    else:
                        # 标量值
                        val = value
                    
                    # 按键值应该是 0 或 1（uint8）
                    # 显示所有非零的按键
                    if val != 0:
                        button_actions.append(f"{key}={int(val)}")
                
                # 显示按键动作（如果有）
                if button_actions:
                    mc_actions.extend(button_actions)
                # 注意：如果所有按键都是0，这里不会显示任何按键，这是正常的
                # 因为 Minecraft 动作可能只有 camera 移动，没有按键按下
                # 例如：只转动视角（camera）而不移动（forward/back/left/right都是0）
                
                # 显示 camera（总是显示，因为它是连续值）
                if "camera" in env_action:
                    camera_value = env_action["camera"]
                    if isinstance(camera_value, np.ndarray):
                        # 处理不同维度的 camera 数组
                        if camera_value.ndim == 0:
                            cam_val = camera_value.item()
                            mc_actions.append(f"camera={cam_val:.2f}")
                        elif camera_value.size >= 2:
                            # 取前两个值（pitch, yaw）
                            if camera_value.ndim == 1:
                                cam_val = camera_value[:2]
                            else:
                                # 如果是多维，取第一个batch的第一个元素
                                cam_val = camera_value.flat[:2] if camera_value.size >= 2 else camera_value
                            mc_actions.append(f"camera=[{cam_val[0]:.2f}, {cam_val[1]:.2f}]")
                        else:
                            mc_actions.append(f"camera={camera_value}")
                    else:
                        mc_actions.append(f"camera={camera_value}")
                
                if mc_actions:
                    debug_info.append(f"🔹 Rocket Model mc env.step() 转换: {', '.join(mc_actions)}")
                else:
                    debug_info.append("🔹 Rocket Model mc env.step() 转换: 无动作")
            
            # Step 3: 将Minecraft动作映射到AirSim动作
            airsim_action = NOOP_ACTION.copy()
            
            # Map movement actions
            if env_action.get("forward", 0) == 1:
                airsim_action["move_forward"] = 1
            elif env_action.get("back", 0) == 1:
                airsim_action["move_backward"] = 1
            
            if env_action.get("left", 0) == 1:
                airsim_action["move_left"] = 1
            elif env_action.get("right", 0) == 1:
                airsim_action["move_right"] = 1
            
            # Map camera to rotation (simplified mapping)
            camera_delta = env_action.get("camera", np.array([0, 0]))
            if isinstance(camera_delta, np.ndarray) and len(camera_delta) == 2:
                # camera[0] is pitch (up/down), camera[1] is yaw (left/right)
                yaw_delta = camera_delta[1]  # yaw rotation
                pitch_delta = camera_delta[0]  # pitch (can map to move_up/down)
                
                # Map yaw to rotation
                if abs(yaw_delta) > 1.0:  # threshold to avoid noise
                    if yaw_delta > 0:
                        airsim_action["rotate_right"] = 1
                    else:
                        airsim_action["rotate_left"] = 1
                
                # Map pitch to vertical movement (optional)
                if abs(pitch_delta) > 1.0:
                    if pitch_delta > 0:
                        airsim_action["move_down"] = 1
                    else:
                        airsim_action["move_up"] = 1
            
            # If no movement action, hover
            has_movement = any([
                airsim_action.get("move_forward", 0),
                airsim_action.get("move_backward", 0),
                airsim_action.get("move_left", 0),
                airsim_action.get("move_right", 0),
                airsim_action.get("move_up", 0),
                airsim_action.get("move_down", 0),
                airsim_action.get("rotate_left", 0),
                airsim_action.get("rotate_right", 0),
            ])
            if not has_movement:
                airsim_action["hover"] = 1
            
            if verbose:
                # 格式化AirSim动作输出
                airsim_actions = []
                for key, value in airsim_action.items():
                    if value != 0:
                        airsim_actions.append(key)
                if airsim_actions:
                    debug_info.append(f"🔹 Rocket Model AirSim 转换: {', '.join(airsim_actions)}")
                else:
                    debug_info.append("🔹 Rocket Model AirSim 转换: hover (悬停)")
            
            return env_action, airsim_action, debug_info
        except Exception as e:
            error_msg = f"转换policy动作到AirSim动作时出错: {e}"
            debug_info.append(error_msg)
            print(error_msg)
            import traceback
            traceback.print_exc()
            return {}, NOOP_ACTION.copy(), debug_info
    
    def _set_velocity_command(self, action):
        """Set velocity command without waiting for completion.
        Used for step-by-step mode where action executes during stepping.
        Returns the velocity command tuple (vx, vy, vz) or None for special actions.
        """
        state = self.client.getMultirotorState()
        velocity = 5.0  # m/s
        duration = 0.01  # 很短的持续时间，实际执行由步进控制
        
        # Map action keys to velocity commands (不等待完成)
        if action.get("move_forward", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(velocity, 0, 0, duration)
            return (velocity, 0, 0)
        elif action.get("move_backward", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(-velocity, 0, 0, duration)
            return (-velocity, 0, 0)
        elif action.get("move_left", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, -velocity, 0, duration)
            return (0, -velocity, 0)
        elif action.get("move_right", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, velocity, 0, duration)
            return (0, velocity, 0)
        elif action.get("move_up", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, 0, -velocity, duration)
            return (0, 0, -velocity)
        elif action.get("move_down", 0) == 1:
            self.client.moveByVelocityBodyFrameAsync(0, 0, velocity, duration)
            return (0, 0, velocity)
        elif action.get("rotate_left", 0) == 1:
            # 对于旋转，设置旋转命令但不等待完成
            orientation = state.kinematics_estimated.orientation
            _, _, yaw = airsim.to_eularian_angles(orientation)
            current_yaw = yaw * 180 / np.pi
            self.client.rotateToYawAsync(current_yaw - 10)
            return None  # 旋转是特殊动作
        elif action.get("rotate_right", 0) == 1:
            orientation = state.kinematics_estimated.orientation
            _, _, yaw = airsim.to_eularian_angles(orientation)
            current_yaw = yaw * 180 / np.pi
            self.client.rotateToYawAsync(current_yaw + 10)
            return None  # 旋转是特殊动作
        elif action.get("hover", 0) == 1:
            self.client.hoverAsync()
            return (0, 0, 0)
        elif action.get("land", 0) == 1:
            # 降落动作需要特殊处理，可能需要恢复仿真
            self.client.landAsync()
            self.is_armed = False
            return None
        elif action.get("takeoff", 0) == 1:
            if not self.is_armed:
                self.client.armDisarm(True)
                self.is_armed = True
            self.client.takeoffAsync()
            return None
        else:
            # Default: hover
            self.client.hoverAsync()
            return (0, 0, 0)
        
    def _airsim_image_to_numpy(self, airsim_image):
        """Convert AirSim image bytes to numpy array (RGB format)."""
        if airsim_image is None:
            return np.zeros((360, 640, 3), dtype=np.uint8)
        
        try:
            # AirSim returns PNG/JPEG encoded bytes, decode using PIL
            img = Image.open(BytesIO(airsim_image))
            img_rgb = np.array(img)
            
            # Resize to expected size (360, 640) if needed
            if img_rgb.shape[:2] != (360, 640):
                img_rgb = cv2.resize(img_rgb, (640, 360), interpolation=cv2.INTER_CUBIC)
            
            # Ensure RGB format (PIL returns RGB by default)
            if len(img_rgb.shape) == 2:
                # Grayscale, convert to RGB
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
            elif img_rgb.shape[2] == 4:
                # RGBA, convert to RGB
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)
            
            return img_rgb.astype(np.uint8)
        except Exception as e:
            print(f"图像解码失败: {e}")
            return np.zeros((360, 640, 3), dtype=np.uint8)
        
    def reset(self, env_name):
        """Reset the AirSim environment: connect, takeoff, and get FPV image."""
        self.image_history = []
        self.num_steps = 0
        # Clear debug info
        self.last_policy_action = None
        self.last_env_action = None
        self.last_airsim_action = None
        self.last_conversion_debug = []
        
        try:
            # Connect to AirSim
            print("正在连接到AirSim模拟器...")
            self.client = airsim.MultirotorClient()
            self.client.confirmConnection()
            
            # Enable API control
            print("启用API控制...")
            self.client.enableApiControl(True)
            
            # Reset the drone (if already flying, land first)
            if self.is_armed:
                try:
                    self.client.landAsync().join()
                    time.sleep(1)
                except:
                    pass
            
            # Arm the drone
            print("解锁无人机...")
            self.client.armDisarm(True)
            self.is_armed = True
            
            # Takeoff to 10 meters height
            print("起飞到10米高度...")
            self.client.takeoffAsync().join()
            self.client.moveToZAsync(-4, 5).join()  # NED坐标系中，Z向下为正，-4表示向上4米
            
            # Wait a bit for stabilization (similar to rocket's 30 noop steps)
            for i in range(10):
                time.sleep(0.1)
                self.client.hoverAsync().join()
            
            # Load agent model - 完全模仿 utils.py 的加载方式
            # model_path 现在有默认值，所以总是会尝试加载
            try:
                print(f"加载Agent模型: {self.model_path}")
                if os.path.exists(self.model_path):
                    agent = load_rocket_policy(self.model_path)
                else:
                    agent = RocketPolicy.from_pretrained(self.model_path)
                self.agent = agent.to("cuda")
                self.agent.eval()
                print(f"✓ Agent模型加载成功: {self.model_path}")
                
                # Initialize action transformer and mapper for converting policy output to env format
                self.action_transformer = ActionTransformer(
                    camera_maxval=10,
                    camera_binsize=2,
                    camera_quantization_scheme="linear",
                    camera_mu=5,
                )
                self.action_mapper = CameraHierarchicalMapping(n_camera_bins=11)
            except Exception as e:
                print(f"Agent模型加载失败: {e}")
                import traceback
                traceback.print_exc()
                self.agent = None
                self.action_transformer = None
                self.action_mapper = None
            
            # Clear agent memory
            self.clear_agent_memory()
            
            # Pause simulation to enter step-by-step mode (关键步骤)
            print("暂停仿真，进入步进模式...")
            self.client.simPause(True)
            print("✓ 仿真已暂停，进入步进模式")
            
            # Get initial FPV image
            print("获取初始FPV图像...")
            airsim_image = self.client.simGetImage("0", airsim.ImageType.Scene)
            self.current_image = self._airsim_image_to_numpy(airsim_image)
            self.image_history.append(self.current_image.copy())
            
            print("环境重置完成！已进入步进模式")
            return self.current_image
            
        except Exception as e:
            print(f"AirSim连接或重置失败: {e}")
            # Return black image on error
            self.current_image = np.zeros((360, 640, 3), dtype=np.uint8)
        return self.current_image
    
    def step(self, input_action=None):
        """Step the AirSim environment: set action command, then step forward while action executes.
        Similar to test_airsim_step.py - action executes during stepping, not before.
        """
        if self.client is None:
            print("警告: AirSim客户端未初始化，请先调用reset()")
            return self.current_image
        
        try:
            # 确保仿真处于暂停状态（步进模式）
            # 如果当前未暂停，先暂停
            # 注意：在步进模式下，仿真应该始终是暂停的
            
            # 确定要执行的动作
            action_to_execute = None
            if input_action is not None:
                action_to_execute = input_action
            else:
                # No input action, use agent or default
                if hasattr(self, "agent") and self.agent is not None:
                    # Prepare observation for agent
                    # Format should match what RocketPolicy expects: (h, w, c) for image, (h, w) for mask
                    # get_action with input_shape="*" will automatically add batch and time dimensions
                    
                    # obj_id: scalar tensor (will be expanded to (1,) by get_action)
                    obj_id = torch.tensor(SEGMENT_MAPPING.get(self.segment_type, 0), dtype=torch.long)
                    
                    # obj_mask: resize to (224, 224) if needed
                    obj_mask = self.obj_mask if self.obj_mask is not None else np.zeros((360, 640), dtype=np.uint8)
                    obj_mask = obj_mask.astype(np.uint8)
                    if obj_mask.shape != (224, 224):
                        obj_mask = cv2.resize(obj_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
                    obj_mask = torch.tensor(obj_mask, dtype=torch.uint8)  # (224, 224)
                    
                    # Resize current image for agent observation: (360, 640, 3) -> (224, 224, 3)
                    obs_image = cv2.resize(self.current_image, (224, 224), interpolation=cv2.INTER_CUBIC)
                    obs_image = torch.tensor(obs_image, dtype=torch.float32) / 255.0  # (224, 224, 3)
                    
                    obs = {
                        'image': obs_image,  # (224, 224, 3) - will be expanded to (1, 1, 224, 224, 3) by get_action
                        'segment': {
                            'obj_id': obj_id,  # scalar - will be expanded to (1, 1) by get_action
                            'obj_mask': obj_mask,  # (224, 224) - will be expanded to (1, 1, 224, 224) by get_action
                        }
                    }
                    # Get action from agent: returns (buttons, camera) tensors
                    # input_shape="*" means single instance, get_action will add batch and time dims
                    policy_action, self.state = self.agent.get_action(obs, self.state, input_shape="*")
                    
                    # Convert policy action to env format, then to AirSim action (with verbose output)
                    env_action, airsim_action, conversion_debug = self._policy_action_to_airsim_action(policy_action, verbose=True)
                    
                    # Save debug info
                    self.last_policy_action = policy_action
                    self.last_env_action = env_action
                    self.last_airsim_action = airsim_action
                    self.last_conversion_debug = conversion_debug  # Save for later printing
                    
                    action_to_execute = airsim_action
            
            # 在步进前，设置速度命令（不等待完成）
            # 参考 test_airsim_step.py 的方式
            if action_to_execute is not None:
                self._set_velocity_command(action_to_execute)
            
            # 继续仿真一小段时间，让无人机在执行命令的同时步进
            # 使用时间而不是帧数，更精确控制前进距离
            step_time = 0.1  # 每次步进的时间（秒），可以根据需要调整
            self.client.simContinueForTime(step_time)
            
            # 获取 FPV 图像
            airsim_image = self.client.simGetImage("0", airsim.ImageType.Scene)
            self.current_image = self._airsim_image_to_numpy(airsim_image)
            
            # 确保仿真再次暂停（步进模式）
            self.client.simPause(True)
            
            # Apply tracking mask if enabled
            if self.able_to_track and self.tracking_flag:
                self.segment()
                image = self.apply_mask()
            else:
                image = self.current_image
            
            self.num_steps += 1
            self.image_history.append(image.copy())
            return image
            
        except Exception as e:
            print(f"执行动作时出错: {e}")
            import traceback
            traceback.print_exc()
            # Ensure simulation is paused even on error
            try:
                self.client.simPause(True)
            except:
                pass
        return self.current_image
    
    def clear_agent_memory(self):
        """Clear the agent's memory."""
        self.num_steps = 0
        if hasattr(self, "agent") and self.agent is not None:
            # Reset agent state if agent exists
            if hasattr(self.agent, "initial_state"):
                self.state = self.agent.initial_state()
            else:
                self.state = None
        else:
            self.state = None
    
    def clear_points(self):
        """Clear all points."""
        self.points = []
        self.points_label = []
    
    def segment(self):
        """Perform segmentation based on points."""
        if not hasattr(self, "predictor") or self.predictor is None:
            print("警告: SAM predictor 未加载，无法执行分割")
            return self.obj_mask
        
        if len(self.points) > 0 and len(self.points_label) > 0:
            self.able_to_track = True
            self.predictor.load_first_frame(self.current_image)
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                frame_idx=0, 
                obj_id=0,
                points=self.points,
                labels=self.points_label,
            )
        else:
            out_obj_ids, out_mask_logits = self.predictor.track(self.current_image)
        self.obj_mask = (out_mask_logits[0, 0] > 0.0).cpu().numpy()  # 360, 640
        self.clear_points()
        return self.obj_mask
    
    def apply_mask(self):
        """Apply segmentation mask to current image."""
        image = self.current_image.copy()
        color = COLORS[SEGMENT_MAPPING.get(self.segment_type, 0)]
        color = np.array(color).reshape(1, 1, 3)[:, :, ::-1]
        obj_mask = (self.obj_mask[..., None] * color).astype(np.uint8)
        image = cv2.addWeighted(image, 1.0, obj_mask, 0.5, 0.0)
        return image
    
    def clear_obj_mask(self):
        """Clear object mask."""
        self.obj_mask = np.zeros((360, 640), dtype=np.uint8)
    
    def load_sam(self):
        """Load SAM model."""
        if not self.sam_path:
            print("警告: sam_path 未设置，无法加载 SAM")
            return
        
        ckpt_mapping = {
            'large': [os.path.join(self.sam_path, "sam2_hiera_large.pt"), "sam2_hiera_l.yaml"],
            'base': [os.path.join(self.sam_path, "sam2_hiera_base_plus.pt"), "sam2_hiera_b+.yaml"],
            'small': [os.path.join(self.sam_path, "sam2_hiera_small.pt"), "sam2_hiera_s.yaml"], 
            'tiny': [os.path.join(self.sam_path, "sam2_hiera_tiny.pt"), "sam2_hiera_t.yaml"]
        }
        sam_ckpt, model_cfg = ckpt_mapping[self.sam_choice]
        # first release the old predictor
        if hasattr(self, "predictor"):
            del self.predictor
        self.predictor = build_sam2_camera_predictor(model_cfg, sam_ckpt)
        print(f"Successfully loaded SAM2 from {sam_ckpt}")
        self.able_to_track = False

class Pointer:
    """Placeholder Pointer class for Molmo integration.
    Future implementation will call model in AirSim environment.
    """
    def __init__(self, model_id=None, model_url=None):
        self.model_id = model_id
        self.model_url = model_url
        self.molmo_result = ""
        
    def gen_point(self, image, prompt):
        """Generate points based on prompt."""
        # TODO: Implement point generation
        return []

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), 
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (255, 255, 255), (0, 0, 0), (128, 128, 128),
    (128, 0, 0), (128, 128, 0), (0, 128, 0),
    (128, 0, 128), (0, 128, 128), (0, 0, 128),
]

SEGMENT_MAPPING = {
    "Approach": 0, "Interact": 1, "Hunt": 2, "Track": 3, "Land": 4, "Switch": 5
}

# Drone actions for AirSim
NOOP_ACTION = {
    "move_backward": 0,
    "move_down": 0,
    "move_forward": 0,
    "move_left": 0,
    "move_right": 0,
    "move_up": 0,
    "rotate_left": 0,
    "rotate_right": 0,
    "pitch_down": 0,
    "pitch_up": 0,
    "roll_left": 0,
    "roll_right": 0,
    "yaw_left": 0,
    "yaw_right": 0,
    "hover": 0,
    "land": 0,
    "takeoff": 0,
}

def reset_fn(env_name, session):
    image = session.reset(env_name)
    return image, session

def step_fn(act_key, steps, session):
    """执行手动步进，重复执行指定次数的动作，每步返回图像"""
    action = NOOP_ACTION.copy()
    if act_key != "null":
        action[act_key] = 1
    else:
        action = None
    
    # 执行指定次数的步进，每步都返回图像
    for i in range(steps):
        image = session.step(action)
        yield image, session

def loop_step_fn(steps, session):
    """调用 agent model 执行步进，如果 agent 不存在则提示错误"""
    # 检查 agent 是否存在
    if session.agent is None:
        status = "错误: Agent 模型未加载，请先点击 'Reset Environment' 按钮"
        yield session.current_image, session.num_steps, status, session
        return
    
    # 使用 agent 执行步进
    for i in range(steps):
        # agent 会在 session.step() 内部被调用（当 action 为 None 时）
        action = None  # None 表示使用 agent
        image = session.step(action)
        
        # 构建调试信息
        debug_info = []
        
        # 使用保存的转换调试信息（包含完整的转换过程）
        if hasattr(session, 'last_conversion_debug') and session.last_conversion_debug:
            debug_info.extend(session.last_conversion_debug)
        else:
            # 如果没有保存的调试信息，使用旧的格式（向后兼容）
            if session.last_env_action is not None:
                env_actions = []
                for key, value in session.last_env_action.items():
                    if isinstance(value, np.ndarray):
                        if np.any(value != 0):
                            if len(value) == 2:
                                env_actions.append(f"{key}=[{value[0]:.2f}, {value[1]:.2f}]")
                            else:
                                env_actions.append(f"{key}={value}")
                    elif value != 0:
                        env_actions.append(f"{key}={value}")
                if env_actions:
                    debug_info.append(f"🔹 Rocket Model动作 (Minecraft格式): {', '.join(env_actions)}")
                else:
                    debug_info.append("🔹 Rocket Model动作 (Minecraft格式): 无动作")
            else:
                debug_info.append("🔹 Rocket Model动作 (Minecraft格式): 未获取")
        
        # 输出 AirSim 中无人机实际执行的动作
        if session.last_airsim_action is not None:
            airsim_actions = []
            for key, value in session.last_airsim_action.items():
                if value != 0:
                    airsim_actions.append(key)
            if airsim_actions:
                debug_info.append(f"🚁 AirSim 实际执行动作: {', '.join(airsim_actions)}")
            else:
                debug_info.append("🚁 AirSim 实际执行动作: hover (悬停)")
        else:
            debug_info.append("🚁 AirSim 实际执行动作: 未获取")
        
        status = f"Running Agent `Drone Rocket` steps: {i+1}/{steps}\n" + "\n".join(debug_info)
        
        # 同时输出到终端
        print(f"\n{'='*60}")
        print(f"Step {i+1}/{steps} - Drone Rocket Agent")
        print(f"{'='*60}")
        for info in debug_info:
            print(info)
        print(f"{'='*60}\n")
        
        yield image, session.num_steps, status, session

def clear_memory_fn(session):
    image = session.current_image
    session.clear_agent_memory()
    return image, "0", session

def get_points_with_draw(image, label, session, evt: gr.SelectData):
    points = session.points
    point_label = session.points_label
    x, y = evt.index[0], evt.index[1]
    point_radius, point_color = 5, (0, 255, 0) if label == 'Add Points' else (255, 0, 0)
    points.append([x, y])
    point_label.append(1 if label == 'Add Points' else 0)
    # 如果image为None，使用session.current_image作为后备
    if image is None:
        image = session.current_image.copy()
    # 确保图像是正确的格式：numpy数组，uint8类型
    if isinstance(image, Image.Image):
        image = np.array(image)
    elif not isinstance(image, np.ndarray):
        image = np.array(image)
    # 确保数据类型是uint8
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    image = np.copy(image)
    cv2.circle(image, (x, y), point_radius, point_color, -1)
    return image, session

def clear_points_fn(session):
    session.clear_points()
    return session.current_image, session

def segment_fn(session):
    if len(session.points) == 0:
        return session.current_image, session
    session.segment()
    image = session.apply_mask()
    return image, session

def clear_segment_fn(session):
    session.clear_obj_mask()
    session.tracking_flag = False
    return session.current_image, False, session

def set_tracking_mode(tracking_flag, session):
    session.tracking_flag = tracking_flag
    return session

def set_segment_type(segment_type, session):
    session.segment_type = segment_type
    return session

def play_fn(session):
    image = session.step()
    return image, session

memory_length = gr.Textbox(value="0", interactive=False, show_label=False)

def make_video_fn(session, make_video, save_video, progress=gr.Progress()):
    images = session.image_history
    if len(images) == 0:
        return session, make_video, save_video
    filepath = "drone_rocket.mp4"
    h, w = images[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(filepath, fourcc, 20.0, (w, h))
    for image in progress.tqdm(images):
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        video.write(image)
    video.release()
    session.image_history = []
    return session, gr.Button("Make Video", visible=False), gr.DownloadButton("Download!", value=filepath, visible=True)

def save_video_fn(session, make_video, save_video):
    return session, gr.Button("Make Video", visible=True), gr.DownloadButton("Download!", visible=False)

def choose_sam_fn(sam_choice, session):
    session.sam_choice = sam_choice
    session.load_sam()
    return session

def molmo_fn(molmo_text, molmo_session, drone_session, display_image):
    image = drone_session.current_image.copy()
    points = molmo_session.gen_point(image=image, prompt=molmo_text)
    molmo_result = molmo_session.molmo_result
    # 如果display_image为None，使用drone_session.current_image作为后备
    if display_image is None:
        display_image = drone_session.current_image.copy()
    # 确保display_image是正确的格式：numpy数组，uint8类型
    if isinstance(display_image, Image.Image):
        display_image = np.array(display_image)
    elif not isinstance(display_image, np.ndarray):
        display_image = np.array(display_image)
    # 确保数据类型是uint8
    if display_image.dtype != np.uint8:
        display_image = display_image.astype(np.uint8)
    display_image = np.copy(display_image)
    for x, y in points:
        x, y = int(x), int(y)
        point_radius, point_color = 5, (0, 255, 0) 
        drone_session.points.append([x, y])
        drone_session.points_label.append(1)
        cv2.circle(display_image, (x, y), point_radius, point_color, -1)
    return molmo_result, display_image

def extract_points(data):
    pattern = r'x\d?="([-+]?\d*\.\d+|\d+)" y\d?="([-+]?\d*\.\d+|\d+)"'
    points = re.findall(pattern, data)
    points = [(float(x)/100*640, float(y)/100*360) for x, y in points]
    return points

def draw_gradio_components(args):

    with gr.Blocks() as demo:
        
        gr.Markdown(
            """
            # Welcome to Explore Drone Rocket in AirSim!!
            ## Please follow next steps to interact with the agent:
            1. Reset the environment by selecting an environment name.
            2. Select a SAM2 checkpoint to load.
            3. Use your mouse to add or remove points on the image. 
            4. Select the segment type you want to perform.
            5. Enable `tracking` mode if you want to track objects while stepping actions. 
            6. Click `New Segment` to segment the image based on the points you added. 
            7. Call the agent by clicking `Call Drone Rocket` to run the agent for a certain number of steps. 
            ## Hints:
            1. You can use the `Make Video` button to generate a video of the agent's actions.
            2. You can use the `Clear Memory` button to clear the Drone Rocket's memory. 
            3. You can use the `Clear Segment` button to clear SAM's memory. 
            4. You can use the `Manually Step` button to manually step the agent. 
            """
        )
        
        # Placeholder for environment list - TODO: Replace with AirSim environment configurations
        env_list = ["Default", "Urban", "Rural", "Indoor"] if not hasattr(args, 'env_list') else args.env_list
        name_file_mapping = {} if not hasattr(args, 'name_file_mapping') else args.name_file_mapping
        
        drone_session = gr.State(Session(
            model_path=args.model_path,
            sam_path=args.sam_path,
            name_file_mapping=name_file_mapping, 
        ))
        molmo_session = gr.State(Pointer(
            model_id=args.molmo_id, 
            model_url=args.molmo_url, 
        ))
        with gr.Row():
            
            with gr.Column(scale=2):
                # start_image = Image.open("start.png").resize((640, 360))
                start_image = np.zeros((360, 640, 3), dtype=np.uint8)
                
                with gr.Group():
                    display_image = gr.Image(
                        value=np.array(start_image), 
                        interactive=False, 
                        show_label=False, 
                        label="Real-time Environment Observation", 
                        streaming=True
                    )
                    display_status = gr.Textbox("Status Bar", interactive=False, show_label=False, lines=5, max_lines=10)
            
            with gr.Column(scale=1):
                
                sam_choice = gr.Radio(
                    choices=["large", "base", "small", "tiny"],
                    value="base",
                    label="Select SAM2 checkpoint",
                )
                sam_choice.select(fn=choose_sam_fn, inputs=[sam_choice, drone_session], outputs=[drone_session], show_progress=False)
                
                with gr.Group():
                    add_or_remove = gr.Radio(
                        choices=["Add Points", "Remove Areas"], 
                        value="Add Points", 
                        label="Use you mouse to add or remove points",
                    )
                    clear_points_btn = gr.Button("Clear Points")
                    clear_points_btn.click(clear_points_fn, inputs=[drone_session], outputs=[display_image, drone_session], show_progress=True)
                
                with gr.Group():
                    segment_type = gr.Radio(
                        choices=["Approach", "Interact", "Hunt", "Track", "Land", "Switch"],
                        value="Approach", 
                        label="What do you want with this segment?",
                    )
                    track_flag = gr.Checkbox(True, label="Enable tracking objects while steping actions")
                    track_flag.select(fn=set_tracking_mode, inputs=[track_flag, drone_session], outputs=[drone_session], show_progress=False)
                    with gr.Group(), gr.Row():
                        new_segment_btn = gr.Button("New Segment")
                        clear_segment_btn = gr.Button("Clear Segment")
                        new_segment_btn.click(segment_fn, inputs=[drone_session], outputs=[display_image, drone_session], show_progress=True)
                        clear_segment_btn.click(clear_segment_fn, inputs=[drone_session], outputs=[display_image, track_flag, drone_session], show_progress=True)

            display_image.select(get_points_with_draw, inputs=[display_image, add_or_remove, drone_session], outputs=[display_image, drone_session])
            segment_type.select(set_segment_type, inputs=[segment_type, drone_session], outputs=[drone_session], show_progress=False)

        with gr.Row():
            with gr.Group():
                env_name = gr.Dropdown(env_list, multiselect=False, min_width=200, show_label=False, label="Env Name")
                reset_btn = gr.Button("Reset Environment")
                reset_btn.click(fn=reset_fn, inputs=[env_name, drone_session], outputs=[display_image, drone_session], show_progress=True)

            with gr.Group():
                action_list = ["null"] + [x for x in NOOP_ACTION.keys()]
                # act_key = gr.Textbox("null", label="Action", show_label=False, min_width=200)
                act_key = gr.Dropdown(action_list, value="null", multiselect=False, min_width=200, show_label=False, label="Action")
                manual_steps = gr.Slider(1, 100, 15, 1, label="Manual Steps", show_label=False)
                step_btn = gr.Button("Manually Step")
                step_btn.click(fn=step_fn, inputs=[act_key, manual_steps, drone_session], outputs=[display_image, drone_session], show_progress=False)

            with gr.Group():
                steps = gr.Slider(1, 600, 30, 1, label="Steps", show_label=False)
                play_btn = gr.Button("Call Drone Rocket")
                play_btn.click(fn=loop_step_fn, inputs=[steps, drone_session], outputs=[display_image, memory_length, display_status, drone_session], show_progress=False)

            with gr.Group():
                # memory_length = gr.Textbox(value="0", interactive=True)
                memory_length.render()
                clear_states_btn = gr.Button("Clear Memory")
                clear_states_btn.click(fn=clear_memory_fn, inputs=drone_session, outputs=[display_image, memory_length, drone_session], show_progress=False)
            
            make_video_btn = gr.Button("Make Video")
            save_video_btn = gr.DownloadButton("Download!!", visible=False)
            make_video_btn.click(make_video_fn, inputs=[drone_session, make_video_btn, save_video_btn], outputs=[drone_session, make_video_btn, save_video_btn], show_progress=False)
            save_video_btn.click(save_video_fn, inputs=[drone_session, make_video_btn, save_video_btn], outputs=[drone_session, make_video_btn, save_video_btn], show_progress=False)
        with gr.Row():
            with gr.Group():
                molmo_text = gr.Textbox("pinpoint the", label="Molmo Text", show_label=True, min_width=200)
                molmo_btn = gr.Button("Generate")
                output_text = gr.Textbox("", label="Molmo Output", show_label=False, min_width=200)
                molmo_btn.click(molmo_fn, inputs=[molmo_text, molmo_session, drone_session, display_image],outputs=[output_text, display_image],show_progress=False)

        demo.queue()
        demo.launch(share=False,server_port=args.port)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--model-path", type=str, default="CraftJarvis/MineStudio_ROCKET-1.12w_EMA")
    parser.add_argument("--sam-path", type=str, default="/home/mark/MSSN_local/minestudio_my/minestudio/utils/realtime_sam/checkpoints", help="SAM checkpoint path")
    parser.add_argument("--molmo-id", type=str, default="molmo-72b-0924")
    parser.add_argument("--molmo-url", type=str, default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    
    draw_gradio_components(args)

if __name__ == "__main__":
    main()

