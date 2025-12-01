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
            
            # Load agent model if model_path is provided
            if self.model_path and self.model_path != "":
                try:
                    print(f"加载Agent模型: {self.model_path}")
                    # TODO: Implement agent loading for drone
                    # For now, agent loading is placeholder
                    # if os.path.exists(self.model_path):
                    #     agent = load_drone_policy(self.model_path)
                    # else:
                    #     agent = DronePolicy.from_pretrained(self.model_path)
                    # self.agent = agent.to("cuda")
                    # self.agent.eval()
                    print("Agent模型加载功能待实现")
                except Exception as e:
                    print(f"Agent模型加载失败: {e}")
            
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
                    obj_id = torch.tensor(SEGMENT_MAPPING.get(self.segment_type, 0))
                    obj_mask = self.obj_mask if self.obj_mask is not None else np.zeros((224, 224), dtype=np.uint8)
                    obj_mask = obj_mask.astype(np.uint8)
                    if obj_mask.shape != (224, 224):
                        obj_mask = cv2.resize(obj_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
                    obj_mask = torch.tensor(obj_mask, dtype=torch.uint8)
                    
                    # Resize current image for agent observation
                    obs_image = cv2.resize(self.current_image, (224, 224), interpolation=cv2.INTER_CUBIC)
                    obs_image = torch.tensor(obs_image, dtype=torch.float32).permute(2, 0, 1) / 255.0
                    
                    obs = {
                        'image': obs_image,
                        'segment': {
                            'obj_id': obj_id,
                            'obj_mask': obj_mask,
                        }
                    }
                    action_to_execute, self.state = self.agent.get_action(obs, self.state, input_shape="*")
            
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
        # TODO: If agent model is loaded, reset its state here
        if hasattr(self, "agent"):
            # Reset agent state if agent exists
            if hasattr(self.agent, "initial_state"):
                self.state = self.agent.initial_state()
    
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
    if not hasattr(session, "agent") or session.agent is None:
        status = "model 不存在"
        yield session.current_image, session.num_steps, status, session
        return
    
    # 使用 agent 执行步进
    for i in range(steps):
        # agent 会在 session.step() 内部被调用（当 action 为 None 时）
        action = None  # None 表示使用 agent
        image = session.step(action)
        status = f"Running Agent `Drone Rocket` steps: {i+1}/{steps}. "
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
                    display_status = gr.Textbox("Status Bar", interactive=False, show_label=False)
            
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
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--sam-path", type=str, default="/home/mark/MSSN_local/minestudio_my/minestudio/utils/realtime_sam/checkpoints", help="SAM checkpoint path")
    parser.add_argument("--molmo-id", type=str, default="molmo-72b-0924")
    parser.add_argument("--molmo-url", type=str, default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    
    draw_gradio_components(args)

if __name__ == "__main__":
    main()

