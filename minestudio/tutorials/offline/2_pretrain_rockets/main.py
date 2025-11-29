'''
Date: 2024-11-24 08:23:02
LastEditors: caishaofei-mus1 1744260356@qq.com
LastEditTime: 2025-01-15 17:07:37
FilePath: /MineStudio/minestudio/tutorials/offline/2_pretrain_rockets/main.py
'''
import hydra
import torch
import torch.nn as nn
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import LearningRateMonitor
from einops import rearrange
from typing import Dict, Any, Tuple

from minestudio.data import RawDataModule
from minestudio.data.minecraft.callbacks import ImageKernelCallback, ActionKernelCallback, SegmentationKernelCallback
from minestudio.offline import MineLightning
from minestudio.models import RocketPolicy
from minestudio.offline.utils import convert_to_normal
from minestudio.offline.mine_callbacks import BehaviorCloneCallback
from minestudio.offline.lightning_callbacks import SmartCheckpointCallback, SpeedMonitorCallback, EMA


# 调试：打印首个 batch 的结构后停止训练
class PrintFirstBatchCallback(L.Callback):
    def __init__(self, log_file: str = '/home/shilong/shilong_projects/MineStudio/sl/data_1_batch.log'):
        super().__init__()
        self._printed = False
        self.log_file = log_file

    def _write(self, f, msg: str = "", end: str = '\n'):
        """写入文件并确保刷新"""
        f.write(msg + end)
        f.flush()

    def _describe(self, obj, f, indent: int = 0, max_list_preview: int = 5):
        pad = '  ' * indent
        if hasattr(obj, 'shape') and hasattr(obj, 'dtype'):
            self._write(f, f"{pad}tensor, shape={tuple(obj.shape)}, dtype={obj.dtype}")
            # 直接使用 tensor 默认的打印方式
            try:
                self._write(f, f"{pad}  {obj}")
            except Exception as e:
                self._write(f, f"{pad}  tensor=<unable to print: {e}>")
            return
        if isinstance(obj, dict):
            self._write(f, f"{pad}dict {{")
            for k in sorted(obj.keys()):
                self._write(f, f"{pad}  {k}:")
                try:
                    self._describe(obj[k], f, indent + 2, max_list_preview)
                except Exception as e:
                    self._write(f, f"{pad}    <unprintable: {e}>")
            self._write(f, f"{pad}}}")
            return
        if isinstance(obj, (list, tuple)):
            length = len(obj)
            self._write(f, f"{pad}{type(obj).__name__}(len={length})")
            preview = obj[:max_list_preview]
            for i, v in enumerate(preview):
                try:
                    if isinstance(v, str):
                        # 字符串直接在同一行打印
                        self._write(f, f"{pad}  [{i}]: '{v}'")
                    else:
                        # 非字符串，先打印索引，再递归打印内容
                        self._write(f, f"{pad}  [{i}]:")
                        self._describe(v, f, indent + 1, max_list_preview)
                except Exception as e:
                    self._write(f, f"{pad}  [{i}]: <unprintable: {e}>")
            if length > max_list_preview:
                self._write(f, f"{pad}  ... ({length - max_list_preview} more)")
            return
        if isinstance(obj, str):
            self._write(f, f"{pad}'{obj}'")
            return
        self._write(f, f"{pad}type={type(obj)}, value={obj}")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._printed:
            return
        try:
            import os
            os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
            
            with open(self.log_file, 'w', encoding='utf-8') as f:
                self._write(f, "=" * 80)
                self._write(f, "First Train Batch - Full Data Example")
                self._write(f, "=" * 80)
                self._write(f, "")
                
                if isinstance(batch, dict):
                    for key in sorted(batch.keys()):
                        self._write(f, f"\n{'=' * 80}")
                        self._write(f, f"Key: {key}")
                        self._write(f, f"{'=' * 80}")
                        self._describe(batch[key], f, indent=0)
                        self._write(f, "")
                else:
                    self._write(f, f"batch type: {type(batch)}")
                
                self._write(f, "")
                self._write(f, "=" * 80)
                self._write(f, "End of First Batch Data")
                self._write(f, "=" * 80)
            
            print(f"\n✓ First batch data has been saved to: {self.log_file}\n")
        except Exception as e:
            print(f"\n✗ Error writing to log file: {e}\n")
            import traceback
            traceback.print_exc()
        finally:
            self._printed = True

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # 打印完首个 batch 后立即请求停止训练
        if self._printed and batch_idx == 0:
            trainer.should_stop = True

# logger = WandbLogger(project="minestudio")
logger = None
@hydra.main(config_path='.', config_name='rocket_config')
def main(args):

    rocket_policy = RocketPolicy(
        backbone=args.model.backbone,
        hiddim=args.model.hiddim,
        num_heads=args.model.num_heads,
        num_layers=args.model.num_layers,
        timesteps=args.model.timesteps,
        mem_len=args.model.mem_len
    )

    mine_lightning = MineLightning(
        mine_policy=rocket_policy, 
        log_freq=20,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        callbacks=[
            BehaviorCloneCallback(weight=args.objective_weight),
        ], 
        hyperparameters=convert_to_normal(args),
    )

    mine_data = RawDataModule(
        data_params=dict(
            dataset_dirs=args.dataset_dirs,
            modal_kernel_callbacks=[
                ImageKernelCallback(
                    frame_width=224, 
                    frame_height=224, 
                    enable_video_aug=False
                ),
                ActionKernelCallback(),
                SegmentationKernelCallback(
                    frame_width=224,
                    frame_height=224,
                )
            ],
            win_len=128,
            split_ratio=args.split_ratio, 
            shuffle_episodes=args.shuffle_episodes,
        ),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        episode_continuous_batch=args.episode_continuous_batch,
    )

    callbacks=[
        PrintFirstBatchCallback(),
        LearningRateMonitor(logging_interval='step'), 
        SpeedMonitorCallback(),
        SmartCheckpointCallback(
            dirpath='./weights', filename='weight-{epoch}-{step}', save_top_k=-1, 
            every_n_train_steps=args.save_freq, save_weights_only=True,
        ), 
        SmartCheckpointCallback(
            dirpath='./checkpoints', filename='ckpt-{epoch}-{step}', save_top_k=1, 
            every_n_train_steps=args.save_freq+1, save_weights_only=False,
        ), 
        EMA(
            decay=args.ema.decay, 
            validate_original_weights=args.ema.validate_original_weights, 
            every_n_steps=args.ema.every_n_steps, 
            cpu_offload=args.ema.cpu_offload, 
        )
    ]

    L.Trainer(
        logger=logger, 
        devices=args.devices, 
        precision='bf16', 
        strategy='ddp_find_unused_parameters_true', 
        use_distributed_sampler=not args.episode_continuous_batch,
        callbacks=callbacks, 
        gradient_clip_val=1.0, 
    ).fit(
        model=mine_lightning, 
        datamodule=mine_data, 
        ckpt_path=args.ckpt_path,
    )

if __name__ == '__main__':
    main()