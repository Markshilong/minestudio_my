import os
import torch
from omegaconf import OmegaConf

from minestudio.data import RawDataModule
from minestudio.data.minecraft.callbacks import ImageKernelCallback, ActionKernelCallback, SegmentationKernelCallback


def to_schema(batch):
    schema = {}
    if isinstance(batch, dict):
        for k, v in batch.items():
            try:
                if hasattr(v, 'shape') and hasattr(v, 'dtype'):
                    schema[k] = {
                        'type': 'tensor',
                        'shape': tuple(v.shape),
                        'dtype': str(v.dtype)
                    }
                elif isinstance(v, (list, tuple)) and len(v) > 0 and hasattr(v[0], 'shape'):
                    schema[k] = {
                        'type': 'sequence',
                        'len': len(v),
                        'elem_shape': tuple(v[0].shape)
                    }
                else:
                    schema[k] = {'type': str(type(v))}
            except Exception:
                schema[k] = {'type': 'unprintable'}
    else:
        schema['batch'] = {'type': str(type(batch))}
    return schema


def main():
    # 以当前目录加载配置
    cfg = OmegaConf.load(os.path.join(os.path.dirname(__file__), 'rocket_config.yaml'))

    mine_data = RawDataModule(
        data_params=dict(
            dataset_dirs=cfg.dataset_dirs,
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
            split_ratio=cfg.split_ratio,
            shuffle_episodes=cfg.shuffle_episodes,
        ),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        prefetch_factor=cfg.prefetch_factor,
        episode_continuous_batch=cfg.episode_continuous_batch,
    )

    mine_data.setup(stage='fit')
    loader = mine_data.train_dataloader()
    batch = next(iter(loader))

    print('===== First train batch schema =====')
    schema = to_schema(batch)
    for k in sorted(schema.keys()):
        print(f"{k}: {schema[k]}")
    print('====================================')


if __name__ == '__main__':
    main()


