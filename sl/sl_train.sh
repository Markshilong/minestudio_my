#!/usr/bin/env bash

export MINESTUDIO_SAVE_DIR=/home/shilong/shilong_projects/MineStudio/output
export MINESTUDIO_DATABASE_DIR=/home/shilong/shilong_projects/MineStudio/output
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline

python -m minestudio.tutorials.offline.2_pretrain_rockets.main \
  --config-path /home/shilong/shilong_projects/MineStudio/minestudio/tutorials/offline/2_pretrain_rockets \
  --config-name rocket_config \
  devices=1 \
  batch_size=2 \
  num_workers=4 \
  ckpt_path=null