#!/bin/bash
# =============================================
# Script: train_medsam.sh
# Purpose: Run MedSAM 5-fold training in background
# Logs output to train.log
# =============================================


# 创建保存日志的目录（可选）
mkdir -p ./logs

# 后台运行训练脚本，并将日志保存到 logs/train.log
# nohup python -u stage1.py > ./logs/train_stage1.log 2>&1 &

# 后台运行训练脚本，并将日志保存到 logs/train.log
# noLR 没有使用学习率衰减，nochange 没有改变QFormer结构
nohup python -u stage2.py > ./logs/MRI/transformer8/stage2.log 2>&1 &

# 输出提示信息
echo "Training started in background."
