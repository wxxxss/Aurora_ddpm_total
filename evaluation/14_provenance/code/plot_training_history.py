# 历史训练收敛与最佳验证轮次
# 方法　按轮次对比训练和验证损失，按批次绘制滑动平均及分段分布，标出验证损失最低的轮次。
# 图件　figures/training/loss_curves.png、figures/training/training_summary.png。旧图的具体生成版本未确认。
# 来源　git show 4f8b02cde98cf787d1536de1663ae7987af88ea2:train.py 第 151–196、307–369 行
# 两图与 Aurora_DDPM_final/ckpt/cond/ckptv2_unetv3/ 中的文件逐字节一致。仓库历史 train.py 的默认输出目录是 ckptv4_unetv1，只能确认它绘制同名图。
# 用法　调用 plot_training_history(epoch_train_losses, val_losses, train_losses, save_dir)。
# 前两项为逐轮损失，第三项为逐批损失，输出目录需为空或尚未创建。
# 从旧训练脚本提取，批次损失改为传参，移除模型初始化、训练和交互显示。
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_losses(train_losses_per_epoch, val_losses_per_epoch, save_path, train_losses):
    """绘制训练和验证损失曲线"""
    epochs = list(range(1, len(train_losses_per_epoch) + 1))
    
    plt.figure(figsize=(15, 5))
    
    # 子图1：训练和验证损失（每个epoch）
    plt.subplot(1, 3, 1)
    plt.plot(epochs, train_losses_per_epoch, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses_per_epoch, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：损失下降趋势（对数尺度）
    plt.subplot(1, 3, 2)
    plt.semilogy(epochs, train_losses_per_epoch, 'b-', label='Train Loss', linewidth=2)
    plt.semilogy(epochs, val_losses_per_epoch, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Loss Trends (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3：移动平均的训练损失（每个batch）
    plt.subplot(1, 3, 3)
    if len(train_losses) > 0:
        # 计算移动平均
        window_size = min(100, len(train_losses) // 10)
        if window_size > 1:
            moving_avg = np.convolve(train_losses, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size, len(train_losses)+1), moving_avg, 'g-', 
                    label=f'Moving Avg (window={window_size})', linewidth=2)
        plt.plot(range(1, len(train_losses)+1), train_losses, 'b-', alpha=0.3, label='Raw Loss')
        plt.xlabel('Batch')
        plt.ylabel('Loss')
        plt.title('Training Loss per Batch')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss plot saved to {save_path}")


def plot_training_history(epoch_train_losses, val_losses, train_losses, save_dir):
    epoch_train_losses, val_losses, train_losses = map(list, (epoch_train_losses, val_losses, train_losses))
    if not val_losses or len(epoch_train_losses) != len(val_losses):
        raise ValueError("训练与验证损失应为等长的非空序列")
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    if any(save_dir.iterdir()):
        raise FileExistsError("请使用空目录，避免覆盖已有图件")
    plot_losses(epoch_train_losses, val_losses, save_dir / "loss_curves.png", train_losses)
    # 绘制最终的训练摘要
    plt.figure(figsize=(15, 10))
    
    # 子图1：训练和验证损失对比
    plt.subplot(2, 2, 1)
    epochs = list(range(1, len(epoch_train_losses) + 1))
    plt.plot(epochs, epoch_train_losses, 'b-', label='Train Loss', linewidth=2, marker='o')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2, marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：损失对数图
    plt.subplot(2, 2, 2)
    plt.semilogy(epochs, epoch_train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.semilogy(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Loss Trends (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3：训练损失分布（箱线图）
    plt.subplot(2, 2, 3)
    if len(train_losses) > 0:
        # 将训练损失分成几段用于箱线图
        num_segments = min(10, len(epochs))
        segment_size = len(train_losses) // num_segments
        loss_segments = []
        segment_labels = []
        
        for i in range(num_segments):
            start_idx = i * segment_size
            end_idx = start_idx + segment_size if i < num_segments - 1 else len(train_losses)
            loss_segments.append(train_losses[start_idx:end_idx])
            segment_labels.append(f'Epoch {(i+1)*len(epochs)//num_segments}')
        
        plt.boxplot(loss_segments, labels=segment_labels)
        plt.xlabel('Training Progress')
        plt.ylabel('Loss')
        plt.title('Training Loss Distribution')
        plt.xticks(rotation=45)
    
    # 子图4：最佳验证损失标记
    plt.subplot(2, 2, 4)
    best_epoch = val_losses.index(min(val_losses)) + 1
    plt.plot(epochs, val_losses, 'r-', linewidth=2)
    plt.scatter(best_epoch, min(val_losses), color='green', s=200, 
               label=f'Best: {min(val_losses):.6f}', zorder=5)
    plt.axhline(y=min(val_losses), color='g', linestyle='--', alpha=0.5)
    plt.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title(f'Best Validation Loss (Epoch {best_epoch})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_summary.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练摘要图已保存到 {os.path.join(save_dir, 'training_summary.png')}")
