import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from datetime import datetime

def visualize_segmentation(img, mask_pred, gt_mask=None, points=None, save_path=None):
    """
    img: [C,H,W] tensor
    mask_pred: [1,H,W] tensor (logits)
    gt_mask: [1,H,W] tensor (optional, ground truth mask)
    points: (point_coords, point_labels), tensors of shape [1,N,2] and [1,N]
    """

    img_np = img.permute(1, 2, 0).cpu().numpy()
    mask_prob = torch.sigmoid(mask_pred).squeeze().detach().cpu().numpy()
    mask_bin = (mask_prob > 0.5).astype(np.float32)

    # 如果有GT mask
    if gt_mask is not None:
        gt_np = gt_mask.squeeze().cpu().numpy()
    else:
        gt_np = None

    # 绘图
    ncols = 3 if gt_np is not None else 2
    plt.figure(figsize=(15, 5))

    # (1) 原图 + 提示点
    plt.subplot(1, ncols, 1)
    plt.imshow(img_np)
    if points is not None:
        point_coords, point_labels = points
        point_coords = point_coords.squeeze(0).cpu().numpy()  # [N,2]
        point_labels = point_labels.squeeze(0).cpu().numpy()  # [N]

        # H, W = img_np.shape[:2]  # 图像高度、宽度
        # # 将 [0,1] 归一化坐标转换为像素坐标
        # point_coords[:, 0] = point_coords[:, 0] * W  # x
        # point_coords[:, 1] = point_coords[:, 1] * H  # y

        for (x, y), lbl in zip(point_coords, point_labels):
            if lbl == 1:  # 正样本点
                plt.plot(x, y, marker="*", color="lime", markersize=12)
            else:  # 负样本点
                plt.plot(x, y, marker="*", color="red", markersize=12)
    plt.title("Image + Prompts")
    plt.axis("off")

    # (2) 预测结果
    plt.subplot(1, ncols, 2)
    plt.imshow(img_np)
    plt.imshow(mask_bin, alpha=0.5, cmap="Reds")
    if points is not None:
        point_coords, point_labels = points
        point_coords = point_coords.squeeze(0).cpu().numpy()  # [N,2]
        point_labels = point_labels.squeeze(0).cpu().numpy()  # [N]

        # H, W = img_np.shape[:2]  # 图像高度、宽度
        # # 将 [0,1] 归一化坐标转换为像素坐标
        # point_coords[:, 0] = point_coords[:, 0] * W  # x
        # point_coords[:, 1] = point_coords[:, 1] * H  # y

        for (x, y), lbl in zip(point_coords, point_labels):
            if lbl == 1:  # 正样本点
                plt.plot(x, y, marker="*", color="lime", markersize=12)
            else:  # 负样本点
                plt.plot(x, y, marker="*", color="red", markersize=12)
    plt.title("Predicted Mask")
    plt.axis("off")

    # (3) GT mask
    if gt_np is not None:
        plt.subplot(1, ncols, 3)
        plt.imshow(img_np)
        plt.imshow(gt_np, alpha=0.5, cmap="Blues")
        plt.title("Ground Truth Mask")
        plt.axis("off")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # 获取当前时间戳
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 如果 save_path 是目录，则生成文件名
            if os.path.isdir(save_path):
                save_file = os.path.join(save_path, f"segmentation_result_{timestamp}.png")
            else:
                # 如果 save_path 是文件名，也在文件名前加上时间戳
                base, ext = os.path.splitext(save_path)
                save_file = f"{base}_{timestamp}{ext if ext else '.png'}"
            
            plt.savefig(save_file)
    plt.show()
    plt.close()
