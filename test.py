import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import numpy as np
import os
import PIL.Image as Image
from torch.utils.data import Dataset

from stage1 import Stage1
from stage2 import Stage2, dice_coefficient
from dataset import Stage2TestDataset

def evaluate_segmentation(preds, targets, threshold=0.5, eps=1e-7):

    if preds.ndim == 4:
        preds = preds.squeeze(1)
    if targets.ndim == 4:
        targets = targets.squeeze(1)

    preds_bin = (preds > threshold).float()

    intersection = (preds_bin * targets).sum(dim=(1, 2))
    union = (preds_bin + targets).clamp(0, 1).sum(dim=(1, 2))
    preds_sum = preds_bin.sum(dim=(1, 2))
    targets_sum = targets.sum(dim=(1, 2))

    dice = (2 * intersection + eps) / (preds_sum + targets_sum + eps)

    iou = (intersection + eps) / (union + eps)

    precision = (intersection + eps) / (preds_sum + eps)
    recall = (intersection + eps) / (targets_sum + eps)

    f1 = (2 * precision * recall + eps) / (precision + recall + eps)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
        "f1": f1.mean().item(),
    }




class Stage2seg2dDataset(Dataset):
    def __init__(self, root, transform=None, num_points=3):

        self.img_dir = os.path.join(root, "test_images")
        self.mask_dir = os.path.join(root, "test_masks")

        images = sorted(os.listdir(self.img_dir))
        masks = sorted(os.listdir(self.mask_dir))

        img_stems = {os.path.splitext(f)[0]: f for f in images}
        mask_stems = {os.path.splitext(f)[0]: f for f in masks}

        common_stems = sorted(set(img_stems.keys()) & set(mask_stems.keys()))

        self.images = [img_stems[s] for s in common_stems]
        self.masks = [mask_stems[s] for s in common_stems]

        self.transform = transform
        self.num_points = num_points

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            mask = (mask > 0.5).float()

        mask_np = mask.squeeze().cpu().numpy()
        y_indices, x_indices = np.where(mask_np > 0)

        if len(y_indices) == 0:
            point_coords = torch.empty((0, 2), dtype=torch.float32)
            point_labels = torch.empty(0, dtype=torch.int64)
        else:
            num_points = min(self.num_points, len(y_indices))
            random_indices = np.random.choice(len(y_indices), size=num_points, replace=False)

            coords_np = np.stack(
                [x_indices[random_indices], y_indices[random_indices]], axis=1
            ).astype(np.float32)
            point_coords = torch.from_numpy(coords_np).float()
            point_labels = torch.ones(num_points, dtype=torch.int64)

        return image, mask, point_coords, point_labels
def test_model(model, test_loader, device="cuda"):
    model.to(device)
    model.eval()

    all_metrics = {k: [] for k in ["dice", "iou", "precision", "recall", "f1"]}

    with torch.no_grad():
        for imgs, masks, point_coords, point_labels in tqdm(test_loader, desc="Testing"):
            imgs, masks = imgs.to(device), masks.to(device)
            point_coords, point_labels = point_coords.to(device), point_labels.to(device)

            preds, _ = model(imgs, point_coords, point_labels)
            preds_up = F.interpolate(preds, size=masks.shape[-2:], mode="bilinear", align_corners=False)

            metrics = evaluate_segmentation(preds_up, masks)

            for k, v in metrics.items():
                all_metrics[k].append(v)

    mean_metrics = {k: np.mean(v) for k, v in all_metrics.items()}

    print("==== Test Results ====")
    for k, v in mean_metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")

    return mean_metrics


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
    ])

    # 适配训练时层数
    stage1_model = Stage1(num_layers=6) 
    model = Stage2(stage1_model) 

    model.stage1.sam_image_encoder.requires_grad_(False)
    model.prompt_encoder.requires_grad_(False)

    # 加载 Stage2 训练好的权重 
    checkpoint_path = "./checkpoints/seg2d/transformer_8/3points/stage2_fold3_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.stage1.qformer.load_state_dict(checkpoint["qformer"])
    model.fusion_conv.load_state_dict(checkpoint["fusion_conv"])
    model.mask_decoder.load_state_dict(checkpoint["mask_decoder"])
    print(f" Loaded Stage2 weights from {checkpoint_path}")

    N_RUNS = 5
    all_runs = {k: [] for k in ["dice", "iou", "precision", "recall", "f1"]}

    for run in range(1, N_RUNS + 1):
        print(f"\n===== Run {run}/{N_RUNS} =====")

        root = "./data/seg2d/val"

        if "seg2d" in root:
            dataset = Stage2seg2dDataset(root, transform=transform, num_points=3)
        else:
            dataset = Stage2TestDataset(root, transform=transform, num_points=3)
        test_loader = DataLoader(dataset, batch_size=1, shuffle=False)
        metrics = test_model(model, test_loader, device)
        for k, v in metrics.items():
            all_runs[k].append(v)

        print("Run Results:")
        for k, v in metrics.items():
            print(f"  {k.capitalize()}: {v:.4f}")

    print("\n===== Average over 5 runs =====")
    avg_metrics = {k: np.mean(v) for k, v in all_runs.items()}
    for k, v in avg_metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
