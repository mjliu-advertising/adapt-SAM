import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from sklearn.model_selection import KFold
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import random
import numpy as np

from visualize_segmentation import visualize_segmentation
from stage1 import Stage1
from dataset import Stage2Dataset, Stage2seg2dDataset
from sam.build_sam import sam_model_registry as sam_registry


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)


def dice_coefficient(preds, targets, smooth=1e-6):
    preds = torch.sigmoid(preds)
    preds = (preds > 0.5).float()
    
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice

class Stage2(nn.Module):
    def __init__(self,
                 stage1_model: Stage1,
                 sam_checkpoint="./sam/checkpoints/sam_vit_b.pth",
                 sam_model_type="vit_b"):
        super().__init__()
        self.stage1 = stage1_model
        
        self.stage1.sam_image_encoder.requires_grad_(False)
        self.stage1.medsam_image_encoder.requires_grad_(False)
        self.stage1.qformer.requires_grad_(True)
        
        sam_model = sam_registry[sam_model_type](checkpoint=sam_checkpoint)
        sam_model.eval()
        self.prompt_encoder = sam_model.prompt_encoder
        self.mask_decoder = sam_model.mask_decoder
        self.prompt_encoder.requires_grad_(False)

        self.mask_decoder.requires_grad_(False)

        self.fusion_conv = nn.Conv2d(512, 256, kernel_size=1)

    def forward(self, img, point_coords=None, point_labels=None):

        with torch.no_grad():
            sam_feat = self.stage1.sam_image_encoder(img)
            sparse_emb, dense_emb = self.prompt_encoder(
                points=(point_coords, point_labels) if point_coords is not None else None,
                boxes=None, masks=None
            )

        aligned_feat = self.stage1.qformer(sam_feat)

        fused_feat = torch.cat([sam_feat, aligned_feat], dim=1) # (B, 512, H, W)
        fused_feat = self.fusion_conv(fused_feat)               # (B, 256, H, W)

        mask_pred, iou_pred = self.mask_decoder(
            image_embeddings=fused_feat,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False
        )

        return mask_pred, iou_pred

def train_fold(model, train_loader, val_loader, fold_idx, num_epochs=30, lr=1e-4, device="cuda"):
    model = model.to(device)
    optimizer = optim.AdamW(
        list(model.stage1.qformer.parameters()) + 
        list(model.fusion_conv.parameters()),
        list(model.mask_decoder.parameters()), # 可以选择解冻decoder，提高性能
        lr=lr, weight_decay=1e-4
    )
    criterion = nn.BCEWithLogitsLoss()

    scaler = GradScaler("cuda")
    
    best_val_dice = 0.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Fold {fold_idx} Epoch {epoch+1}/{num_epochs} [Train]", leave=False, disable=True)
        for imgs, masks, point_coords, point_labels in pbar:
            imgs, masks, point_coords, point_labels = imgs.to(device), masks.to(device), point_coords.to(device), point_labels.to(device)
            
            optimizer.zero_grad()

            # preds, _ = model(imgs, point_coords, point_labels)
            # preds_up = F.interpolate(preds, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            # loss = criterion(preds_up, masks)

            with autocast("cuda", dtype=torch.float16):
                preds, _ = model(imgs, point_coords, point_labels)
                preds_up = F.interpolate(preds, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(preds_up, masks)
            
            
            # loss.backward()
            # optimizer.step()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        model.eval()
        total_val_dice = 0.0
        with torch.no_grad():
            with autocast("cuda", dtype=torch.float16):
                for imgs, masks, point_coords, point_labels in val_loader:
                    imgs, masks, point_coords, point_labels = imgs.to(device), masks.to(device), point_coords.to(device), point_labels.to(device)
                    preds, _ = model(imgs, point_coords, point_labels)
                    preds_up = F.interpolate(preds, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                    total_val_dice += dice_coefficient(preds_up, masks).item()
        
        avg_val_dice = total_val_dice / len(val_loader)
        print(f"  Epoch [{epoch+1}/{num_epochs}] Train Loss: {total_loss/len(train_loader):.4f}, Val Dice: {avg_val_dice:.4f}")

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice

            # 权重保存路径
            torch.save({
                "qformer": model.stage1.qformer.state_dict(),
                "fusion_conv": model.fusion_conv.state_dict(),
                "mask_decoder": model.mask_decoder.state_dict()
            }, f"./checkpoints/seg2d/transformer_8/3points/stage2_fold{fold_idx}_best.pth")
            print(f"  → New best model saved with Val Dice: {best_val_dice:.4f}")

    print(f"Fold {fold_idx} training finished. Best validation Dice: {best_val_dice:.4f}")
    return model

# ================== 主训练流程 ==================
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
    ])

    root = "./data/seg2d/train"

    if "seg2d" in root:
        dataset = Stage2seg2dDataset(root, transform=transform, num_points=3)
    else:
        dataset = Stage2Dataset(root, transform=transform, num_points=3)
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    all_fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(dataset), 1):
        print(f"\n===== Fold {fold_idx} =====")

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=2, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_subset, batch_size=2, shuffle=False, num_workers=4)

        stage1_model = Stage1(num_layers=6) # 确保与第一阶段训练时的层数一致

        stage1_model.qformer.load_state_dict(torch.load("./checkpoints/seg2d/transformer_8/qformer_pixel_distill_best.pth"))
        
        model = Stage2(stage1_model)
        
        # 加载已有权重
        if(os.path.exists(f"./checkpoints/seg2d/transformer_8/3points/stage2_fold{fold_idx}_best.pth")):
            checkpoint = torch.load(f"./checkpoints/seg2d/transformer_8/3points/stage2_fold{fold_idx}_best.pth")
            model.stage1.qformer.load_state_dict(checkpoint["qformer"])
            model.fusion_conv.load_state_dict(checkpoint["fusion_conv"])
            model.mask_decoder.load_state_dict(checkpoint["mask_decoder"])
            print(f"Loaded existing weights for Fold {fold_idx}.")

        train_fold(model, train_loader, val_loader, fold_idx, num_epochs=30, lr=1e-5)

        print(f"--- Evaluating Fold {fold_idx} on validation set ---")

        if(os.path.exists(f"./checkpoints/seg2d/transformer_8/3points/stage2_fold{fold_idx}_best.pth")):
            checkpoint = torch.load(f"./checkpoints/seg2d/transformer_8/3points/stage2_fold{fold_idx}_best.pth")
            model.stage1.qformer.load_state_dict(checkpoint["qformer"])
            model.fusion_conv.load_state_dict(checkpoint["fusion_conv"])
            model.mask_decoder.load_state_dict(checkpoint["mask_decoder"])
            print(f"Loaded existing weights for Fold {fold_idx}.")
        model.to("cuda")
        model.eval()
        
        total_dice = 0
        with torch.no_grad():
            for imgs, masks, point_coords, point_labels in tqdm(val_loader, desc="Final Validation",disable=True):
                imgs, masks, point_coords, point_labels = imgs.to("cuda"), masks.to("cuda"), point_coords.to("cuda"), point_labels.to("cuda")
                preds, _ = model(imgs, point_coords, point_labels)
                preds_up = F.interpolate(preds, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                total_dice += dice_coefficient(preds_up, masks).item()
        
        avg_dice = total_dice / len(val_loader)
        all_fold_metrics.append(avg_dice)
        print(f"Fold {fold_idx} - Average Validation Dice: {avg_dice:.4f}")

        sample_img, sample_mask, point_coords, point_labels = val_subset[0]

        sample_img_tensor = sample_img.unsqueeze(0).to("cuda")
        sample_mask_tensor = sample_mask.unsqueeze(0).to("cuda")
        point_coords = point_coords.unsqueeze(0).to("cuda")
        point_labels = point_labels.unsqueeze(0).to("cuda")

        with torch.no_grad():
            preds, _ = model(sample_img_tensor, point_coords, point_labels)
            preds_up = F.interpolate(preds, size=sample_mask_tensor.shape[-2:], mode="bilinear", align_corners=False)
        visualize_segmentation(sample_img, 
                               preds_up[0], 
                               sample_mask, 
                               (point_coords, point_labels),
                               "./checkpoints/check_images/seg2d")

    print(f"\nK-Fold Cross-Validation finished.")
    print(f"Average Dice across all {kfold.n_splits} folds: {sum(all_fold_metrics)/len(all_fold_metrics):.4f}")