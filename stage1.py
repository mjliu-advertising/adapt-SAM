import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
import os
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import gc
import random
import numpy as np

from qformer import QFormerForPixelDistill  # 导入 QFormer 模型

''' 修改为你的MedSAM地址 '''
sys.path.append("/mnt/sda3/wyx/MedSAM/MedSAM-main") 
from segment_anything.build_sam import sam_model_registry as medsam_registry
from sam.build_sam import sam_model_registry as sam_registry
from dataset import Stage1Dataset, Stage1seg2dDataset

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)

class PixelDistillLoss(nn.Module):
    def __init__(self, lambda_cos=0.1):
        super().__init__()
        self.mse_fn = nn.MSELoss()
        self.lambda_cos = lambda_cos

    def forward(self, aligned_feat_map, medsam_feat_map):
        mse_loss = self.mse_fn(aligned_feat_map, medsam_feat_map)

        B, C, H, W = aligned_feat_map.shape
        aligned_flat = aligned_feat_map.view(B, C, -1)   # B x C x N
        medsam_flat = medsam_feat_map.view(B, C, -1)     # B x C x N

        aligned_norm = F.normalize(aligned_flat, p=2, dim=1)
        medsam_norm = F.normalize(medsam_flat, p=2, dim=1)

        cos_sim = (aligned_norm * medsam_norm).sum(dim=1)  # B x N
        cos_loss = 1 - cos_sim.mean()

        total_loss = mse_loss + self.lambda_cos * cos_loss
        return total_loss

def train_stage1(model, train_loader, val_loader, num_epochs=10, lr=1e-4, device="cuda",
                 save_dir="./checkpoints", save_prefix="qformer_pixel"):
    os.makedirs(save_dir, exist_ok=True)

    model = model.to(device)
    optimizer = optim.AdamW(model.qformer.parameters(), lr=lr, weight_decay=1e-4)

    criterion = PixelDistillLoss()

    scaler = GradScaler(device)

    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False, disable=True)

        for imgs in train_pbar:
            imgs = imgs.to(device)
            optimizer.zero_grad()

            with autocast(device_type=device, dtype=torch.float16):
                sam_feat, medsam_feat, aligned_feat = model(imgs)
                loss = criterion(aligned_feat, medsam_feat)

            scaler.scale(loss).backward()
            # loss.backward()

            scaler.unscale_(optimizer)  
            torch.nn.utils.clip_grad_norm_(model.qformer.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
            # optimizer.step()

            total_train_loss += loss.item()
            train_pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False, disable=True)
        with torch.no_grad():
            with autocast(device_type='cuda', dtype=torch.float16):
                for imgs in val_pbar:
                    imgs = imgs.to(device)
                    sam_feat, medsam_feat, aligned_feat = model(imgs)
                    loss = criterion(aligned_feat, medsam_feat)
                    total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

        latest_path = os.path.join(save_dir, f"{save_prefix}_latest.pth")
        torch.save(model.qformer.state_dict(), latest_path)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            best_path = os.path.join(save_dir, f"{save_prefix}_best.pth")
            torch.save(model.qformer.state_dict(), best_path)
            print(f"  → New best weights saved. Val Loss: {best_val_loss:.6f}")
        
        torch.cuda.empty_cache()
        gc.collect()

    print("\nTraining finished.")
    print(f"Best model saved from epoch {best_epoch} with validation loss: {best_val_loss:.6f}")


class Stage1(nn.Module):
    def __init__(self,
                 num_layers,
                # sam预训练权重
                 sam_checkpoint="/mnt/sda3/wyx/BLIP_SAM/sam/checkpoints/sam_vit_b.pth",
                 sam_model_type="vit_b",
                # 修改MedSAM模型预训练权重，以适应当前数据集
                #  medsam_checkpoint="../MedSAM/MedSAM-main/checkpoints/MRI/medsam_fold2_best.pth",
                #  medsam_checkpoint="../MedSAM/MedSAM-main/checkpoints/Kvasir-SEG/medsam_fold2_best.pth",
                 medsam_checkpoint="../MedSAM/MedSAM-main/checkpoints/seg2d/medsam_fold3_best.pth",
                 medsam_model_type="vit_b"
                 ):
        super().__init__()

        sam_model = sam_registry[sam_model_type](checkpoint=sam_checkpoint)
        sam_model.eval()
        for param in sam_model.parameters():
            param.requires_grad = False
        self.sam_image_encoder = sam_model.image_encoder
        self.sam_prompt_encoder = sam_model.prompt_encoder

        medsam_model = medsam_registry[medsam_model_type](checkpoint=medsam_checkpoint)
        medsam_model.eval()
        for param in medsam_model.parameters():
            param.requires_grad = False
        self.medsam_image_encoder = medsam_model.image_encoder

        self.qformer = QFormerForPixelDistill(
            in_channels=256,
            embed_dim=256,
            num_layers=num_layers, 
            num_heads=8
        )

    def forward(self, img):
        with torch.no_grad():
            sam_feat = self.sam_image_encoder(img)          # (B, C, Hf, Wf)
            medsam_feat = self.medsam_image_encoder(img)    # (B, C, Hf, Wf)

        aligned_feat = self.qformer(sam_feat, self.sam_prompt_encoder.get_dense_pe())
        
        return sam_feat, medsam_feat, aligned_feat

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
    ])

    root = "./data/seg2d/train"
    if "seg2d" in root:
        dataset = Stage1seg2dDataset(root, transform=transform)
    else:
        dataset = Stage1Dataset(root, transform=transform)

    val_split = 0.1
    dataset_size = len(dataset)
    val_size = int(val_split * dataset_size)
    train_size = dataset_size - val_size
    
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Dataset split into: {len(train_dataset)} training samples and {len(val_dataset)} validation samples.")

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=4)

    for num_layers in [6]:
    # for num_layers in [1, 2, 6, 8, 10]:

        print(f"\n==== Running experiment with {num_layers} layers ====\n")
        model = Stage1(num_layers)

        trained_model = train_stage1(model, train_loader, val_loader, 
                                    num_epochs=100,
                                    lr=1e-4, 
                                    device="cuda",
                                    save_dir = f"./checkpoints/seg2d/transformer_{num_layers}", 
                                    save_prefix="qformer_pixel_distill")