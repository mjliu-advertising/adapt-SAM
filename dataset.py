import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torch

class Stage1Dataset(Dataset):
    def __init__(self, root, transform=None):
        """
        root: 数据集根目录，里面应该有 images/ 和 masks/
        transform: 对输入图像的预处理（如 ToTensor, Normalize）
        target_transform: 对 mask 的预处理（如 ToTensor）
        """
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")

        # 只保留两边都存在的文件
        self.images = sorted(os.listdir(self.img_dir))
        self.masks = sorted(os.listdir(self.mask_dir))
        self.images = [f for f in self.images if f in self.masks]

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])  # 名字相同

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # mask 是灰度图

        if self.transform:
            image = self.transform(image)

        return image
    
class Stage2Dataset(Dataset):
    def __init__(self, root, transform=None, num_points=3):
        """
        root: 数据集根目录，里面应该有 images/ 和 masks/
        transform: 对输入图像的预处理（如 ToTensor, Normalize）
        num_points: 为每个掩码生成的点提示数量
        """
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")

        # 只保留两边都存在的文件
        self.images = sorted(os.listdir(self.img_dir))
        self.masks = sorted(os.listdir(self.mask_dir))
        self.images = [f for f in self.images if f in self.masks]

        self.transform = transform
        self.num_points = num_points

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # --- 顺序调整：先进行 transform ---
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            mask = (mask > 0.5).float()  # 保证二值

        # --- 然后从 transform 后的 mask 中采样 ---
        # 将 PyTorch 张量转回 NumPy 以便使用 np.where
        # 注意：此时 mask 的 shape 是 [1, H, W]，需要 squeeze()
        mask_np = mask.squeeze().cpu().numpy()
        y_indices, x_indices = np.where(mask_np > 0)

        if len(y_indices) == 0:
            # 如果没有前景点，返回空的坐标张量
            point_coords = torch.empty((0, 2), dtype=torch.float32)
            point_labels = torch.empty(0, dtype=torch.int64)
        else:
            num_points = min(self.num_points, len(y_indices))
            random_indices = np.random.choice(len(y_indices), size=num_points, replace=False)
            
            # 直接从变换后的坐标中创建张量
            coords_np = np.stack([x_indices[random_indices], y_indices[random_indices]], axis=1).astype(np.float32)
            point_coords = torch.from_numpy(coords_np).float()
            point_labels = torch.ones(num_points, dtype=torch.int64)

        return image, mask, point_coords, point_labels

class Stage2TestDataset(Dataset):
    def __init__(self, root, transform=None, num_points=3):
        """
        root: 数据集根目录，里面应该有 images/ 和 masks/
        transform: 对输入图像的预处理（如 ToTensor, Normalize）
        num_points: 为每个掩码生成的点提示数量
        """
        self.img_dir = os.path.join(root, "test_images")
        self.mask_dir = os.path.join(root, "test_masks")

        # 只保留两边都存在的文件
        self.images = sorted(os.listdir(self.img_dir))
        self.masks = sorted(os.listdir(self.mask_dir))
        self.images = [f for f in self.images if f in self.masks]

        self.transform = transform
        self.num_points = num_points

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # --- 顺序调整：先进行 transform ---
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            mask = (mask > 0.5).float()  # 保证二值

        # --- 然后从 transform 后的 mask 中采样 ---
        # 将 PyTorch 张量转回 NumPy 以便使用 np.where
        # 注意：此时 mask 的 shape 是 [1, H, W]，需要 squeeze()
        mask_np = mask.squeeze().cpu().numpy()
        y_indices, x_indices = np.where(mask_np > 0)

        if len(y_indices) == 0:
            # 如果没有前景点，返回空的坐标张量
            point_coords = torch.empty((0, 2), dtype=torch.float32)
            point_labels = torch.empty(0, dtype=torch.int64)
        else:
            num_points = min(self.num_points, len(y_indices))
            random_indices = np.random.choice(len(y_indices), size=num_points, replace=False)
            
            # 直接从变换后的坐标中创建张量
            coords_np = np.stack([x_indices[random_indices], y_indices[random_indices]], axis=1).astype(np.float32)
            point_coords = torch.from_numpy(coords_np).float()
            point_labels = torch.ones(num_points, dtype=torch.int64)

        return image, mask, point_coords, point_labels


# seg2d
class Stage1seg2dDataset(Dataset):
    def __init__(self, root, transform=None):
        """
        root: 数据集根目录，里面应该有 images/ 和 masks/
        只返回 image
        """
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")

        images = sorted(os.listdir(self.img_dir))
        masks = sorted(os.listdir(self.mask_dir))

        # 去掉扩展名，找交集
        img_stems = {os.path.splitext(f)[0]: f for f in images}
        mask_stems = {os.path.splitext(f)[0]: f for f in masks}

        common_stems = sorted(set(img_stems.keys()) & set(mask_stems.keys()))
        self.images = [img_stems[s] for s in common_stems]
        # self.masks = [mask_stems[s] for s in common_stems]  # 不再需要

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image


class Stage2seg2dDataset(Dataset):
    def __init__(self, root, transform=None, num_points=3):
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")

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
            coords_np = np.stack([x_indices[random_indices], y_indices[random_indices]], axis=1).astype(np.float32)
            point_coords = torch.from_numpy(coords_np).float()
            point_labels = torch.ones(num_points, dtype=torch.int64)

        return image, mask, point_coords, point_labels
