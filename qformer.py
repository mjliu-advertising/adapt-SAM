import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        # 确保输入维度可以被头数整除
        if dim % num_heads != 0:
            raise ValueError(f"The embedding dimension `dim` ({dim}) must be divisible by `num_heads` ({num_heads}).")

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        attn_output, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_output 

        mlp_output = self.mlp(self.norm2(x))
        x = x + mlp_output 
        
        return x


class QFormerForPixelDistill(nn.Module):
    def __init__(
        self,
        in_channels=256,   # SAM/MedSAM encoder 输出通道数
        embed_dim=256,     # Transformer 内部处理的特征维度
        num_layers=4,      # Transformer Block 堆叠的层数，已测试层数4
        num_heads=8,
        dropout=0.1,
        fusion_strength=0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.proj_in = nn.Conv2d(in_channels, embed_dim, kernel_size=1, stride=1, padding=0)
        
        '''
        修改了这里
        '''
        self.proj_pe = nn.Conv2d(in_channels, embed_dim, kernel_size=1, stride=1, padding=0)

        self.layers = nn.ModuleList([
            SelfAttentionBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.proj_out = nn.Conv2d(embed_dim, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, img_feat, img_feat_pe=None):
        B, C, Hf, Wf = img_feat.shape

        x = self.proj_in(img_feat)  # (B, D, Hf, Wf)

        if img_feat_pe is not None:
            # if img_feat_pe.shape[1] != self.embed_dim:
            #     # 如果通道数不一致，先用 1x1 Conv 投射到 embed_dim
            #     self.proj_pe = nn.Conv2d(img_feat_pe.shape[1], self.embed_dim, 1).to(img_feat_pe.device)
            img_feat_pe = self.proj_pe(img_feat_pe)
            x = x + img_feat_pe

        x = x.flatten(2).transpose(1, 2)  # (B, N, D)

        for layer in self.layers:
            x = layer(x)
        x = x.transpose(1, 2).reshape(B, self.embed_dim, Hf, Wf)
        x = self.proj_out(x)  # (B, C, Hf, Wf)

        return x
