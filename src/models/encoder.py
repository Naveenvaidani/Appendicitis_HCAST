import torch
import torch.nn as nn
import timm


class ChannelAttentionFusion(nn.Module):
    """Squeeze-and-Excitation channel-attention fusion projecting concatenated backbone features to out_dim."""

    def __init__(self, in_dim: int, out_dim: int = 1024, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.Linear(in_dim, in_dim // reduction),
            nn.GELU(),
            nn.Linear(in_dim // reduction, in_dim),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.se(x)
        return self.proj(x * weights)


class DualBranchEncoder(nn.Module):
    """
    Stage 2: 2.5D Dual-Branch Medical Encoder (Swin-Tiny + ConvNeXt-Tiny)
    adapted for 4-channel or 12-channel 2.5D CT inputs, outputting [B, D, 1024].
    """

    def __init__(
        self,
        in_chans: int = 12,
        out_dim: int = 1024,
        pretrained: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224.ms_in22k",
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,
        )
        self.convnext = timm.create_model(
            "convnext_tiny.fb_in22k_ft_in1k",
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,
        )
        if grad_checkpointing:
            self.enable_gradient_checkpointing()

        fused_dim = self.swin.num_features + self.convnext.num_features  # 768 + 768 = 1536
        self.fusion = ChannelAttentionFusion(in_dim=fused_dim, out_dim=out_dim)

    def enable_gradient_checkpointing(self):
        if hasattr(self.swin, "set_grad_checkpointing"):
            self.swin.set_grad_checkpointing(True)
        if hasattr(self.convnext, "set_grad_checkpointing"):
            self.convnext.set_grad_checkpointing(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, C, H, W)
        B, D, C, H, W = x.shape
        x_flat = x.view(B * D, C, H, W)
        f_swin = self.swin(x_flat)
        f_conv = self.convnext(x_flat)
        f_cat = torch.cat([f_swin, f_conv], dim=-1)  # (B*D, 1536)
        fused = self.fusion(f_cat)                    # (B*D, 1024)
        return fused.view(B, D, -1)                   # (B, D, 1024)
