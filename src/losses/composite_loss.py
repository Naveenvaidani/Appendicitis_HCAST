import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        pt = torch.exp(-bce)
        loss = self.alpha * ((1 - pt) ** self.gamma) * bce
        return loss.mean()


class CenterLoss(nn.Module):
    """Learns class-wise embedding centers to tighten intra-class exam representations."""

    def __init__(self, num_classes: int = 2, feat_dim: int = 512):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.01)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels_long = labels.long().clamp(0, self.centers.size(0) - 1)
        batch_centers = self.centers[labels_long]
        return F.mse_loss(features, batch_centers)


class CoherenceLoss(nn.Module):
    """Encourages Z-axis tubular continuity by penalizing abrupt jumps in slice attention weights."""

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        if attn_weights.size(1) < 2:
            return attn_weights.new_tensor(0.0)
        diffs = attn_weights[:, 1:] - attn_weights[:, :-1]
        return torch.mean(diffs ** 2)


class HCASTCompositeLoss(nn.Module):
    """Combines L1 Focal, L2 Hierarchical Focal, Slice BCE, Center Loss, Coherence Loss, and Concept BCE."""

    def __init__(
        self,
        w_l1: float = 1.0,
        w_l2: float = 1.0,
        w_slice: float = 0.5,
        w_center: float = 0.2,
        w_coherence: float = 0.1,
        w_concept: float = 0.3,
        feat_dim: int = 512,
    ):
        super().__init__()
        self.focal_l1 = BinaryFocalLoss(alpha=0.75, gamma=2.0)
        self.focal_l2 = BinaryFocalLoss(alpha=0.80, gamma=2.0)
        self.center_loss = CenterLoss(num_classes=2, feat_dim=feat_dim)
        self.coherence_loss = CoherenceLoss()
        self.w_l1 = w_l1
        self.w_l2 = w_l2
        self.w_slice = w_slice
        self.w_center = w_center
        self.w_coherence = w_coherence
        self.w_concept = w_concept

    def forward(self, outputs: dict, targets: dict) -> torch.Tensor:
        loss = self.w_l1 * self.focal_l1(outputs["l1_logit"], targets["l1"])

        if self.w_center > 0 and "exam_emb" in outputs:
            loss = loss + self.w_center * self.center_loss(outputs["exam_emb"], targets["l1"])

        if self.w_coherence > 0 and "attn_weights" in outputs:
            loss = loss + self.w_coherence * self.coherence_loss(outputs["attn_weights"])

        if self.w_l2 > 0 and "l2" in targets and targets["l1"].sum() > 0:
            pos_mask = targets["l1"] > 0.5
            loss = loss + self.w_l2 * self.focal_l2(
                outputs["l2_logit"][pos_mask], targets["l2"][pos_mask]
            )

        if self.w_slice > 0 and "slice_labels" in targets:
            loss = loss + self.w_slice * F.binary_cross_entropy_with_logits(
                outputs["slice_logits"], targets["slice_labels"].float()
            )

        if self.w_concept > 0 and "concepts" in targets:
            loss = loss + self.w_concept * F.binary_cross_entropy_with_logits(
                outputs["concept_logits"], targets["concepts"].float()
            )

        return loss
