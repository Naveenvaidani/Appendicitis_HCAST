import torch
import torch.nn as nn

CONCEPT_NAMES = [
    "Outer Diameter > 6 mm",
    "Focal Wall Defect / Thickening",
    "Periappendiceal Fat Stranding",
    "Obstructing Appendicolith",
    "Extraluminal Air / Free Fluid",
]


class ClinicalConceptBottleneck(nn.Module):
    """Stage 4B: Explicit 5-concept radiological sign prediction head."""

    def __init__(self, embed_dim: int = 512, num_concepts: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_concepts),
        )

    def forward(self, exam_emb: torch.Tensor) -> torch.Tensor:
        return self.net(exam_emb)


class ClinicalCrossAttentionFusion(nn.Module):
    """
    Stage 5: Multi-head cross-attention fusing visual embedding + 5 predicted concepts
    + ER lab vector [WBC, CRP, NLR, Age, Sex]. Cleanly bypassed during Phase 1 (CT-only).
    """

    def __init__(self, embed_dim: int = 512, num_concepts: int = 5, num_clinical_labs: int = 5):
        super().__init__()
        self.lab_encoder = nn.Sequential(
            nn.Linear(num_clinical_labs + num_concepts, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, embed_dim),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)

    def forward(
        self,
        exam_emb: torch.Tensor,
        concept_logits: torch.Tensor,
        clinical_labs: torch.Tensor | None = None,
        use_fusion: bool = True,
    ) -> torch.Tensor:
        if not use_fusion or clinical_labs is None:
            return exam_emb

        concept_probs = torch.sigmoid(concept_logits)
        clinical_vec = torch.cat([clinical_labs, concept_probs], dim=-1)
        lab_emb = self.lab_encoder(clinical_vec).unsqueeze(1)  # (B, 1, 512)
        vis_q = exam_emb.unsqueeze(1)                          # (B, 1, 512)
        attn_out, _ = self.cross_attn(query=vis_q, key=lab_emb, value=lab_emb)
        return exam_emb + attn_out.squeeze(1)
