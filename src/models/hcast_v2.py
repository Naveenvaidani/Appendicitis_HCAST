import torch
import torch.nn as nn

from src.models.encoder import DualBranchEncoder
from src.models.slice_attention import BiGRUSliceAttention
from src.models.concept_fusion import ClinicalConceptBottleneck, ClinicalCrossAttentionFusion


class HCASTv2(nn.Module):
    """
    Hierarchical Concept-Aware Slice-Attention & Topological Triage Network (Stages 2-6).
    Supports Phase 1 (AOCR 2024: CT only) and Phase 2 (Departmental: CT + 5 Concepts + ER Labs).
    """

    def __init__(
        self,
        in_chans: int = 12,
        encoder_dim: int = 1024,
        gru_hidden: int = 256,
        num_concepts: int = 5,
        num_clinical_labs: int = 5,
        pretrained: bool = True,
        use_clinical_fusion: bool = False,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.use_clinical_fusion = use_clinical_fusion
        embed_dim = gru_hidden * 2  # 512

        # Stage 2: 2.5D Dual-Branch Encoder -> [B, D, 1024]
        self.encoder = DualBranchEncoder(
            in_chans=in_chans,
            out_dim=encoder_dim,
            pretrained=pretrained,
            grad_checkpointing=grad_checkpointing,
        )

        # Stage 3: BiGRU + Gated Slice-Attention -> exam_emb [B, 512], seq_out [B, D, 512], alpha [B, D]
        self.slice_attn = BiGRUSliceAttention(input_dim=encoder_dim, gru_hidden=gru_hidden)

        # Stage 4A: Auxiliary Per-Slice Appendicitis Head (Active on AOCR 2024)
        self.slice_head = nn.Linear(embed_dim, 1)

        # Stage 4B: Clinical Concept Bottleneck (5 Radiological Signs)
        self.concept_head = ClinicalConceptBottleneck(embed_dim=embed_dim, num_concepts=num_concepts)

        # Stage 5: Clinical Cross-Attention Fusion (Visual + Concepts + ER Labs)
        self.clinical_fusion = ClinicalCrossAttentionFusion(
            embed_dim=embed_dim,
            num_concepts=num_concepts,
            num_clinical_labs=num_clinical_labs,
        )

        # Stage 6: Hierarchical Surgical Triage Heads
        # L1: Normal (0) vs. Appendicitis (1)
        self.l1_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, 1))
        # L2: Uncomplicated (0) vs. Complicated/Perforated (1)
        self.l2_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, 1))

    def enable_gradient_checkpointing(self):
        self.encoder.enable_gradient_checkpointing()

    def forward(self, x: torch.Tensor, clinical_labs: torch.Tensor | None = None) -> dict:
        """
        x: (B, D, 12, 224, 224)
        clinical_labs: (B, 5) -> [WBC, CRP, NLR, Age, Sex] (optional in Phase 1)
        """
        feat_seq = self.encoder(x)                                        # (B, D, 1024)
        exam_emb, seq_out, attn_weights = self.slice_attn(feat_seq)       # (B, 512), (B, D, 512), (B, D)

        slice_logits = self.slice_head(seq_out).squeeze(-1)               # (B, D)
        concept_logits = self.concept_head(exam_emb)                      # (B, 5)

        fused_emb = self.clinical_fusion(
            exam_emb,
            concept_logits,
            clinical_labs=clinical_labs,
            use_fusion=self.use_clinical_fusion,
        )

        l1_logit = self.l1_head(fused_emb).squeeze(-1)                    # (B,)
        l2_logit = self.l2_head(fused_emb).squeeze(-1)                    # (B,)

        return {
            "l1_logit": l1_logit,
            "l2_logit": l2_logit,
            "slice_logits": slice_logits,
            "concept_logits": concept_logits,
            "attn_weights": attn_weights,
            "exam_emb": exam_emb,
        }
