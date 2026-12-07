import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedSliceAttention(nn.Module):
    """Assigns attention weights alpha_1...alpha_D across Z-axis slices to isolate the appendix."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.attn_V = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        # x: (B, D, E)
        weights = self.attn_w(self.attn_V(x) * self.attn_U(x))  # (B, D, 1)
        alpha = F.softmax(weights, dim=1)                       # (B, D, 1)
        context = torch.sum(alpha * x, dim=1)                   # (B, E)
        return context, alpha.squeeze(-1)                       # (B, E), (B, D)


class BiGRUSliceAttention(nn.Module):
    """
    Stage 3: Bidirectional GRU across Z-slices + Gated Slice-Attention pooling.
    Input:  (B, D, 1024)
    Output: exam_emb (B, 512), seq_out (B, D, 512), attn_weights (B, D)
    """

    def __init__(self, input_dim: int = 1024, gru_hidden: int = 256):
        super().__init__()
        self.bigru = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.slice_attention = GatedSliceAttention(embed_dim=gru_hidden * 2)

    def forward(self, x: torch.Tensor):
        seq_out, _ = self.bigru(x)                              # (B, D, 512)
        exam_emb, attn_weights = self.slice_attention(seq_out)  # (B, 512), (B, D)
        return exam_emb, seq_out, attn_weights
