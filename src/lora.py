import torch.nn as nn


class LoRA(nn.Module):
    """Small added weights beside a frozen layer."""
    def __init__(self, base, rank=16, drop=.1):
        super().__init__(); self.base = base.requires_grad_(False); self.a = nn.Linear(base.in_features, rank, bias=False); self.b = nn.Linear(rank, base.out_features, bias=False); self.drop = nn.Dropout(drop); nn.init.zeros_(self.b.weight)
    def forward(self, x): return self.base(x) + self.b(self.a(self.drop(x)))      # scale 16 / rank 16 = 1
