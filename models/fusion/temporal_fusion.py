import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalFusion(nn.Module):
    """
    Attention-based temporal fusion
    """

    def __init__(self, channels=64, num_frames=5):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Conv2d(channels * num_frames, channels, 1),
            nn.ReLU(),
            nn.Conv2d(channels, num_frames, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, feat_list):
        """
        feat_list: list of [B, C, H, W]
        """

        stack = torch.cat(feat_list, dim=1)  # [B, C*T, H, W]

        weights = self.attention(stack)      # [B, T, H, W]

        fused = 0
        for i, f in enumerate(feat_list):
            w = weights[:, i:i+1]
            fused += f * w

        return fused