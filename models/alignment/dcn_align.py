import torch
import torch.nn as nn

class DCNAlign(nn.Module):
    """
    Simplified deformable alignment (prototype version)
    """

    def __init__(self, channels=64):
        super().__init__()

        self.offset_conv = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.align_conv = nn.Conv2d(channels, channels, 3, 1, 1)

        self.relu = nn.LeakyReLU(0.2)

    def forward(self, ref_feat, nbr_feat):
        """
        ref_feat: center frame feature
        nbr_feat: neighbor frame feature
        """

        concat = torch.cat([ref_feat, nbr_feat], dim=1)
        offset = self.relu(self.offset_conv(concat))

        aligned = nbr_feat + offset  # simplified DCN approximation
        out = self.align_conv(aligned)

        return out