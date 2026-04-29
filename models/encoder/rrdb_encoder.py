import torch
import torch.nn as nn

class ResidualDenseBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1)

        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        out1 = self.relu(self.conv1(x))
        out2 = self.relu(self.conv2(out1))
        out3 = self.conv3(out2)
        return x + out3


class RRDBEncoder(nn.Module):
    """
    Feature extractor for each frame
    """

    def __init__(self, in_ch=3, channels=64, blocks=6):
        super().__init__()

        self.head = nn.Conv2d(in_ch, channels, 3, 1, 1)

        self.body = nn.Sequential(
            *[ResidualDenseBlock(channels) for _ in range(blocks)]
        )

    def forward(self, x):
        # x: [B, C, H, W]
        feat = self.head(x)
        feat = self.body(feat)
        return feat