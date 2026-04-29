import torch
import torch.nn as nn

class RRDBDecoder(nn.Module):

    def __init__(self, channels=64):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels, channels, 3, 1, 1)
        )

        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 16, 3, 1, 1),
            nn.PixelShuffle(4),
            nn.Conv2d(channels, 3, 3, 1, 1)
        )

    def forward(self, x):
        x = self.body(x)
        x = self.upsample(x)
        return x