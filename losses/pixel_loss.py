import torch
import torch.nn as nn

class PixelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, pred, gt):
        return self.loss(pred, gt)