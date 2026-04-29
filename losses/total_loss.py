import torch
import torch.nn as nn

from losses.perceptual_loss import PerceptualLoss


class TotalLoss(nn.Module):

    def __init__(self, device=None):
        super().__init__()

        # ✅ SET DEVICE TRƯỚC
        self.device = device if device is not None else torch.device("cpu")

        # loss components
        self.l1 = nn.L1Loss()

        # perceptual loss (PASS DEVICE)
        self.perceptual = PerceptualLoss(device=self.device)

        # weights
        self.w_pixel = 1.0
        self.w_perc = 0.1
        self.w_temp = 0.5  # nếu bạn có temporal loss

    def forward(self, pred, gt):

        l_pixel = self.l1(pred, gt)
        l_perc = self.perceptual(pred, gt)

        # tổng loss
        loss = (
            self.w_pixel * l_pixel +
            self.w_perc * l_perc
        )

        logs = {
            "pixel": l_pixel.item(),
            "perceptual": l_perc.item(),
            "total": loss.item()
        }

        return loss, logs