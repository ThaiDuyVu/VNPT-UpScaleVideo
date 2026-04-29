import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def warp(self, frame, flow):
        """
        Simplified warp (placeholder)
        In real system → use grid_sample + optical flow
        """
        B, C, H, W = frame.shape

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H),
            torch.linspace(-1, 1, W),
            indexing="ij"
        )

        grid = torch.stack((grid_x, grid_y), 2).to(frame.device)
        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

        return F.grid_sample(frame, grid, align_corners=True)

    def forward(self, pred_t, pred_t1, flow=None):

        warped = self.warp(pred_t1, flow)

        return self.l1(pred_t, warped)