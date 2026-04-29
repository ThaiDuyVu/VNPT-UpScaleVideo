import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights


class PerceptualLoss(nn.Module):
    def __init__(self, device=None):
        super().__init__()

        # load VGG
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features

        self.vgg = vgg.eval()

        # FREEZE
        for param in self.vgg.parameters():
            param.requires_grad = False

        self.layers = [2, 7, 12, 21, 30]

        # 👉 FIX DEVICE HERE (QUAN TRỌNG)
        self.device = device if device is not None else torch.device("cpu")
        self.vgg = self.vgg.to(self.device)

    def forward(self, x, y):
        # đảm bảo input cùng device với VGG
        x = x.to(self.device)
        y = y.to(self.device)

        loss = 0.0
        fx, fy = x, y

        for i, layer in enumerate(self.vgg):
            fx = layer(fx)
            fy = layer(fy)

            if i in self.layers:
                loss += torch.mean((fx - fy) ** 2)

        return loss