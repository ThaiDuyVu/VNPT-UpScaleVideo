import torch
import torch.nn as nn

from models.encoder.rrdb_encoder import RRDBEncoder
from models.alignment.dcn_align import DCNAlign
from models.fusion.temporal_fusion import TemporalFusion
from models.reconstruction.rrdb_decoder import RRDBDecoder


class VideoSRModel(nn.Module):

    def __init__(self, num_frames=5, channels=64):
        super().__init__()

        self.encoder = RRDBEncoder(channels=channels)
        self.align = DCNAlign(channels=channels)
        self.fusion = TemporalFusion(channels=channels, num_frames=num_frames)
        self.decoder = RRDBDecoder(channels=channels)

        self.num_frames = num_frames

    def forward(self, x):
        """
        x: [B, T, C, H, W]
        """

        B, T, C, H, W = x.shape

        feats = []

        center_idx = T // 2
        ref = x[:, center_idx]

        ref_feat = self.encoder(ref)

        for t in range(T):
            feat = self.encoder(x[:, t])

            if t != center_idx:
                feat = self.align(ref_feat, feat)

            feats.append(feat)

        fused = self.fusion(feats)

        out = self.decoder(fused)

        return out