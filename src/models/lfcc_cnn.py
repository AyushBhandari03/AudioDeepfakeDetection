
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.lfcc_extractor import LFCCExtractor


class SeparableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1)):
        super().__init__()

        self.block = nn.Sequential(
            # Depthwise convolution
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False
            ),

            # Pointwise convolution
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)


class LFCCCNNEncoder(nn.Module):
    def __init__(self, output_dim=256, target_frames=199):
        super().__init__()

        self.target_frames = target_frames

        self.lfcc = LFCCExtractor(
            sample_rate=16000,
            n_lfcc=20
        )

        self.cnn = nn.Sequential(
            SeparableConvBlock(3, 32),
            SeparableConvBlock(32, 64, stride=(2, 2)),
            SeparableConvBlock(64, 128, stride=(2, 2)),
            SeparableConvBlock(128, 128, stride=(1, 2))
        )

        self.projection = nn.Sequential(
            nn.Linear(128, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def forward(self, waveform):
        # [B, 64000] -> [B, 3, 20, 401]
        x = self.lfcc(waveform)

        # Extract local cepstral patterns
        x = self.cnn(x)

        # Average over LFCC coefficient dimension
        # [B, 128, F, T] -> [B, 128, T]
        x = x.mean(dim=2)

        # Align temporal frames with WavLM
        x = F.interpolate(
            x,
            size=self.target_frames,
            mode="linear",
            align_corners=False
        )

        # [B, 128, 199] -> [B, 199, 128]
        x = x.transpose(1, 2)

        # [B, 199, 128] -> [B, 199, 256]
        return self.projection(x)
