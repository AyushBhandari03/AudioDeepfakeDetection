import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18

from src.models.log_mel_extractor import LogMelExtractor


class LogMelResNetEncoder(nn.Module):
    def __init__(self, output_dim=256, target_frames=199):
        super().__init__()

        self.target_frames = target_frames

        self.log_mel = LogMelExtractor(
            sample_rate=16000,
            n_mels=80
        )

        # no pretrained weights
        self.backbone = resnet18(weights=None)

        # 1 input channel instead of RGB
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()

        self.projection = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def forward(self, waveform):

        # [B, 64000] -> [B, 1, 80, 401]
        x = self.log_mel(waveform)

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        # [B, 512, F, T]

        x = x.mean(dim=2)

        # [B, 512, T]

        x = F.interpolate(
            x,
            size=self.target_frames,
            mode="linear",
            align_corners=False
        )

        # [B, 512, 199]

        x = x.transpose(1, 2)

        # [B, 199, 512]

        x = self.projection(x)

        return x