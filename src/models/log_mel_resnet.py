import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18

from src.models.log_mel_extractor import LogMelExtractor


class LogMelResNetEncoder(nn.Module):
    def __init__(self, output_dim=256, target_frames=199):
        super().__init__()

        self.target_frames = target_frames

        # Convert waveform to Log-Mel spectrogram
        self.log_mel = LogMelExtractor(
            sample_rate=16000,
            n_mels=80
        )

        # Initialize ResNet-18 without ImageNet weights
        self.backbone = resnet18(weights=None)

        # Change input from RGB (3 channels) to audio (1 channel)
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Remove image classification layers
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()

        # Project 512-channel ResNet features to 256 dimensions
        self.projection = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def forward(self, waveform):

        # Step 1: Log-Mel spectrogram
        # [B, 64000] -> [B, 1, 80, 401]
        x = self.log_mel(waveform)

        # Step 2: ResNet convolutional backbone
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        # Shape: [B, 512, F, T]

        # Step 3: Average across frequency bins
        x = x.mean(dim=2)

        # Shape: [B, 512, T]

        # Step 4: Align temporal length with WavLM
        x = F.interpolate(
            x,
            size=self.target_frames,
            mode="linear",
            align_corners=False
        )

        # Shape: [B, 512, 199]

        # Step 5: Move features to the last dimension
        x = x.transpose(1, 2)

        # Shape: [B, 199, 512]

        # Step 6: Project to 256 dimensions
        x = self.projection(x)

        return x