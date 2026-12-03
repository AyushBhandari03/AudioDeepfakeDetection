import torch
import torch.nn as nn
import torchaudio


class LFCCExtractor(nn.Module):
    def __init__(self, sample_rate=16000, n_lfcc=20):
        super().__init__()

        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=sample_rate,
            n_filter=128,
            n_lfcc=n_lfcc,
            speckwargs={
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "center": True,
                "power": 2.0
            }
        )

        self.delta = torchaudio.transforms.ComputeDeltas()

    def forward(self, waveform):
        # waveform: [B, 64000]

        lfcc = self.lfcc(waveform)

        # First-order temporal difference
        delta = self.delta(lfcc)

        # Second-order temporal difference
        delta_delta = self.delta(delta)

        # Stack into three channels for CNN input
        features = torch.stack(
            [lfcc, delta, delta_delta],
            dim=1
        )

        return features