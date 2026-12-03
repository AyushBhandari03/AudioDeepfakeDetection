import torch
import torch.nn as nn
import torchaudio


class LogMelExtractor(nn.Module):
    def __init__(self, sample_rate=16000, n_mels=80):
        super().__init__()

        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
            power=2.0,
            center=True
        )

        self.to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power"
        )

    def forward(self, waveform):
        # waveform: [B, 64000]

        mel = self.mel_spectrogram(waveform)

        log_mel = self.to_db(mel)

        # Add channel dimension for ResNet
        log_mel = log_mel.unsqueeze(1)

        return log_mel