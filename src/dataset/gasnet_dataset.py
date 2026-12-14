
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from torch.utils.data import Dataset


class GASNetDataset(Dataset):

    def __init__(
        self,
        metadata_path,
        audio_dir,
        sample_rate=16000,
        duration=4.0,
        random_crop=False
    ):
        self.metadata = pd.read_csv(metadata_path)
        self.audio_dir = Path(audio_dir)

        self.sample_rate = sample_rate
        self.target_length = int(sample_rate * duration)
        self.random_crop = random_crop

        required = {
            "audio_id",
            "binary_label",
            "generator_label"
        }

        missing = required - set(self.metadata.columns)

        if missing:
            raise ValueError(
                f"Missing metadata columns: {missing}"
            )

        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive")

        if self.target_length <= 0:
            raise ValueError("Duration must be positive")

        if self.metadata[
            ["audio_id", "binary_label", "generator_label"]
        ].isna().any().any():
            raise ValueError(
                "Metadata contains missing values"
            )

        self.metadata["binary_label"] = (
            self.metadata["binary_label"].astype(int)
        )

        self.metadata["generator_label"] = (
            self.metadata["generator_label"].astype(int)
        )

        if not self.metadata["binary_label"].isin([0, 1]).all():
            raise ValueError(
                "Binary labels must be 0 or 1"
            )

        # real = generator 0, spoof = generator > 0
        valid_labels = (
            (
                (self.metadata["binary_label"] == 0)
                & (self.metadata["generator_label"] == 0)
            )
            |
            (
                (self.metadata["binary_label"] == 1)
                & (self.metadata["generator_label"] > 0)
            )
        )

        if not valid_labels.all():
            raise ValueError(
                "Inconsistent binary and generator labels"
            )

    def __len__(self):
        return len(self.metadata)

    def fix_audio_length(self, waveform):
        length = waveform.shape[-1]

        # pad if short
        if length < self.target_length:
            padding = self.target_length - length

            waveform = F.pad(
                waveform,
                (0, padding)
            )

        # crop if long
        elif length > self.target_length:

            if self.random_crop:
                start = torch.randint(
                    low=0,
                    high=length - self.target_length + 1,
                    size=(1,)
                ).item()
            else:
                start = 0

            waveform = waveform[
                start:start + self.target_length
            ]

        return waveform

    def __getitem__(self, index):
        row = self.metadata.iloc[index]

        audio_id = str(row["audio_id"])
        audio_path = self.audio_dir / f"{audio_id}.flac"

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        # soundfile gives [samples, channels]
        audio, sr = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True
        )

        waveform = torch.from_numpy(
            audio.mean(axis=1)
        ).float()

        # resample
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sr,
                new_freq=self.sample_rate
            )

        waveform = self.fix_audio_length(waveform)

        if waveform.shape != (self.target_length,):
            raise RuntimeError(
                f"Unexpected waveform shape: {waveform.shape}"
            )

        if not torch.isfinite(waveform).all():
            raise ValueError(
                f"Non-finite audio samples: {audio_id}"
            )

        binary_label = int(row["binary_label"])
        generator_label = int(row["generator_label"])

        return {
            "waveform": waveform,
            "binary_label": torch.tensor(
                binary_label,
                dtype=torch.long
            ),
            "generator_label": torch.tensor(
                generator_label,
                dtype=torch.long
            ),
            "audio_id": audio_id
        }
