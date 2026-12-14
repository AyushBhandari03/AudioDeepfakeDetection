
from pathlib import Path

import numpy as np


class PartialSpoofLabels:
    def __init__(
        self,
        root="data/partialspoof/extracted",
        split="train",
        resolution=0.16
    ):
        self.split = split
        self.resolution = resolution

        path = (
            Path(root)
            / "database"
            / "segment_labels"
            / f"{split}_seglab_{resolution:.2f}.npy"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        # pickled dict from the verified archive
        raw = np.load(
            path,
            allow_pickle=True
        ).item()

        self.labels = {}

        for audio_id, values in raw.items():
            values = np.asarray(values).astype(str)

            if not np.isin(values, ["0", "1"]).all():
                raise ValueError(
                    f"Unexpected labels for {audio_id}"
                )

            # original: 1 = genuine, 0 = spoof
            # ours: 0 = genuine, 1 = spoof
            self.labels[audio_id] = (
                1 - values.astype(np.int64)
            )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, audio_id):
        return self.labels[audio_id]

    def spoof_ratio(self, audio_id):
        labels = self[audio_id]

        if len(labels) == 0:
            return 0.0

        return float(labels.mean())

    def spoof_percentage(self, audio_id):
        return self.spoof_ratio(audio_id) * 100.0