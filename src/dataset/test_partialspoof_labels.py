
import numpy as np

from src.dataset.partialspoof_labels import PartialSpoofLabels


for split, expected_count in [
    ("train", 25380),
    ("dev", 24844),
    ("eval", 71237),
]:
    dataset = PartialSpoofLabels(
        split=split,
        resolution=0.16
    )

    assert len(dataset) == expected_count

    audio_id = next(iter(dataset.labels))
    labels = dataset[audio_id]

    assert labels.ndim == 1
    assert np.isin(labels, [0, 1]).all()

    print(
        split.upper(),
        "recordings:", len(dataset),
        "example:", audio_id,
        "first labels:", labels[:10].tolist(),
        "spoof %:", round(
            dataset.spoof_percentage(audio_id), 2
        )
    )

print("\nPartialSpoof label loader passed!")
