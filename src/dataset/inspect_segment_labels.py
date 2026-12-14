
from pathlib import Path
import numpy as np

LABEL_DIR = Path(
    "data/partialspoof/extracted/database/segment_labels"
)


def inspect_split(split):
    path = LABEL_DIR / f"{split}_seglab_0.16.npy"

    print(f"\n=== {split.upper()} ===")

    # pickle needed, file is from the verified official archive
    data = np.load(path, allow_pickle=True)

    print("Array shape:", data.shape)
    print("Array dtype:", data.dtype)

    if data.shape == ():
        data = data.item()

    print("Loaded object type:", type(data).__name__)

    if isinstance(data, dict):
        print("Number of recordings:", len(data))

        for audio_id, labels in list(data.items())[:3]:
            labels = np.asarray(labels)

            print("\nAudio ID:", audio_id)
            print("Label shape:", labels.shape)
            print("First 20 labels:", labels.flatten()[:20])
            print("Unique labels:", np.unique(labels))

    elif isinstance(data, (list, np.ndarray)):
        print("Number of entries:", len(data))

        for entry in data[:3]:
            print("Entry type:", type(entry).__name__)
            print("Entry preview:", repr(entry)[:300])

    else:
        print("Object preview:", repr(data)[:500])


def main():
    for split in ["train", "dev", "eval"]:
        inspect_split(split)

    print("\nSegment label inspection completed!")


if __name__ == "__main__":
    main()
