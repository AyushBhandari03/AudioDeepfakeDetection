
from pathlib import Path
import tarfile
import numpy as np

DATA_DIR = Path("data/partialspoof")
OUTPUT_DIR = DATA_DIR / "extracted"

ARCHIVES = [
    "database_protocols.tar.gz",
    "database_segment_labels_v1.2.tar.gz",
]


def safe_extract(archive_path):
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue

            # only .txt and .npy
            if not member.name.endswith((".txt", ".npy")):
                continue

            destination = (
                OUTPUT_DIR / member.name
            ).resolve()

            if not destination.is_relative_to(
                OUTPUT_DIR.resolve()
            ):
                raise ValueError("Unsafe archive path")

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            source = tar.extractfile(member)

            if source is None:
                continue

            with source, open(destination, "wb") as target:
                import shutil
                shutil.copyfileobj(source, target)


def main():
    print("=== PartialSpoof Preparation ===")

    for archive_name in ARCHIVES:
        print("\nExtracting:", archive_name)
        safe_extract(DATA_DIR / archive_name)

    print("\n--- PartialSpoof Protocol Files ---")

    protocol_dir = (
        OUTPUT_DIR / "database" / "protocols"
    )

    for path in sorted(protocol_dir.rglob("*")):
        if path.is_file() and "PartialSpoof" in str(path):
            print(path.relative_to(OUTPUT_DIR))

            with open(
                path, "r", encoding="utf-8",
                errors="replace"
            ) as f:
                for _, line in zip(range(2), f):
                    print(" SAMPLE:", line.strip()[:200])

    print("\n--- Segment Label Arrays ---")

    label_dir = (
        OUTPUT_DIR / "database" / "segment_labels"
    )

    for path in sorted(label_dir.glob("*.npy")):
        try:
            arr = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False
            )

            print(
                path.name,
                "shape:", arr.shape,
                "dtype:", arr.dtype
            )

        except ValueError as exc:
            print(
                path.name,
                "requires format inspection:",
                str(exc)
            )

    print("\nPartialSpoof preparation completed!")


if __name__ == "__main__":
    main()
