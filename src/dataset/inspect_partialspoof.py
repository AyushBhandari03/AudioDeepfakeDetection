
from pathlib import Path
import hashlib
import tarfile

DATA_DIR = Path("data/partialspoof")

FILES = {
    "database_protocols.tar.gz":
        "699d81f020e4b7fa8f33747010e1cba8",
    "database_segment_labels_v1.2.tar.gz":
        "c2bf6638e59ec7a5cf93c4a510fe4efe",
}


def md5_checksum(path):
    digest = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    print("=== PartialSpoof Metadata Inspection ===")

    for filename, expected_md5 in FILES.items():
        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        print(f"\n--- {filename} ---")

        actual_md5 = md5_checksum(path)
        assert actual_md5 == expected_md5, (
            f"Checksum mismatch: {filename}"
        )

        print("Checksum: PASSED")
        print(
            "Size (MB):",
            round(path.stat().st_size / 1024**2, 2)
        )

        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            files = [
                member.name
                for member in members
                if member.isfile()
            ]

            print("Total files:", len(files))
            print("First 15 file paths:")

            for name in files[:15]:
                print(" ", name)

    print("\nPartialSpoof inspection passed!")


if __name__ == "__main__":
    main()
