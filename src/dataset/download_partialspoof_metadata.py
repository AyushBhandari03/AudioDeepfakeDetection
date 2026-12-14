
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import tarfile

OUTPUT_DIR = Path("data/partialspoof")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://zenodo.org/records/5766198/files/"

FILES = {
    "database_protocols.tar.gz":
        "699d81f020e4b7fa8f33747010e1cba8",

    "database_segment_labels_v1.2.tar.gz":
        "c2bf6638e59ec7a5cf93c4a510fe4efe"
}


def calculate_md5(path):
    digest = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


for filename, expected_md5 in FILES.items():
    destination = OUTPUT_DIR / filename

    print(f"\nProcessing: {filename}")

    if destination.exists():
        if calculate_md5(destination) != expected_md5:
            print("Existing file invalid; downloading again.")
            destination.unlink()

    if not destination.exists():
        url = BASE_URL + filename + "?download=1"
        print("Downloading...")
        try:
            urlretrieve(url, destination)
        except Exception:
            destination.unlink(missing_ok=True)
            raise

    actual_md5 = calculate_md5(destination)

    if actual_md5 != expected_md5:
        raise RuntimeError(
            f"Checksum mismatch for {filename}"
        )

    print("MD5 verified:", actual_md5)

    with tarfile.open(destination, "r:gz") as archive:
        members = archive.getmembers()
        print("Archive entries:", len(members))
        print("First 5 entries:")
        for member in members[:5]:
            print(" ", member.name)

print("\nPartialSpoof metadata download passed!")
