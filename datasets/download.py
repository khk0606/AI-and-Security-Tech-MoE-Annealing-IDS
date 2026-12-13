"""Prepare the NetFlow archives for the experiment runner (Python 3.12)."""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
URL = "https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/download/datasets-v1/"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(name, digest):
    archive = DATA / name
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        source = archive
        if not archive.exists():
            print("Downloading", name, flush=True)
            source = Path(tmp) / name
            with urllib.request.urlopen(URL + name, timeout=120) as response, source.open("wb") as f:
                shutil.copyfileobj(response, f)
        if checksum(source) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}. Check any existing file in {DATA}.")
        if source != archive:
            source.replace(archive)
        if name.endswith("-v2.zip"):
            csv = archive.with_suffix(".csv")
            extracted = Path(tmp) / csv.name
            with zipfile.ZipFile(archive) as z:
                member, = [p for p in z.namelist() if Path(p).name == csv.name]
                with z.open(member) as src, extracted.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            if csv.exists():
                if checksum(csv) != checksum(extracted):
                    raise FileExistsError(f"Move the different CSV before retrying: {csv}")
            else:
                extracted.replace(csv)
        print("Ready", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v2", "v3", "all"], default="all")
    version = parser.parse_args().version
    DATA.mkdir(exist_ok=True)
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if version == "all" or name.endswith(f"-{version}.zip"):
            prepare(name, digest)
