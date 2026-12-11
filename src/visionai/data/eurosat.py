"""EuroSAT RGB: download and integrity check.

EuroSAT (Helber, Bischke, Dengel & Borth) - 27,000 Sentinel-2 image patches of 64x64 pixels in
ten land-use and land-cover classes. Published under the MIT licence on Zenodo
(https://doi.org/10.5281/zenodo.7711810). The archive is downloaded on demand into the data
directory, verified against a pinned SHA-256 and never committed to the repository.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path

logger = logging.getLogger("visionai.data")

URL = "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content"
FILENAME = "EuroSAT_RGB.zip"
SHA256 = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"
SIZE_BYTES = 94_658_721
CITATION = (
    "Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A Novel Dataset and "
    "Deep Learning Benchmark for Land Use and Land Cover Classification. IEEE Journal of "
    "Selected Topics in Applied Earth Observations and Remote Sensing, 12(7), 2217-2226."
)
LICENSE = "MIT"


class DownloadError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_path(data_dir: Path) -> Path:
    return data_dir / "raw" / FILENAME


def download(data_dir: Path, *, url: str = URL, expected_sha256: str = SHA256) -> Path:
    """Downloads the archive unless a verified copy is already present.

    The file is written to a temporary name and only renamed once its checksum matches, so an
    interrupted or tampered download never looks like a valid archive.
    """
    target = archive_path(data_dir)
    if target.is_file():
        if sha256_file(target) == expected_sha256:
            logger.info("dataset_present", extra={"path": str(target)})
            return target
        raise DownloadError(
            f"{target} exists but its SHA-256 does not match; delete it and download again"
        )
    if not url.startswith("https://"):
        raise DownloadError("only HTTPS downloads are allowed")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    logger.info("dataset_download", extra={"url": url, "bytes": SIZE_BYTES})
    request = urllib.request.Request(url, headers={"User-Agent": "vision-ai-dataset-fetch"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, length=1 << 20)
    actual = sha256_file(partial)
    if actual != expected_sha256:
        partial.unlink(missing_ok=True)
        raise DownloadError(f"checksum mismatch: expected {expected_sha256}, got {actual}")
    partial.replace(target)
    return target
