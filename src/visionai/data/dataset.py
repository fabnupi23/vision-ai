"""Dataset manifest: every image hashed, grouped with its near-duplicates and split once.

The archive is read in place (no extraction, so no path-traversal surface) and every member
goes through the same :func:`visionai.images.decode_image` validation as an API upload.

Leakage control. A random image-level split puts near-identical images on both sides of the
train/test boundary and inflates test accuracy. So the split is done on *groups*: images
whose bytes are identical, or whose 64-bit difference hashes (dHash) differ in at most
``hamming`` bits *and* whose 16x16 grey thumbnails are close, form one group (union-find),
and a whole group goes to a single split.

Flat images (thumbnail standard deviation below ``min_texture`` grey levels: calm water,
dense canopy) are matched by exact bytes only. Their dHash bits carry no information, so
perceptual matching would chain thousands of unrelated water patches into one group; on
EuroSAT that is 4,344 images, almost all SeaLake and Forest.

Groups are stratified by class with a fixed seed.
The manifest records the hashes, groups and split of every image, so any result can be
traced back to the exact images it was measured on.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from visionai.images import RGBImage, decode_image
from visionai.preprocess import Preprocessing

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MAX_MEMBER_BYTES = 2 * 1024 * 1024
MAX_MEMBER_PIXELS = 4_000_000
MANIFEST_VERSION = 1


class DatasetError(RuntimeError):
    pass


@dataclass
class Record:
    member: str
    label: str
    sha256: str
    dhash: str
    width: int
    height: int
    group: int = -1
    split: Split | None = None


@dataclass
class Manifest:
    archive: str
    archive_sha256: str
    classes: list[str]
    seed: int
    ratios: tuple[float, float, float]
    hamming: int
    report: dict[str, Any]
    records: list[Record] = field(default_factory=list)

    def split(self, name: Split) -> list[Record]:
        return [r for r in self.records if r.split == name]

    def to_json(self) -> str:
        body = asdict(self)
        body["version"] = MANIFEST_VERSION
        return json.dumps(body, indent=1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Manifest:
        body = json.loads(path.read_text(encoding="utf-8"))
        if body.pop("version", None) != MANIFEST_VERSION:
            raise DatasetError(f"{path} was written by an incompatible version; prepare again")
        body["ratios"] = tuple(body["ratios"])
        body["records"] = [Record(**r) for r in body["records"]]
        return cls(**body)


# --------------------------------------------------------------------------- hashing
def dhash(rgb: RGBImage) -> int:
    """64-bit difference hash: is each pixel of a 9x8 grey thumbnail brighter than its right
    neighbour? Robust to re-encoding and small brightness changes."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def thumbnail(rgb: RGBImage) -> NDArray[np.uint8]:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.asarray(cv2.resize(grey, (16, 16), interpolation=cv2.INTER_AREA), dtype=np.uint8)


# --------------------------------------------------------------------------- archive
def _members(archive: zipfile.ZipFile) -> Iterator[tuple[zipfile.ZipInfo, str]]:
    """Yields ``(member, label)`` for ``<root>/<label>/<file>`` image entries."""
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = PurePosixPath(info.filename).parts
        if len(parts) != 3 or not parts[2].lower().endswith(IMAGE_SUFFIXES):
            continue
        if info.file_size > MAX_MEMBER_BYTES:
            raise DatasetError(f"{info.filename} is larger than {MAX_MEMBER_BYTES} bytes")
        yield info, parts[1]


def read_member(archive: zipfile.ZipFile, member: str) -> RGBImage:
    return decode_image(
        archive.read(member), max_bytes=MAX_MEMBER_BYTES, max_pixels=MAX_MEMBER_PIXELS
    )


def scan_archive(path: Path) -> tuple[list[Record], NDArray[np.uint64], NDArray[np.uint8]]:
    """Decodes every image once; returns records, dHashes and 16x16 thumbnails."""
    records: list[Record] = []
    hashes: list[int] = []
    thumbs: list[NDArray[np.uint8]] = []
    with zipfile.ZipFile(path) as archive:
        for info, label in _members(archive):
            data = archive.read(info)
            rgb = decode_image(data, max_bytes=MAX_MEMBER_BYTES, max_pixels=MAX_MEMBER_PIXELS)
            value = dhash(rgb)
            records.append(
                Record(
                    member=info.filename,
                    label=label,
                    sha256=hashlib.sha256(data).hexdigest(),
                    dhash=f"{value:016x}",
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                )
            )
            hashes.append(value)
            thumbs.append(thumbnail(rgb))
    if not records:
        raise DatasetError(f"{path} contains no <root>/<class>/<image> entries")
    return records, np.asarray(hashes, dtype=np.uint64), np.stack(thumbs)


# --------------------------------------------------------------------------- grouping
class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def textured(thumbs: NDArray[np.uint8], min_texture: float) -> NDArray[np.bool_]:
    """Images whose thumbnail varies enough for a perceptual hash to mean something."""
    spread = thumbs.reshape(len(thumbs), -1).astype(np.float32).std(axis=1)
    return np.asarray(spread >= min_texture)


def near_duplicate_pairs(
    hashes: NDArray[np.uint64],
    thumbs: NDArray[np.uint8],
    *,
    hamming: int,
    max_thumb_diff: float,
    min_texture: float,
    chunk: int = 256,
) -> list[tuple[int, int]]:
    """Pairs ``i < j`` of textured images within ``hamming`` dHash bits whose thumbnails
    also differ by at most ``max_thumb_diff`` grey levels on average."""
    pairs: list[tuple[int, int]] = []
    eligible = np.nonzero(textured(thumbs, min_texture))[0]
    subset = hashes[eligible]
    flat = thumbs[eligible].reshape(len(eligible), -1).astype(np.int16)
    for start in range(0, len(eligible), chunk):
        block = subset[start : start + chunk]
        distance = np.bitwise_count(block[:, None] ^ subset[None, :])
        rows, cols = np.nonzero(distance <= hamming)
        keep = cols > rows + start
        for i, j in zip(rows[keep] + start, cols[keep], strict=True):
            if float(np.abs(flat[i] - flat[j]).mean()) <= max_thumb_diff:
                pairs.append((int(eligible[i]), int(eligible[j])))
    return pairs


def assign_groups(records: list[Record], pairs: list[tuple[int, int]]) -> None:
    union = _UnionFind(len(records))
    by_sha: dict[str, int] = {}
    for index, record in enumerate(records):
        first = by_sha.setdefault(record.sha256, index)
        union.union(first, index)
    for i, j in pairs:
        union.union(i, j)
    for index, record in enumerate(records):
        record.group = union.find(index)


def split_groups(records: list[Record], ratios: tuple[float, float, float], seed: int) -> None:
    """Stratified group split: within each class (a group's majority label), groups are
    shuffled and taken in order until each split's share of images is filled."""
    if len(ratios) != 3 or min(ratios) <= 0 or abs(sum(ratios) - 1) > 1e-6:
        raise DatasetError("ratios must be three positive shares summing to 1")
    members: dict[int, list[Record]] = defaultdict(list)
    for record in records:
        members[record.group].append(record)
    by_class: dict[str, list[int]] = defaultdict(list)
    for group, items in members.items():
        label = Counter(r.label for r in items).most_common(1)[0][0]
        by_class[label].append(group)
    rng = np.random.default_rng(seed)
    bounds = np.cumsum(ratios)[:2]
    for label in sorted(by_class):
        groups = sorted(by_class[label])
        rng.shuffle(groups)
        total = sum(len(members[g]) for g in groups)
        taken = 0
        for group in groups:
            # The group's midpoint decides, so even a class of a handful of images gets a
            # test share proportional to the ratios.
            position = (taken + len(members[group]) / 2) / total
            split: Split = (
                "train" if position < bounds[0] else "val" if position < bounds[1] else "test"
            )
            for record in members[group]:
                record.split = split
            taken += len(members[group])


def build_manifest(
    archive: Path,
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    hamming: int = 6,
    max_thumb_diff: float = 3.0,
    min_texture: float = 3.0,
) -> Manifest:
    records, hashes, thumbs = scan_archive(archive)
    pairs = near_duplicate_pairs(
        hashes, thumbs, hamming=hamming, max_thumb_diff=max_thumb_diff, min_texture=min_texture
    )
    assign_groups(records, pairs)
    split_groups(records, ratios, seed)
    classes = sorted({r.label for r in records})
    return Manifest(
        archive=archive.name,
        archive_sha256=_sha256(archive),
        classes=classes,
        seed=seed,
        ratios=ratios,
        hamming=hamming,
        report=leakage_report(records, pairs, max_thumb_diff)
        | {
            "min_texture": min_texture,
            "flat_images": int((~textured(thumbs, min_texture)).sum()),
            "near_duplicate_examples": [
                [records[i].member, records[j].member] for i, j in pairs[:20]
            ],
        },
        records=records,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def leakage_report(
    records: list[Record], pairs: list[tuple[int, int]], max_thumb_diff: float
) -> dict[str, Any]:
    sizes = Counter(r.group for r in records)
    multi = {g: n for g, n in sizes.items() if n > 1}
    exact = len(records) - len({r.sha256 for r in records})
    cross_label = sum(1 for i, j in pairs if records[i].label != records[j].label)
    cross_split = sum(1 for i, j in pairs if records[i].split != records[j].split)
    per_split = {
        s: dict(sorted(Counter(r.label for r in records if r.split == s).items())) for s in SPLITS
    }
    return {
        "images": len(records),
        "exact_duplicate_images": exact,
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_pairs_across_labels": cross_label,
        "near_duplicate_pairs_across_splits": cross_split,
        "groups_with_duplicates": len(multi),
        "images_in_duplicate_groups": sum(multi.values()),
        "largest_group": max(sizes.values()),
        "thumbnail_max_mean_diff": max_thumb_diff,
        "split_counts": per_split,
    }


# --------------------------------------------------------------------------- loading
def load_split(
    archive: Path, records: list[Record], preprocessing: Preprocessing
) -> NDArray[np.uint8]:
    """Decodes and prepares the given records into an ``(N, S, S, 3)`` ``uint8`` array."""
    size = preprocessing.input_size
    out = np.empty((len(records), size, size, 3), dtype=np.uint8)
    with zipfile.ZipFile(archive) as handle:
        for index, record in enumerate(records):
            data = handle.read(record.member)
            if hashlib.sha256(data).hexdigest() != record.sha256:
                raise DatasetError(f"{record.member} changed since the manifest was built")
            rgb = decode_image(data, max_bytes=MAX_MEMBER_BYTES, max_pixels=MAX_MEMBER_PIXELS)
            out[index] = preprocessing.prepare(rgb)
    return out


def labels_of(records: list[Record], classes: list[str]) -> NDArray[np.int64]:
    index = {name: i for i, name in enumerate(classes)}
    return np.asarray([index[r.label] for r in records], dtype=np.int64)
