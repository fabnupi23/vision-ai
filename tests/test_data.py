from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from visionai.data import eurosat
from visionai.data.dataset import (
    DatasetError,
    Manifest,
    Record,
    assign_groups,
    build_manifest,
    dhash,
    labels_of,
    load_split,
    near_duplicate_pairs,
    split_groups,
    thumbnail,
)
from visionai.data.synthetic import CLASSES, generate_images, write_archive
from visionai.images import decode_image, encode_jpeg
from visionai.preprocess import Preprocessing


def textured(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)


def test_dhash_survives_reencoding_but_separates_different_images():
    image = textured(0)
    reencoded = decode_image(encode_jpeg(image, quality=80), max_bytes=10**6, max_pixels=10**6)
    same = bin(dhash(image) ^ dhash(reencoded)).count("1")
    other = bin(dhash(image) ^ dhash(textured(1))).count("1")
    assert same <= 6
    assert other > 16


def test_near_duplicates_ignore_flat_images():
    flat_a = np.full((64, 64, 3), 40, np.uint8)
    flat_b = np.full((64, 64, 3), 42, np.uint8)
    edgy = textured(3)
    images = [flat_a, flat_b, edgy, edgy.copy()]
    hashes = np.asarray([dhash(i) for i in images], dtype=np.uint64)
    thumbs = np.stack([thumbnail(i) for i in images])
    pairs = near_duplicate_pairs(hashes, thumbs, hamming=4, max_thumb_diff=3.0, min_texture=3.0)
    # The flat pair shares a hash but carries no texture: only the textured copies match.
    assert pairs == [(2, 3)]


def _records(groups: dict[str, int], per_group: int = 1) -> list[Record]:
    records = []
    for label, count in groups.items():
        for index in range(count * per_group):
            records.append(
                Record(
                    member=f"r/{label}/{index}.jpg",
                    label=label,
                    sha256=f"{label}{index}",
                    dhash="0",
                    width=64,
                    height=64,
                )
            )
    return records


def test_groups_follow_exact_hashes_and_pairs():
    records = _records({"A": 4})
    records[1].sha256 = records[0].sha256
    assign_groups(records, [(2, 3)])
    assert records[0].group == records[1].group
    assert records[2].group == records[3].group
    assert records[0].group != records[2].group


def test_group_split_is_stratified_and_never_splits_a_group():
    records = _records({"A": 200, "B": 100})
    pairs = [(i, i + 1) for i in range(0, 40, 2)]  # 20 two-image groups in class A
    assign_groups(records, pairs)
    split_groups(records, (0.7, 0.15, 0.15), seed=3)
    splits_per_group: dict[int, set[str | None]] = defaultdict(set)
    for record in records:
        splits_per_group[record.group].add(record.split)
    assert all(len(s) == 1 for s in splits_per_group.values())
    counts = Counter((r.label, r.split) for r in records)
    assert counts["B", "train"] == 70
    assert counts["B", "val"] == 15
    assert abs(counts["A", "train"] - 140) <= 2


def test_split_rejects_bad_ratios():
    with pytest.raises(DatasetError, match="ratios"):
        split_groups(_records({"A": 3}), (0.5, 0.5, 0.5), seed=0)


def test_build_manifest_detects_a_planted_duplicate(tmp_path: Path):
    archive = tmp_path / "dup.zip"
    images = generate_images(per_class=12, seed=4)
    with zipfile.ZipFile(archive, "w") as handle:
        for name, items in images.items():
            for index, image in enumerate(items):
                handle.writestr(f"Root/{name}/{name}_{index}.jpg", encode_jpeg(image))
        # The same urban scene, re-encoded at another quality, under a new file name.
        handle.writestr("Root/Urban/Urban_copy.jpg", encode_jpeg(images["Urban"][0], quality=70))
    manifest = build_manifest(archive, seed=1)
    by_member = {r.member: r for r in manifest.records}
    original, copy = by_member["Root/Urban/Urban_0.jpg"], by_member["Root/Urban/Urban_copy.jpg"]
    assert original.group == copy.group
    assert original.split == copy.split
    assert manifest.report["near_duplicate_pairs_across_splits"] == 0
    assert manifest.report["near_duplicate_pairs"] >= 1
    assert manifest.classes == sorted(CLASSES)


def test_manifest_round_trip_and_version_check(tmp_path: Path):
    archive = write_archive(tmp_path / "s.zip", per_class=6)
    manifest = build_manifest(archive)
    path = tmp_path / "m.json"
    manifest.save(path)
    loaded = Manifest.load(path)
    assert loaded.records == manifest.records
    assert loaded.ratios == manifest.ratios
    body = json.loads(path.read_text())
    body["version"] = 99
    path.write_text(json.dumps(body))
    with pytest.raises(DatasetError, match="incompatible"):
        Manifest.load(path)


def test_load_split_prepares_images_and_detects_changed_archives(tmp_path: Path):
    archive = write_archive(tmp_path / "s.zip", per_class=6)
    manifest = build_manifest(archive)
    test = manifest.split("test")
    array = load_split(archive, test, Preprocessing(input_size=32))
    assert array.shape == (len(test), 32, 32, 3)
    labels = labels_of(test, manifest.classes)
    assert set(labels.tolist()) <= set(range(len(manifest.classes)))
    test[0].sha256 = "0" * 64
    with pytest.raises(DatasetError, match="changed"):
        load_split(archive, test, Preprocessing())


def test_archive_without_class_folders_is_rejected(tmp_path: Path):
    archive = tmp_path / "flat.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("image.jpg", encode_jpeg(textured(0)))
        handle.writestr("Root/readme.txt", "hello")
    with pytest.raises(DatasetError, match="contains no"):
        build_manifest(archive)


def test_oversized_archive_member_is_rejected(tmp_path: Path):
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Root/A/huge.png", b"\x89PNG" + b"\x00" * (3 * 1024 * 1024))
    with pytest.raises(DatasetError, match="larger than"):
        build_manifest(archive)


def test_synthetic_archive_is_deterministic(tmp_path: Path):
    a = write_archive(tmp_path / "a.zip", per_class=3, seed=5)
    b = write_archive(tmp_path / "b.zip", per_class=3, seed=5)
    assert hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()


# ------------------------------------------------------------------------ download
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_download_verifies_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = b"archive bytes"
    digest = hashlib.sha256(payload).hexdigest()
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return FakeResponse(payload)

    monkeypatch.setattr(eurosat.urllib.request, "urlopen", fake_urlopen)
    path = eurosat.download(tmp_path, expected_sha256=digest)
    assert path.read_bytes() == payload
    # A verified copy is reused without a second request.
    assert eurosat.download(tmp_path, expected_sha256=digest) == path
    assert len(calls) == 1


def test_download_discards_a_mismatching_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        eurosat.urllib.request, "urlopen", lambda request, timeout: FakeResponse(b"tampered")
    )
    with pytest.raises(eurosat.DownloadError, match="checksum mismatch"):
        eurosat.download(tmp_path, expected_sha256="0" * 64)
    assert not eurosat.archive_path(tmp_path).exists()
    assert not eurosat.archive_path(tmp_path).with_suffix(".part").exists()


def test_download_refuses_a_corrupt_existing_file_and_plain_http(tmp_path: Path):
    target = eurosat.archive_path(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"partial")
    with pytest.raises(eurosat.DownloadError, match="does not match"):
        eurosat.download(tmp_path)
    target.unlink()
    with pytest.raises(eurosat.DownloadError, match="HTTPS"):
        eurosat.download(tmp_path, url="http://example.invalid/x.zip")
