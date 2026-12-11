from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np
import pytest

from visionai.images import (
    ImageError,
    decode_image,
    encode_jpeg,
    encode_png,
    inspect_image,
)

LIMITS = {"max_bytes": 1_000_000, "max_pixels": 1_000_000}


def gradient(height: int = 32, width: int = 48) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x * 5 % 256, y * 7 % 256, (x + y) % 256], axis=-1).astype(np.uint8)


def png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png_header_only(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IEND", b"")


def test_png_round_trip_is_lossless_and_rgb():
    image = gradient()
    decoded = decode_image(encode_png(image), **LIMITS)
    assert decoded.shape == (32, 48, 3)
    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded, image)


def test_jpeg_decodes_to_rgb_with_small_error():
    image = gradient()
    decoded = decode_image(encode_jpeg(image, quality=95), **LIMITS)
    assert decoded.shape == image.shape
    # Channel order: a BGR mix-up would produce errors of ~100 grey levels.
    assert np.abs(decoded.astype(int) - image.astype(int)).mean() < 6


def test_inspect_reads_dimensions_without_decoding():
    info = inspect_image(encode_jpeg(gradient(20, 30)))
    assert (info.format, info.width, info.height) == ("jpeg", 30, 20)
    info = inspect_image(encode_png(gradient(20, 30)))
    assert (info.format, info.width, info.height) == ("png", 30, 20)


@pytest.mark.parametrize(
    "array",
    [
        np.full((20, 20), 90, np.uint8),  # greyscale
        np.full((20, 20, 4), 90, np.uint8),  # with alpha
        np.full((20, 20, 3), 40000, np.uint16),  # 16-bit
    ],
    ids=["grey", "rgba", "16bit"],
)
def test_png_variants_become_three_channel_uint8(array):
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    decoded = decode_image(buffer.tobytes(), **LIMITS)
    assert decoded.shape == (20, 20, 3)
    assert decoded.dtype == np.uint8


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"", "empty"),
        (b"GIF89a" + b"\x00" * 100, "unsupported_type"),
        (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "unsupported_type"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 4, "corrupt"),
        (b"\xff\xd8\xff\xd9", "corrupt"),
    ],
    ids=["empty", "gif", "svg", "png-no-ihdr", "jpeg-no-frame"],
)
def test_rejects_non_images(data, code):
    with pytest.raises(ImageError) as info:
        decode_image(data, **LIMITS)
    assert info.value.code == code


def test_rejects_oversized_bytes_before_parsing():
    with pytest.raises(ImageError) as info:
        decode_image(encode_png(gradient()), max_bytes=100, max_pixels=10**6)
    assert info.value.code == "too_large"


def test_rejects_decompression_bomb_from_header():
    bomb = png_header_only(100_000, 100_000)  # 10^10 pixels declared in ~60 bytes
    assert len(bomb) < 100
    with pytest.raises(ImageError) as info:
        decode_image(bomb, max_bytes=10**6, max_pixels=10**7)
    assert info.value.code == "too_many_pixels"


def test_rejects_tiny_images():
    with pytest.raises(ImageError) as info:
        decode_image(encode_png(gradient(8, 8)), **LIMITS)
    assert info.value.code == "too_small"


def test_rejects_truncated_jpeg_that_opencv_would_accept():
    data = encode_jpeg(gradient(64, 64))
    truncated = data[: len(data) // 2]
    with pytest.raises(ImageError) as info:
        decode_image(truncated, **LIMITS)
    assert info.value.code == "corrupt"


def test_rejects_truncated_png():
    data = encode_png(gradient(64, 64))
    with pytest.raises(ImageError) as info:
        decode_image(data[: len(data) - 200], **LIMITS)
    assert info.value.code == "corrupt"


def test_rejects_png_whose_pixels_do_not_decode():
    with pytest.raises(ImageError) as info:
        decode_image(png_header_only(32, 32), **LIMITS)
    assert info.value.code == "corrupt"


def test_rejects_malformed_jpeg_markers():
    # A 4-byte APP0 segment, then a byte that should start the next marker but does not.
    data = b"\xff\xd8\xff\xe0\x00\x04\x00\x00" + b"\x00\x11" + b"\x00" * 20
    with pytest.raises(ImageError) as info:
        decode_image(data, **LIMITS)
    assert info.value.code == "corrupt"


def test_rejects_jpeg_with_invalid_segment_length():
    data = b"\xff\xd8" + b"\xff\xe0\x00\x01" + b"\x00" * 20
    with pytest.raises(ImageError) as info:
        decode_image(data, **LIMITS)
    assert info.value.code == "corrupt"


def test_jpeg_fill_bytes_and_restart_markers_are_skipped():
    data = encode_jpeg(gradient())
    padded = data[:2] + b"\xff" + b"\xff\xd0" + data[2:]
    assert inspect_image(padded).width == 48
