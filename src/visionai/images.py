"""Untrusted image bytes in, a validated RGB array out.

Every image, whether it comes from the dataset archive or from an API upload, goes through
:func:`decode_image`. The checks run cheapest first, and the expensive decode runs last:

1. size in bytes;
2. format by magic number (the file name and the declared content type are not trusted);
3. dimensions read from the file header, *before* decoding, so a small file that
   declares a huge canvas (a decompression bomb) is refused without allocating it;
4. structural completeness (a JPEG must end with EOI, a PNG with IEND): OpenCV decodes a
   truncated JPEG into a partly grey image with only a warning, which would be silently
   classified;
5. the OpenCV decode itself, whose result is checked against the header.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

ImageFormat = Literal["jpeg", "png"]
RGBImage = NDArray[np.uint8]

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"
MIN_SIDE = 16
# JPEG start-of-frame markers carry the dimensions (C4, C8 and CC are other segments).
_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


class ImageError(ValueError):
    """The bytes are not an acceptable image. ``code`` is a stable machine-readable reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageInfo:
    format: ImageFormat
    width: int
    height: int


def sniff_format(data: bytes) -> ImageFormat:
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if data.startswith(JPEG_SIGNATURE):
        return "jpeg"
    raise ImageError("unsupported_type", "Only JPEG and PNG images are accepted")


def _png_info(data: bytes) -> ImageInfo:
    # Signature (8) + IHDR length (4) + "IHDR" (4) + width (4) + height (4).
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise ImageError("corrupt", "PNG header is missing or malformed")
    width, height = struct.unpack(">II", data[16:24])
    if b"IEND" not in data[-64:]:
        raise ImageError("corrupt", "PNG data is truncated (no IEND chunk)")
    return ImageInfo("png", width, height)


def _jpeg_info(data: bytes) -> ImageInfo:
    position = 2
    size = len(data)
    while position + 4 <= size:
        if data[position] != 0xFF:
            raise ImageError("corrupt", "JPEG marker structure is malformed")
        marker = data[position + 1]
        if marker == 0xFF:  # fill byte
            position += 1
            continue
        if marker in (0x01, *range(0xD0, 0xD8)):  # markers without a payload
            position += 2
            continue
        if marker in (0xD9, 0xDA):  # end of image / start of scan before any frame header
            break
        (length,) = struct.unpack(">H", data[position + 2 : position + 4])
        if length < 2:
            raise ImageError("corrupt", "JPEG segment length is invalid")
        if marker in _SOF_MARKERS:
            if position + 9 > size:
                break
            height, width = struct.unpack(">HH", data[position + 5 : position + 9])
            if data.rfind(b"\xff\xd9") <= position:
                raise ImageError("corrupt", "JPEG data is truncated (no end-of-image marker)")
            return ImageInfo("jpeg", width, height)
        position += 2 + length
    raise ImageError("corrupt", "JPEG has no frame header")


def inspect_image(data: bytes) -> ImageInfo:
    """Reads format and dimensions from the header without decoding the pixels."""
    image_format = sniff_format(data)
    return _png_info(data) if image_format == "png" else _jpeg_info(data)


def decode_image(data: bytes, *, max_bytes: int, max_pixels: int) -> RGBImage:
    """Validates and decodes an image into an ``(H, W, 3)`` RGB ``uint8`` array.

    Greyscale images are expanded to three channels, an alpha channel is dropped and 16-bit
    PNGs are reduced to 8 bits (OpenCV ``IMREAD_COLOR``).
    """
    if not data:
        raise ImageError("empty", "The file is empty")
    if len(data) > max_bytes:
        raise ImageError("too_large", f"Image larger than {max_bytes} bytes")
    info = inspect_image(data)
    if info.width < MIN_SIDE or info.height < MIN_SIDE:
        raise ImageError("too_small", f"Images must be at least {MIN_SIDE}x{MIN_SIDE} pixels")
    if info.width * info.height > max_pixels:
        raise ImageError(
            "too_many_pixels",
            f"Image is {info.width}x{info.height}; the limit is {max_pixels} pixels",
        )
    buffer = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape[:2] != (info.height, info.width):
        raise ImageError("corrupt", "The image could not be decoded")
    return np.asarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def encode_png(rgb: RGBImage) -> bytes:
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:  # pragma: no cover - OpenCV only fails here on invalid arrays
        raise ValueError("PNG encoding failed")
    return bytes(buffer.tobytes())


def encode_jpeg(rgb: RGBImage, quality: int = 95) -> bytes:
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:  # pragma: no cover
        raise ValueError("JPEG encoding failed")
    return bytes(buffer.tobytes())
