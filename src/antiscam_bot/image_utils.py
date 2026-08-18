from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError


class ImageLimitError(ValueError):
    pass


@dataclass(frozen=True)
class ImageAnalysis:
    width: int
    height: int
    sha256: str
    phash: str
    dhash: str
    ahash: str
    normalized_bytes: bytes
    normalized_sha256: str


def analyze_image_bytes(data: bytes, *, max_bytes: int, max_pixels: int) -> ImageAnalysis:
    if len(data) > max_bytes:
        raise ImageLimitError(f"image exceeds max bytes: {len(data)} > {max_bytes}")

    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            pixels = width * height
            if pixels > max_pixels:
                raise ImageLimitError(f"image exceeds max pixels: {pixels} > {max_pixels}")
            if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) > 1:
                raise ImageLimitError("animated images are not supported")

            normalized = ImageOps.exif_transpose(image).convert("RGB")
            width, height = normalized.size
            normalized_bytes = _to_png_bytes(normalized)
            return ImageAnalysis(
                width=width,
                height=height,
                sha256=sha256(data).hexdigest(),
                phash=str(imagehash.phash(normalized)),
                dhash=str(imagehash.dhash(normalized)),
                ahash=str(imagehash.average_hash(normalized)),
                normalized_bytes=normalized_bytes,
                normalized_sha256=sha256(normalized_bytes).hexdigest(),
            )
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ImageLimitError("image decode failed") from exc


def _to_png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
