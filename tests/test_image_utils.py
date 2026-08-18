from io import BytesIO
import hashlib

from PIL import Image, features
import pytest

from antiscam_bot import image_utils
from antiscam_bot.image_utils import ImageLimitError, analyze_image_bytes


def _image_bytes(
    color: str = "white",
    *,
    size: tuple[int, int] = (64, 64),
    image_format: str = "PNG",
    exif: bytes | None = None,
) -> bytes:
    image = Image.new("RGB", size, color)
    output = BytesIO()
    save_kwargs = {"format": image_format}
    if exif is not None:
        save_kwargs["exif"] = exif
    image.save(output, **save_kwargs)
    return output.getvalue()


def _png(color: str = "white", *, size: tuple[int, int] = (64, 64)) -> bytes:
    return _image_bytes(color, size=size, image_format="PNG")


def _animated_gif() -> bytes:
    first = Image.new("RGB", (64, 64), "white")
    second = Image.new("RGB", (64, 64), "black")
    output = BytesIO()
    first.save(output, format="GIF", save_all=True, append_images=[second])
    return output.getvalue()


def _animated_webp() -> bytes:
    first = Image.new("RGB", (64, 64), "white")
    second = Image.new("RGB", (64, 64), "black")
    output = BytesIO()
    first.save(output, format="WEBP", save_all=True, append_images=[second])
    return output.getvalue()


def test_analyze_image_bytes_returns_hashes_and_dimensions():
    data = _png()

    result = analyze_image_bytes(data, max_bytes=1_000_000, max_pixels=1_000_000)

    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.phash
    assert result.dhash
    assert result.ahash
    assert result.width == 64
    assert result.height == 64


def test_rejects_oversized_bytes():
    with pytest.raises(ImageLimitError, match="bytes"):
        analyze_image_bytes(_png(), max_bytes=10, max_pixels=1_000_000)


def test_rejects_oversized_pixels():
    with pytest.raises(ImageLimitError, match="pixels"):
        analyze_image_bytes(_png(size=(64, 64)), max_bytes=1_000_000, max_pixels=4_095)


def test_rejects_oversized_pixels_before_transpose(monkeypatch):
    def fail_if_called(image):
        raise AssertionError("transpose should not run for oversized images")

    monkeypatch.setattr(image_utils.ImageOps, "exif_transpose", fail_if_called)

    with pytest.raises(ImageLimitError, match="pixels"):
        analyze_image_bytes(_png(size=(64, 64)), max_bytes=1_000_000, max_pixels=4_095)


def test_rejects_animated_images():
    with pytest.raises(ImageLimitError, match="animated"):
        analyze_image_bytes(_animated_gif(), max_bytes=1_000_000, max_pixels=1_000_000)


@pytest.mark.skipif(not features.check("webp"), reason="Pillow WebP support unavailable")
def test_rejects_animated_webp_images():
    with pytest.raises(ImageLimitError, match="animated"):
        analyze_image_bytes(_animated_webp(), max_bytes=1_000_000, max_pixels=1_000_000)


def test_rejects_corrupt_image_bytes():
    with pytest.raises(ImageLimitError, match="decode"):
        analyze_image_bytes(b"not an image", max_bytes=1_000_000, max_pixels=1_000_000)


def test_perceptual_hashes_are_deterministic():
    data = _png("navy")

    first = analyze_image_bytes(data, max_bytes=1_000_000, max_pixels=1_000_000)
    second = analyze_image_bytes(data, max_bytes=1_000_000, max_pixels=1_000_000)

    assert second.phash == first.phash
    assert second.dhash == first.dhash
    assert second.ahash == first.ahash
    assert second.normalized_bytes == first.normalized_bytes
    assert second.normalized_sha256 == first.normalized_sha256


def test_normalized_bytes_are_png_without_exif_metadata():
    exif = Image.Exif()
    exif[0x010E] = "moderation fixture description"
    data = _image_bytes("white", image_format="JPEG", exif=exif.tobytes())

    result = analyze_image_bytes(data, max_bytes=1_000_000, max_pixels=1_000_000)
    normalized = Image.open(BytesIO(result.normalized_bytes))

    assert normalized.format == "PNG"
    assert normalized.size == (64, 64)
    assert "exif" not in normalized.info
    assert b"moderation fixture description" not in result.normalized_bytes
    assert result.normalized_sha256 == hashlib.sha256(result.normalized_bytes).hexdigest()
