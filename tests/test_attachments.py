import asyncio

import pytest

from antiscam_bot.attachments import AttachmentRejected, download_attachment_bytes, validate_attachment


def test_rejects_non_image_mime():
    with pytest.raises(AttachmentRejected, match="mime"):
        validate_attachment(filename="payload.exe", content_type="application/octet-stream", size=100, max_bytes=1_000)


def test_rejects_bad_extension_even_with_image_mime():
    with pytest.raises(AttachmentRejected, match="extension"):
        validate_attachment(filename="payload.exe", content_type="image/png", size=100, max_bytes=1_000)


def test_rejects_disallowed_image_mime_even_with_allowed_extension():
    with pytest.raises(AttachmentRejected, match="mime"):
        validate_attachment(filename="proof.png", content_type="image/svg+xml", size=100, max_bytes=1_000)


def test_accepts_png_under_limit():
    result = validate_attachment(filename="proof.png", content_type="image/png", size=100, max_bytes=1_000)
    assert result.extension == ".png"


def test_normalizes_extension_case_and_mime_parameters():
    result = validate_attachment(
        filename="Proof.PNG",
        content_type="IMAGE/PNG; charset=binary",
        size=100,
        max_bytes=1_000,
    )

    assert result.content_type == "image/png"
    assert result.extension == ".png"


def test_rejects_metadata_size_over_limit():
    with pytest.raises(AttachmentRejected, match="bytes"):
        validate_attachment(filename="proof.png", content_type="image/png", size=1_001, max_bytes=1_000)


def test_rejects_negative_metadata_size():
    with pytest.raises(AttachmentRejected, match="size"):
        validate_attachment(filename="proof.png", content_type="image/png", size=-1, max_bytes=1_000)


def test_rejects_non_positive_metadata_max_bytes():
    with pytest.raises(AttachmentRejected, match="max_bytes"):
        validate_attachment(filename="proof.png", content_type="image/png", size=0, max_bytes=0)


def test_download_attachment_bytes_returns_fetcher_bytes():
    async def fetcher():
        return b"image bytes"

    result = asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=100))

    assert result == b"image bytes"


def test_download_attachment_bytes_rejects_declared_oversize_before_fetching():
    called = False

    async def fetch():
        return b"image bytes"

    def fetcher():
        nonlocal called
        called = True
        return fetch()

    with pytest.raises(AttachmentRejected, match="bytes"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=100, declared_size=101))
    assert called is False


def test_download_attachment_bytes_rejects_negative_declared_size_before_fetching():
    called = False

    async def fetch():
        return b"image bytes"

    def fetcher():
        nonlocal called
        called = True
        return fetch()

    with pytest.raises(AttachmentRejected, match="size"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=100, declared_size=-1))
    assert called is False


def test_download_attachment_bytes_rejects_non_positive_max_bytes_before_fetching():
    called = False

    async def fetch():
        return b""

    def fetcher():
        nonlocal called
        called = True
        return fetch()

    with pytest.raises(AttachmentRejected, match="max_bytes"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=0))
    assert called is False


def test_download_attachment_bytes_rejects_non_positive_timeout_before_fetching():
    called = False

    async def fetch():
        return b"image bytes"

    def fetcher():
        nonlocal called
        called = True
        return fetch()

    with pytest.raises(AttachmentRejected, match="timeout_seconds"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=0, max_bytes=100))
    assert called is False


def test_download_attachment_bytes_rejects_oversized_result():
    async def fetcher():
        return b"x" * 101

    with pytest.raises(AttachmentRejected, match="bytes"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=100))


def test_download_attachment_bytes_wraps_fetcher_errors():
    async def fetcher():
        raise RuntimeError("discord fetch failed")

    with pytest.raises(AttachmentRejected, match="download"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=1, max_bytes=100))


def test_download_attachment_bytes_wraps_timeout():
    async def fetcher():
        await asyncio.Event().wait()

    with pytest.raises(AttachmentRejected, match="timeout"):
        asyncio.run(download_attachment_bytes(fetcher, timeout_seconds=0.001, max_bytes=100))
