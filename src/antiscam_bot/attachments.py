from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import PurePath


_ALLOWED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_ALLOWED_CONTENT_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


class AttachmentRejected(ValueError):
    pass


@dataclass(frozen=True)
class AttachmentInfo:
    filename: str
    content_type: str
    size: int
    extension: str


def validate_attachment(filename: str, content_type: str | None, size: int, max_bytes: int) -> AttachmentInfo:
    _validate_max_bytes(max_bytes)
    if size < 0:
        raise AttachmentRejected(f"attachment size cannot be negative: {size}")

    normalized_content_type = _normalize_content_type(content_type)
    if not normalized_content_type.startswith("image/"):
        raise AttachmentRejected(f"attachment mime is not an image: {content_type}")

    extension = PurePath(filename).suffix.lower()
    if extension not in _ALLOWED_EXTENSIONS:
        raise AttachmentRejected(f"attachment extension is not allowed: {extension or '<none>'}")

    if normalized_content_type not in _ALLOWED_CONTENT_TYPES:
        raise AttachmentRejected(f"attachment mime is not allowed: {content_type}")
    if size > max_bytes:
        raise AttachmentRejected(f"attachment exceeds max bytes: {size} > {max_bytes}")

    return AttachmentInfo(
        filename=filename,
        content_type=normalized_content_type,
        size=size,
        extension=extension,
    )


async def download_attachment_bytes(
    fetcher: Callable[[], Awaitable[bytes]],
    *,
    timeout_seconds: float,
    max_bytes: int,
    declared_size: int | None = None,
) -> bytes:
    _validate_max_bytes(max_bytes)
    if timeout_seconds <= 0:
        raise AttachmentRejected(f"timeout_seconds must be positive: {timeout_seconds}")
    if declared_size is not None:
        if declared_size < 0:
            raise AttachmentRejected(f"attachment declared size cannot be negative: {declared_size}")
        if declared_size > max_bytes:
            raise AttachmentRejected(f"attachment exceeds max bytes: {declared_size} > {max_bytes}")

    try:
        data = await asyncio.wait_for(fetcher(), timeout=timeout_seconds)
    except TimeoutError as exc:
        raise AttachmentRejected(f"attachment download timeout after {timeout_seconds} seconds") from exc
    except AttachmentRejected:
        raise
    except Exception as exc:
        raise AttachmentRejected("attachment download failed") from exc

    if not isinstance(data, bytes):
        raise AttachmentRejected("attachment download did not return bytes")
    if len(data) > max_bytes:
        raise AttachmentRejected(f"attachment exceeds max bytes: {len(data)} > {max_bytes}")
    return data


def _normalize_content_type(content_type: str | None) -> str:
    if content_type is None:
        raise AttachmentRejected("attachment mime is missing")
    return content_type.split(";", 1)[0].strip().lower()


def _validate_max_bytes(max_bytes: int) -> None:
    if max_bytes <= 0:
        raise AttachmentRejected(f"max_bytes must be positive: {max_bytes}")
