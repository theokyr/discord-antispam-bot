from __future__ import annotations

from collections.abc import Callable, Iterable
from io import BytesIO
from typing import Any
from urllib.parse import urlparse


class QrEngine:
    def __init__(
        self,
        decoder_factory: Callable[[], Callable[[Any], Iterable[Any]] | None] | None = None,
    ) -> None:
        self._decoder_factory = decoder_factory or _default_decoder_factory
        self._decoder: Callable[[Any], Iterable[Any]] | None = None

    def preflight(self) -> bool:
        self._require_decoder()
        return True

    def decode(self, image_bytes: bytes) -> list[str]:
        from PIL import Image, UnidentifiedImageError

        try:
            image = Image.open(BytesIO(image_bytes))
        except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
            return []

        with image:
            try:
                image.load()
            except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
                return []

            decoder = self._require_decoder()
            decoded = decoder(image)

        payloads: list[str] = []
        for item in decoded:
            payload = _payload_text(item)
            if payload:
                payloads.append(payload)
        return payloads

    def _get_decoder(self) -> Callable[[Any], Iterable[Any]] | None:
        if self._decoder is None:
            self._decoder = self._decoder_factory()
        return self._decoder

    def _require_decoder(self) -> Callable[[Any], Iterable[Any]]:
        try:
            decoder = self._get_decoder()
        except ImportError as exc:
            raise RuntimeError("QR decoder is unavailable") from exc

        if decoder is None:
            raise RuntimeError("QR decoder is unavailable")
        return decoder


def decode_qr_payloads(image_bytes: bytes) -> list[str]:
    return QrEngine().decode(image_bytes)


def extract_domains(payloads: Iterable[str]) -> list[str]:
    domains: list[str] = []
    seen: set[str] = set()

    for payload in payloads:
        try:
            parsed = urlparse(payload)
            hostname = parsed.hostname
        except ValueError:
            continue

        if hostname is None:
            continue

        domain = hostname.casefold().rstrip(".")
        if domain and domain not in seen:
            seen.add(domain)
            domains.append(domain)

    return domains


def _default_decoder_factory() -> Callable[[Any], Iterable[Any]]:
    from pyzbar.pyzbar import decode

    return decode


def _payload_text(item: Any) -> str:
    data = getattr(item, "data", item)
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="ignore").strip()
    if isinstance(data, str):
        return data.strip()
    return ""
