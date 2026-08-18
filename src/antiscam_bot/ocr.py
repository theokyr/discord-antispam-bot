from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float
    engine: str


class OcrEngine:
    def preflight(self) -> bool:
        return True

    def extract_text(self, image: Any) -> list[OcrResult]:
        raise NotImplementedError


class PaddleOcrEngine(OcrEngine):
    def __init__(self, client_factory: Callable[[], Any] | None = None) -> None:
        self._client_factory = client_factory or _default_paddleocr_factory
        self._client: Any | None = None

    def preflight(self) -> bool:
        try:
            client = self._get_client()
        except Exception as exc:
            raise RuntimeError("PaddleOCR is unavailable") from exc

        if client is None:
            raise RuntimeError("PaddleOCR is unavailable")
        return True

    def extract_text(self, image: Any) -> list[OcrResult]:
        client = self._get_client()
        raw_results = client.ocr(image)
        results: list[OcrResult] = []

        for text, confidence in _iter_text_confidence(raw_results):
            normalized = normalize_ocr_text(text)
            if normalized:
                results.append(
                    OcrResult(
                        text=normalized,
                        confidence=confidence,
                        engine="paddleocr",
                    )
                )

        return results

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = self._client_factory()
        return self._client


def normalize_ocr_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", text.casefold())
    return " ".join(normalized.split())


def _default_paddleocr_factory() -> Any:
    paddleocr = _import_paddleocr()
    return paddleocr.PaddleOCR(use_angle_cls=True, lang="en")


def _import_paddleocr() -> Any:
    import paddleocr

    return paddleocr


def _iter_text_confidence(value: Any) -> Iterable[tuple[str, float]]:
    if isinstance(value, (list, tuple)):
        if (
            len(value) >= 2
            and isinstance(value[0], str)
            and isinstance(value[1], int | float)
        ):
            yield value[0], float(value[1])
            return

        for item in value:
            yield from _iter_text_confidence(item)
