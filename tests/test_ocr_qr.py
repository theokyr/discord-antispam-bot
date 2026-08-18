from collections.abc import Iterable
from io import BytesIO
import os
from typing import get_type_hints

from PIL import Image
import pytest

from antiscam_bot.ocr import OcrEngine, OcrResult, PaddleOcrEngine, normalize_ocr_text
from antiscam_bot.qr import QrEngine, decode_qr_payloads, extract_domains


def _png_bytes() -> bytes:
    image = Image.new("RGB", (1, 1), "white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_normalize_ocr_text_collapses_noise():
    text = normalize_ocr_text("ELON\nMUSK  BTC   GIVEAWAY!!!")
    assert text == "elon musk btc giveaway"


def test_extract_domains_does_not_fetch_urls():
    domains = extract_domains(["https://musk-gives.example/path", "not a url"])
    assert domains == ["musk-gives.example"]


def test_extract_domains_normalizes_and_deduplicates_in_order():
    domains = extract_domains(
        [
            "https://MUSK-GIVES.example./first",
            "http://musk-gives.example/second",
            "https://elon.example:8443/path",
        ]
    )
    assert domains == ["musk-gives.example", "elon.example"]


def test_extract_domains_accepts_iterables():
    payloads = (
        payload
        for payload in (
            "https://MUSK-GIVES.example/path",
            "https://elon.example/path",
        )
    )

    assert extract_domains(payloads) == ["musk-gives.example", "elon.example"]
    assert get_type_hints(extract_domains)["payloads"] == Iterable[str]


def test_qr_decoder_returns_empty_for_non_qr_image():
    payloads = decode_qr_payloads(image_bytes=b"not an image")
    assert payloads == []


def test_qr_engine_uses_injected_decoder_locally():
    decoded_sizes = []

    class FakeDecoded:
        data = b"https://MUSK-GIVES.example/path"

    def fake_decoder(image):
        decoded_sizes.append(image.size)
        return [FakeDecoded(), "not a url"]

    engine = QrEngine(decoder_factory=lambda: fake_decoder)

    assert engine.preflight() is True
    assert engine.decode(_png_bytes()) == ["https://MUSK-GIVES.example/path", "not a url"]
    assert decoded_sizes == [(1, 1)]


def test_qr_engine_preflight_raises_when_decoder_is_missing():
    engine = QrEngine(decoder_factory=lambda: None)

    with pytest.raises(RuntimeError, match="QR decoder"):
        engine.preflight()


def test_qr_decode_wraps_decoder_import_failure():
    def failing_factory():
        raise ImportError("missing zbar")

    engine = QrEngine(decoder_factory=failing_factory)

    with pytest.raises(RuntimeError, match="QR decoder is unavailable") as exc_info:
        engine.decode(_png_bytes())

    assert isinstance(exc_info.value.__cause__, ImportError)


def test_qr_decode_propagates_decoder_runtime_failure():
    def crashing_decoder(image):
        raise RuntimeError("decoder crashed")

    engine = QrEngine(decoder_factory=lambda: crashing_decoder)

    with pytest.raises(RuntimeError, match="decoder crashed"):
        engine.decode(_png_bytes())


def test_paddleocr_import_is_lazy(monkeypatch):
    import builtins

    imported = []
    real_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracking_import)
    normalize_ocr_text("BTC giveaway")
    assert "paddleocr" not in imported


def test_base_ocr_engine_preflight_passes():
    assert OcrEngine().preflight() is True


def test_base_ocr_engine_extract_text_requires_implementation():
    with pytest.raises(NotImplementedError):
        OcrEngine().extract_text(b"image-bytes")


def test_paddle_ocr_preflight_constructs_lazy_client():
    factory_calls = []

    class FakePaddleClient:
        def ocr(self, image):
            return []

    def fake_factory():
        factory_calls.append("called")
        return FakePaddleClient()

    engine = PaddleOcrEngine(client_factory=fake_factory)

    assert engine.preflight() is True
    assert factory_calls == ["called"]
    assert engine.extract_text(b"image-bytes") == []
    assert factory_calls == ["called"]


def test_paddle_ocr_preflight_wraps_client_factory_failure():
    def fake_factory():
        raise RuntimeError("cache unavailable")

    engine = PaddleOcrEngine(client_factory=fake_factory)

    with pytest.raises(RuntimeError, match="PaddleOCR is unavailable") as exc_info:
        engine.preflight()

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_paddle_ocr_engine_uses_injected_factory_and_normalizes_results():
    factory_calls = []

    class FakePaddleClient:
        def ocr(self, image):
            assert image == b"image-bytes"
            return [
                [
                    [[0, 0], [10, 0], [10, 10], [0, 10]],
                    ("ELON\nMUSK  BTC   GIVEAWAY!!!", 0.93),
                ],
                [
                    [[12, 0], [20, 0], [20, 10], [12, 10]],
                    ("HTTPS://MUSK-GIVES.EXAMPLE", 0.81),
                ],
            ]

    def fake_factory():
        factory_calls.append("called")
        return FakePaddleClient()

    engine = PaddleOcrEngine(client_factory=fake_factory)

    results = engine.extract_text(b"image-bytes")

    assert factory_calls == ["called"]
    assert results == [
        OcrResult(text="elon musk btc giveaway", confidence=0.93, engine="paddleocr"),
        OcrResult(text="https musk gives example", confidence=0.81, engine="paddleocr"),
    ]


def test_paddle_ocr_engine_reuses_lazy_client():
    factory_calls = []

    class FakePaddleClient:
        def ocr(self, image):
            return []

    def fake_factory():
        factory_calls.append("called")
        return FakePaddleClient()

    engine = PaddleOcrEngine(client_factory=fake_factory)

    assert engine.extract_text(b"first") == []
    assert engine.extract_text(b"second") == []
    assert factory_calls == ["called"]


@pytest.mark.real_ocr
@pytest.mark.skipif(
    os.environ.get("ANTISCAM_REAL_OCR") != "1",
    reason="set ANTISCAM_REAL_OCR=1 to run the manual PaddleOCR smoke test",
)
def test_paddleocr_preflight_real_smoke():
    assert PaddleOcrEngine().preflight() is True
