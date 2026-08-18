from hashlib import sha256
from io import BytesIO

from PIL import Image

from antiscam_bot.detectors import BurstTracker, ContentSignal, FixtureHash
from antiscam_bot.pipeline import analyze_message_attachment


def _png(color="white") -> bytes:
    image = Image.new("RGB", (80, 40), color)
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class FakeOcr:
    def extract_text(self, image):
        return "Elon Musk BTC giveaway double your crypto"


class FakeQr:
    def decode(self, image_bytes):
        return ["https://musk-gives.example"]


class EmptyOcr:
    def extract_text(self, image):
        return ""


class CryptoOnlyOcr:
    def extract_text(self, image):
        return "BTC giveaway"


class EmptyQr:
    def decode(self, image_bytes):
        return []


class FailingOcr:
    def extract_text(self, image):
        raise RuntimeError("ocr failed")


class FailingQr:
    def decode(self, image_bytes):
        raise RuntimeError("qr failed")


def test_pipeline_returns_ban_decision_for_ocr_plus_qr(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True),
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=100,
    )

    assert decision.action == "ban_delete_log"
    assert "qr_suspicious_domain" in decision.reasons
    assert "ocr_terms" in decision.detector_names


def test_pipeline_queue_overload_caps_to_log(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True),
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=100,
        queue_overloaded=True,
    )

    assert decision.action == "log"
    assert "queue" in decision.degraded_components


def test_pipeline_rejects_invalid_attachment_without_raising(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=b"not an image",
        filename="scam.txt",
        content_type="text/plain",
        size=12,
        guild_config=make_guild_config(production=True),
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=100,
    )

    assert decision.action == "none"
    assert "attachment_rejected" in decision.reasons
    assert "image_decoding" in decision.degraded_components


def test_pipeline_ocr_failure_records_degraded_reason(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True),
        ocr_engine=FailingOcr(),
        qr_engine=FakeQr(),
        now=100,
    )

    assert decision.action == "none"
    assert "ocr" in decision.degraded_components
    assert "ocr_failed" in decision.reasons


def test_pipeline_skips_ocr_when_disabled(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True, ocr_enabled=False),
        ocr_engine=FailingOcr(),
        qr_engine=FakeQr(),
        now=100,
    )

    assert "ocr" not in decision.degraded_components
    assert "ocr_failed" not in decision.reasons
    assert "ocr_terms" not in decision.detector_names


def test_pipeline_qr_failure_degrades_and_caps_to_log(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True),
        ocr_engine=FakeOcr(),
        qr_engine=FailingQr(),
        now=100,
    )

    assert decision.action == "log"
    assert "qr" in decision.degraded_components
    assert "qr_failed" in decision.reasons


def test_qr_payload_does_not_double_count_as_visible_url(make_guild_config):
    decision = analyze_message_attachment(
        image_bytes=_png(),
        filename="scam.png",
        content_type="image/png",
        size=100,
        guild_config=make_guild_config(production=True),
        ocr_engine=EmptyOcr(),
        qr_engine=FakeQr(),
        now=100,
    )

    assert decision.content_signals == frozenset({ContentSignal.QR_SUSPICIOUS_DOMAIN})
    assert decision.action == "none"


def test_exact_fixture_can_delete_log_when_ocr_is_degraded(make_guild_config):
    image_bytes = _png()
    decision = analyze_message_attachment(
        image_bytes=image_bytes,
        filename="scam.png",
        content_type="image/png",
        size=len(image_bytes),
        guild_config=make_guild_config(production=True),
        ocr_engine=FailingOcr(),
        qr_engine=EmptyQr(),
        now=100,
        fixture_hashes=[FixtureHash(sha256=sha256(image_bytes).hexdigest(), phash="0")],
    )

    assert decision.action == "delete_log"
    assert "exact_fixture_match" in decision.reasons


def test_burst_metadata_with_single_content_signal_logs_but_does_not_ban(make_guild_config):
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)
    image_bytes = _png("red")
    guild = make_guild_config(production=True)

    for channel_id in (10, 11):
        analyze_message_attachment(
            image_bytes=image_bytes,
            filename="scam.png",
            content_type="image/png",
            size=len(image_bytes),
            guild_config=guild,
            ocr_engine=EmptyOcr(),
            qr_engine=EmptyQr(),
            now=100 + channel_id,
            burst_tracker=tracker,
            user_id=99,
            channel_id=channel_id,
        )

    decision = analyze_message_attachment(
        image_bytes=image_bytes,
        filename="scam.png",
        content_type="image/png",
        size=len(image_bytes),
        guild_config=guild,
        ocr_engine=CryptoOnlyOcr(),
        qr_engine=EmptyQr(),
        now=125,
        burst_tracker=tracker,
        user_id=99,
        channel_id=12,
    )

    assert decision.action == "log"
    assert decision.score == 55
    assert "burst_same_image_three_channels" in decision.metadata_reasons
    assert "burst_same_image_three_channels" in decision.reasons
