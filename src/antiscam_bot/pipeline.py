from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image, UnidentifiedImageError

from antiscam_bot.attachments import AttachmentRejected, validate_attachment
from antiscam_bot.detectors import (
    BurstResult,
    BurstTracker,
    DetectorResult,
    FixtureHash,
    FixtureCandidate,
    detect_fixture_similarity,
    detect_ocr_terms,
    detect_qr_domains,
    detect_visible_urls,
)
from antiscam_bot.image_utils import ImageLimitError, analyze_image_bytes
from antiscam_bot.models import GuildConfig
from antiscam_bot.ocr import OcrResult
from antiscam_bot.qr import extract_domains
from antiscam_bot.scoring import (
    DetectorHealth,
    ModerationDecision,
    ScoreInput,
    aggregate_detector_results,
    decide_action,
)


@dataclass(frozen=True)
class AttachmentAnalysisResult:
    decision: ModerationDecision
    sha256: str = ""
    phash: str = ""
    dhash: str = ""
    ahash: str = ""
    ocr_text: str = ""
    extracted_urls: Iterable[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extracted_urls", tuple(self.extracted_urls))


def analyze_message_attachment(
    *,
    image_bytes: bytes,
    filename: str,
    content_type: str,
    size: int,
    guild_config: GuildConfig,
    ocr_engine: Any,
    qr_engine: Any,
    now: float,
    queue_overloaded: bool = False,
    fixture_hashes: Iterable[FixtureHash | FixtureCandidate] = (),
    burst_tracker: BurstTracker | None = None,
    extra_detector_results: Iterable[DetectorResult | BurstResult] = (),
    user_id: int | None = None,
    channel_id: int | None = None,
) -> ModerationDecision:
    return analyze_message_attachment_details(
        image_bytes=image_bytes,
        filename=filename,
        content_type=content_type,
        size=size,
        guild_config=guild_config,
        ocr_engine=ocr_engine,
        qr_engine=qr_engine,
        now=now,
        queue_overloaded=queue_overloaded,
        fixture_hashes=fixture_hashes,
        burst_tracker=burst_tracker,
        extra_detector_results=extra_detector_results,
        user_id=user_id,
        channel_id=channel_id,
    ).decision


def analyze_message_attachment_details(
    *,
    image_bytes: bytes,
    filename: str,
    content_type: str,
    size: int,
    guild_config: GuildConfig,
    ocr_engine: Any,
    qr_engine: Any,
    now: float,
    queue_overloaded: bool = False,
    fixture_hashes: Iterable[FixtureHash | FixtureCandidate] = (),
    burst_tracker: BurstTracker | None = None,
    extra_detector_results: Iterable[DetectorResult | BurstResult] = (),
    user_id: int | None = None,
    channel_id: int | None = None,
) -> AttachmentAnalysisResult:
    degraded_components: set[str] = {"queue"} if queue_overloaded else set()
    extra_reasons: set[str] = set()

    try:
        validate_attachment(
            filename=filename,
            content_type=content_type,
            size=size,
            max_bytes=guild_config.limits.max_image_bytes,
        )
        analysis = analyze_image_bytes(
            image_bytes,
            max_bytes=guild_config.limits.max_image_bytes,
            max_pixels=guild_config.limits.max_image_pixels,
        )
    except (AttachmentRejected, ImageLimitError):
        degraded_components.add("image_decoding")
        return AttachmentAnalysisResult(
            decision=_decide_with_extra_reasons(
                score_input=ScoreInput(
                    score=0,
                    content_signals=frozenset(),
                    metadata_reasons=frozenset(),
                    reasons=frozenset({"attachment_rejected"}),
                ),
                guild_config=guild_config,
                degraded_components=degraded_components,
            )
        )

    detector_results: list[DetectorResult | BurstResult] = [
        detect_fixture_similarity(
            sha256=analysis.sha256,
            phash=analysis.phash,
            fixture_hashes=fixture_hashes,
            max_hash_distance=guild_config.thresholds.max_phash_distance,
        )
    ]
    detector_results.extend(extra_detector_results)

    ocr_text = ""
    if guild_config.ocr.enabled:
        try:
            ocr_text = _extract_ocr_text(ocr_engine, analysis.normalized_bytes)
            detector_results.append(detect_ocr_terms(ocr_text))
            detector_results.append(detect_visible_urls(ocr_text))
        except Exception:
            degraded_components.add("ocr")
            extra_reasons.add("ocr_failed")

    qr_payloads: list[str] = []
    try:
        qr_payloads = list(qr_engine.decode(image_bytes))
        detector_results.append(detect_qr_domains(extract_domains(qr_payloads)))
    except Exception:
        degraded_components.add("qr")
        extra_reasons.add("qr_failed")

    if burst_tracker is not None and user_id is not None and channel_id is not None:
        detector_results.append(
            burst_tracker.record(
                guild_id=guild_config.guild_id,
                user_id=user_id,
                channel_id=channel_id,
                phash=analysis.phash,
                now=now,
            )
        )

    score_input = aggregate_detector_results(detector_results)
    if extra_reasons:
        score_input = ScoreInput(
            score=score_input.score,
            content_signals=score_input.content_signals,
            metadata_reasons=score_input.metadata_reasons,
            reasons=score_input.reasons | frozenset(extra_reasons),
            detector_names=score_input.detector_names,
        )

    decision = decide_action(
        score_input,
        guild_config,
        DetectorHealth(frozenset(degraded_components)),
    )
    return AttachmentAnalysisResult(
        decision=decision,
        sha256=analysis.sha256,
        phash=analysis.phash,
        dhash=analysis.dhash,
        ahash=analysis.ahash,
        ocr_text=ocr_text,
        extracted_urls=qr_payloads,
    )


def _extract_ocr_text(ocr_engine: Any, normalized_image_bytes: bytes) -> str:
    payload = _ocr_payload(normalized_image_bytes)
    raw = ocr_engine.extract_text(payload)
    return _normalize_ocr_output(raw)


def _ocr_payload(normalized_image_bytes: bytes) -> Any:
    try:
        with Image.open(BytesIO(normalized_image_bytes)) as image:
            image.load()
            return image.copy()
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
        return normalized_image_bytes


def _normalize_ocr_output(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, OcrResult):
        return raw.text
    if isinstance(raw, Iterable):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, OcrResult):
                parts.append(item.text)
            elif isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return " ".join(part for part in parts if part)
    return ""


def _decide_with_extra_reasons(
    *,
    score_input: ScoreInput,
    guild_config: GuildConfig,
    degraded_components: set[str],
) -> ModerationDecision:
    return decide_action(
        score_input,
        guild_config,
        DetectorHealth(frozenset(degraded_components)),
    )
