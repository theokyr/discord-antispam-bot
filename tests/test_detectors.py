import time

import pytest

from antiscam_bot.detectors import (
    BurstTracker,
    BurstResult,
    ContentSignal,
    DetectorResult,
    FixtureCandidate,
    MessageBurstTracker,
    detect_fixture_similarity,
    detect_ocr_terms,
    detect_qr_domains,
    detect_visible_urls,
)


VALID_SHA256 = "a" * 64
OTHER_VALID_SHA256 = "b" * 64


def _detector_result_with_signals(content_signals):
    return DetectorResult(
        score=1,
        reasons=frozenset({"reason"}),
        content_signals=content_signals,
        detector_names=frozenset({"test"}),
    )


def _burst_result_with_signals(content_signals):
    return BurstResult(
        matched=True,
        score=20,
        reasons=frozenset({"burst"}),
        content_signals=content_signals,
        detector_names=frozenset({"burst_tracker"}),
        channel_ids=frozenset({10, 11, 12}),
        metadata_reasons=frozenset({"burst"}),
    )


def test_content_signal_includes_required_content_and_metadata_values():
    assert ContentSignal.EXACT_FIXTURE_MATCH.value == "exact_fixture_match"
    assert ContentSignal.ORB_VERIFIED_NEAR_FIXTURE.value == "orb_verified_near_fixture"
    assert ContentSignal.OCR_BRAND_IMPERSONATION.value == "ocr_brand_impersonation"
    assert ContentSignal.OCR_CRYPTO_GIVEAWAY.value == "ocr_crypto_giveaway"
    assert ContentSignal.OCR_URGENCY_FEE_PROMO.value == "ocr_urgency_fee_promo"
    assert ContentSignal.QR_SUSPICIOUS_DOMAIN.value == "qr_suspicious_domain"
    assert ContentSignal.VISIBLE_SUSPICIOUS_URL.value == "visible_suspicious_url"
    assert ContentSignal.METADATA_BURST.value == "metadata_burst"
    assert ContentSignal.METADATA_ACCOUNT.value == "metadata_account"


@pytest.mark.parametrize(
    "metadata_signal",
    [
        ContentSignal.METADATA_BURST,
        ContentSignal.METADATA_ACCOUNT,
        ContentSignal.METADATA_MESSAGE,
        ContentSignal.METADATA_ATTACHMENT,
    ],
)
def test_detector_result_rejects_metadata_only_content_signals(metadata_signal):
    with pytest.raises(ValueError, match="metadata-only"):
        DetectorResult(
            score=1,
            reasons=frozenset({"metadata"}),
            content_signals=frozenset({metadata_signal}),
            detector_names=frozenset({"test"}),
        )


def test_burst_result_rejects_metadata_only_content_signals():
    with pytest.raises(ValueError, match="metadata-only"):
        BurstResult(
            matched=True,
            score=20,
            reasons=frozenset({"burst"}),
            content_signals=frozenset({ContentSignal.METADATA_BURST}),
            detector_names=frozenset({"burst_tracker"}),
            channel_ids=frozenset({10, 11, 12}),
            metadata_reasons=frozenset({"burst"}),
        )


@pytest.mark.parametrize(
    "make_result",
    [_detector_result_with_signals, _burst_result_with_signals],
    ids=["detector", "burst"],
)
def test_result_coerces_known_content_signal_strings(make_result):
    result = make_result({"ocr_crypto_giveaway"})
    signal = next(iter(result.content_signals))

    assert result.content_signals == frozenset({ContentSignal.OCR_CRYPTO_GIVEAWAY})
    assert signal is ContentSignal.OCR_CRYPTO_GIVEAWAY


@pytest.mark.parametrize(
    "make_result",
    [_detector_result_with_signals, _burst_result_with_signals],
    ids=["detector", "burst"],
)
def test_result_rejects_unknown_content_signal_strings(make_result):
    with pytest.raises(ValueError, match="unknown content signal"):
        make_result({"synthetic_content"})


@pytest.mark.parametrize(
    "make_result",
    [_detector_result_with_signals, _burst_result_with_signals],
    ids=["detector", "burst"],
)
def test_result_rejects_metadata_only_content_signal_strings(make_result):
    with pytest.raises(ValueError, match="metadata-only"):
        make_result({"metadata_burst"})


def test_detector_result_owns_immutable_collection_copies():
    reasons = {"reason"}
    content_signals = {ContentSignal.OCR_CRYPTO_GIVEAWAY}
    detector_names = {"ocr_terms"}

    result = DetectorResult(
        score=1,
        reasons=reasons,
        content_signals=content_signals,
        detector_names=detector_names,
    )

    reasons.add("mutated")
    content_signals.add(ContentSignal.METADATA_BURST)
    detector_names.add("mutated")

    assert result.reasons == frozenset({"reason"})
    assert result.content_signals == frozenset({ContentSignal.OCR_CRYPTO_GIVEAWAY})
    assert result.detector_names == frozenset({"ocr_terms"})


def test_burst_result_owns_immutable_collection_copies():
    reasons = {"burst"}
    content_signals = set()
    detector_names = {"burst_tracker"}
    channel_ids = {10, 11, 12}
    metadata_reasons = {"burst"}

    result = BurstResult(
        matched=True,
        score=20,
        reasons=reasons,
        content_signals=content_signals,
        detector_names=detector_names,
        channel_ids=channel_ids,
        metadata_reasons=metadata_reasons,
    )

    reasons.add("mutated")
    content_signals.add(ContentSignal.METADATA_BURST)
    detector_names.add("mutated")
    channel_ids.add(13)
    metadata_reasons.add("mutated")

    assert result.reasons == frozenset({"burst"})
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset({"burst_tracker"})
    assert result.channel_ids == frozenset({10, 11, 12})
    assert result.metadata_reasons == frozenset({"burst"})


@pytest.mark.parametrize("score", [-1, 101])
def test_detector_result_rejects_score_out_of_range(score):
    with pytest.raises(ValueError, match="score"):
        DetectorResult(
            score=score,
            reasons=frozenset(),
            content_signals=frozenset(),
            detector_names=frozenset(),
        )


@pytest.mark.parametrize("score", [1.5, True, float("nan")])
def test_detector_result_rejects_non_integer_scores(score):
    with pytest.raises(ValueError, match="score"):
        DetectorResult(
            score=score,
            reasons=frozenset(),
            content_signals=frozenset(),
            detector_names=frozenset(),
        )


@pytest.mark.parametrize("score", [-1, 101])
def test_burst_result_rejects_score_out_of_range(score):
    with pytest.raises(ValueError, match="score"):
        BurstResult(
            matched=False,
            score=score,
            reasons=frozenset(),
            content_signals=frozenset(),
            detector_names=frozenset(),
            channel_ids=frozenset(),
            metadata_reasons=frozenset(),
        )


@pytest.mark.parametrize("score", [1.5, True, float("nan")])
def test_burst_result_rejects_non_integer_scores(score):
    with pytest.raises(ValueError, match="score"):
        BurstResult(
            matched=False,
            score=score,
            reasons=frozenset(),
            content_signals=frozenset(),
            detector_names=frozenset(),
            channel_ids=frozenset(),
            metadata_reasons=frozenset(),
        )


def test_ocr_detector_emits_crypto_giveaway_content_signals():
    result = detect_ocr_terms("Elon Musk official BTC giveaway double your crypto")

    assert "brand_impersonation" in result.reasons
    assert "crypto_giveaway" in result.reasons
    assert ContentSignal.OCR_BRAND_IMPERSONATION in result.content_signals
    assert ContentSignal.OCR_CRYPTO_GIVEAWAY in result.content_signals
    assert "ocr_terms" in result.detector_names
    assert result.score > 0


def test_ocr_detector_emits_urgency_fee_promo_signal():
    result = detect_ocr_terms("Use promo code FAST before it expires. Activation fee required.")

    assert "urgency_fee_promo" in result.reasons
    assert ContentSignal.OCR_URGENCY_FEE_PROMO in result.content_signals


def test_qr_detector_flags_configured_suspicious_domains():
    result = detect_qr_domains(
        ["promo.musk-gives.example", "example.com"],
        suspicious_domains={"musk-gives.example"},
    )

    assert result.reasons == frozenset({"qr_suspicious_domain"})
    assert result.content_signals == frozenset({ContentSignal.QR_SUSPICIOUS_DOMAIN})
    assert result.detector_names == frozenset({"qr_domains"})
    assert result.score > 0


def test_visible_url_detector_extracts_urls_and_flags_suspicious_domains():
    result = detect_visible_urls(
        ["Claim now: https://Tesla-BTC.example./promo?code=fast"],
        suspicious_domains={"tesla-btc.example"},
    )

    assert "visible_suspicious_url" in result.reasons
    assert ContentSignal.VISIBLE_SUSPICIOUS_URL in result.content_signals
    assert result.detector_names == frozenset({"visible_urls"})


def test_visible_url_detector_flags_bare_suspicious_domain_paths():
    result = detect_visible_urls(
        ["Claim now at tesla-btc.example/promo"],
        suspicious_domains={"tesla-btc.example"},
    )

    assert "visible_suspicious_url" in result.reasons
    assert ContentSignal.VISIBLE_SUSPICIOUS_URL in result.content_signals
    assert result.detector_names == frozenset({"visible_urls"})


def test_visible_url_detector_does_not_flag_suffix_attack_bare_domain():
    result = detect_visible_urls(
        ["Ignore not-tesla-btc.example/promo"],
        suspicious_domains={"tesla-btc.example"},
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()


def test_fixture_similarity_flags_exact_sha256_match():
    result = detect_fixture_similarity(
        sha256=VALID_SHA256,
        phash="0000",
        fixture_hashes=[{"sha256": VALID_SHA256, "phash": "ffff"}],
        max_hash_distance=0,
    )

    assert result.reasons == frozenset({"exact_fixture_match"})
    assert result.content_signals == frozenset({ContentSignal.EXACT_FIXTURE_MATCH})
    assert result.detector_names == frozenset({"fixture_similarity"})
    assert result.score > 0


@pytest.mark.parametrize("sha256", ["", "abc123", "g" * 64])
def test_fixture_similarity_ignores_malformed_sha256_exact_matches(sha256):
    result = detect_fixture_similarity(
        sha256=sha256,
        phash="0000",
        fixture_hashes=[{"sha256": sha256, "phash": "ffff"}],
        max_hash_distance=0,
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()
    assert result.score == 0


def test_fixture_similarity_requires_orb_verification_for_near_match_signal():
    result = detect_fixture_similarity(
        sha256=OTHER_VALID_SHA256,
        phash="000f",
        fixture_hashes=[FixtureCandidate(sha256="abc123", phash="0000")],
        max_hash_distance=4,
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()
    assert result.score == 0


def test_fixture_similarity_ignores_fixture_level_orb_metadata_for_near_match():
    result = detect_fixture_similarity(
        sha256=OTHER_VALID_SHA256,
        phash="000f",
        fixture_hashes=[{"sha256": "abc123", "phash": "0000", "orb_verified": True}],
        max_hash_distance=4,
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()
    assert result.score == 0


@pytest.mark.parametrize("orb_verified_match", [1, object(), "true"])
def test_fixture_similarity_ignores_non_bool_mapping_orb_evidence(orb_verified_match):
    result = detect_fixture_similarity(
        sha256=OTHER_VALID_SHA256,
        phash="000f",
        fixture_hashes=[
            {
                "sha256": "abc123",
                "phash": "0000",
                "orb_verified_match": orb_verified_match,
            }
        ],
        max_hash_distance=4,
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()
    assert result.score == 0


def test_fixture_similarity_ignores_non_bool_candidate_orb_evidence():
    result = detect_fixture_similarity(
        sha256=OTHER_VALID_SHA256,
        phash="000f",
        fixture_hashes=[
            FixtureCandidate(
                sha256="abc123",
                phash="0000",
                orb_verified_match=1,
            )
        ],
        max_hash_distance=4,
    )

    assert result.reasons == frozenset()
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()
    assert result.score == 0


def test_fixture_similarity_flags_orb_verified_near_fixture():
    result = detect_fixture_similarity(
        sha256=OTHER_VALID_SHA256,
        phash="000f",
        fixture_hashes=[
            FixtureCandidate(
                sha256="abc123",
                phash="0000",
                orb_verified_match=True,
            )
        ],
        max_hash_distance=4,
    )

    assert result.reasons == frozenset({"near_fixture_phash"})
    assert result.content_signals == frozenset({ContentSignal.ORB_VERIFIED_NEAR_FIXTURE})
    assert result.detector_names == frozenset({"fixture_similarity"})


def test_burst_tracker_flags_three_channels_in_window():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    assert (
        tracker.record(guild_id=100, user_id=1, channel_id=10, phash="aaaa", now=100).matched
        is False
    )
    assert (
        tracker.record(guild_id=100, user_id=1, channel_id=11, phash="aaaa", now=110).matched
        is False
    )
    result = tracker.record(guild_id=100, user_id=1, channel_id=12, phash="aaaa", now=120)

    assert result.matched is True
    assert result.channel_ids == frozenset({10, 11, 12})
    assert result.reasons == frozenset({"burst_same_image_three_channels"})
    assert result.metadata_reasons == frozenset({"burst_same_image_three_channels"})
    assert result.score > 0
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset({"burst_tracker"})


def test_burst_tracker_ignores_old_events_and_other_users():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    tracker.record(guild_id=100, user_id=1, channel_id=10, phash="aaaa", now=100)
    tracker.record(guild_id=100, user_id=1, channel_id=11, phash="aaaa", now=110)
    tracker.record(guild_id=100, user_id=2, channel_id=12, phash="aaaa", now=115)
    result = tracker.record(guild_id=100, user_id=1, channel_id=12, phash="aaaa", now=131)

    assert result.matched is False
    assert result.channel_ids == frozenset({11, 12})
    assert result.metadata_reasons == frozenset()
    assert result.score == 0
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset()


def test_burst_tracker_uses_hash_distance_for_similar_images():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=1)

    tracker.record(guild_id=100, user_id=1, channel_id=10, phash="0000", now=100)
    tracker.record(guild_id=100, user_id=1, channel_id=11, phash="0001", now=110)
    result = tracker.record(guild_id=100, user_id=1, channel_id=12, phash="0001", now=120)

    assert result.matched is True
    assert result.channel_ids == frozenset({10, 11, 12})


def test_burst_tracker_scopes_state_by_guild():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    tracker.record(guild_id=100, user_id=1, channel_id=10, phash="aaaa", now=100)
    tracker.record(guild_id=100, user_id=1, channel_id=11, phash="aaaa", now=110)
    other_guild = tracker.record(
        guild_id=200,
        user_id=1,
        channel_id=12,
        phash="aaaa",
        now=120,
    )
    same_guild = tracker.record(guild_id=100, user_id=1, channel_id=12, phash="aaaa", now=120)

    assert other_guild.matched is False
    assert other_guild.channel_ids == frozenset({12})
    assert same_guild.matched is True
    assert same_guild.channel_ids == frozenset({10, 11, 12})


def test_burst_tracker_requires_guild_id():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    with pytest.raises(TypeError):
        tracker.record(user_id=1, channel_id=10, phash="aaaa", now=100)


@pytest.mark.parametrize("guild_id", [None, True, 0, -1])
def test_burst_tracker_rejects_invalid_guild_ids(guild_id):
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    with pytest.raises(ValueError, match="guild_id"):
        tracker.record(guild_id=guild_id, user_id=1, channel_id=10, phash="aaaa", now=100)


def test_burst_tracker_rejects_invalid_user_id():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    with pytest.raises(ValueError, match="user_id"):
        tracker.record(guild_id=100, user_id=True, channel_id=10, phash="aaaa", now=100)


def test_burst_tracker_rejects_invalid_channel_id():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    with pytest.raises(ValueError, match="channel_id"):
        tracker.record(guild_id=100, user_id=1, channel_id=0, phash="aaaa", now=100)


def test_burst_tracker_evicts_stale_user_state():
    tracker = BurstTracker(window_seconds=30, channel_count=3, max_hash_distance=0)

    tracker.record(guild_id=100, user_id=1, channel_id=10, phash="aaaa", now=100)
    tracker.record(guild_id=100, user_id=2, channel_id=20, phash="bbbb", now=131)

    assert (100, 1) not in tracker._events_by_scope
    assert (100, 2) in tracker._events_by_scope


def test_message_burst_tracker_flags_same_link_content_across_channels():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)
    content = "Claim now https://example.com/drop"

    tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=10,
        content=content,
        has_attachment=False,
        now=100,
    )
    tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=11,
        content=" claim NOW   https://example.com/drop ",
        has_attachment=False,
        now=110,
    )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content=content,
        has_attachment=False,
        now=120,
    )

    assert result.matched is True
    assert result.channel_ids == frozenset({10, 11, 12})
    assert result.reasons == frozenset({"burst_same_content_link_or_attachment_three_channels"})
    assert result.metadata_reasons == result.reasons
    assert result.content_signals == frozenset()
    assert result.detector_names == frozenset({"message_burst_tracker"})
    assert result.score >= 50


def test_message_burst_tracker_flags_same_attachment_caption_across_channels():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)

    for channel_id in (10, 11):
        tracker.record(
            guild_id=100,
            user_id=1,
            channel_id=channel_id,
            content="same caption",
            has_attachment=True,
            now=100 + channel_id,
        )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content="Same caption",
        has_attachment=True,
        now=120,
    )

    assert result.matched is True
    assert result.channel_ids == frozenset({10, 11, 12})


def test_message_burst_tracker_ignores_content_without_link_or_attachment():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)

    for channel_id in (10, 11):
        tracker.record(
            guild_id=100,
            user_id=1,
            channel_id=channel_id,
            content="ordinary repeated text",
            has_attachment=False,
            now=100 + channel_id,
        )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content="ordinary repeated text",
        has_attachment=False,
        now=120,
    )

    assert result.matched is False
    assert result.score == 0
    assert result.detector_names == frozenset()


def test_message_burst_tracker_ignores_empty_attachment_content():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)

    for channel_id in (10, 11):
        tracker.record(
            guild_id=100,
            user_id=1,
            channel_id=channel_id,
            content="",
            has_attachment=True,
            now=100 + channel_id,
        )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content=" ",
        has_attachment=True,
        now=120,
    )

    assert result.matched is False
    assert result.score == 0


def test_message_burst_tracker_scopes_by_guild_user_and_content():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)
    content = "Claim https://example.com/drop"

    tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=10,
        content=content,
        has_attachment=False,
        now=100,
    )
    tracker.record(
        guild_id=100,
        user_id=2,
        channel_id=11,
        content=content,
        has_attachment=False,
        now=110,
    )
    tracker.record(
        guild_id=200,
        user_id=1,
        channel_id=12,
        content=content,
        has_attachment=False,
        now=115,
    )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content="Different https://example.com/drop",
        has_attachment=False,
        now=120,
    )

    assert result.matched is False
    assert result.channel_ids == frozenset({12})


def test_message_burst_tracker_ignores_old_events():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)
    content = "Claim https://example.com/drop"

    tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=10,
        content=content,
        has_attachment=False,
        now=100,
    )
    tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=11,
        content=content,
        has_attachment=False,
        now=110,
    )
    result = tracker.record(
        guild_id=100,
        user_id=1,
        channel_id=12,
        content=content,
        has_attachment=False,
        now=131,
    )

    assert result.matched is False
    assert result.channel_ids == frozenset({11, 12})


@pytest.mark.performance
def test_message_burst_tracker_records_many_unique_messages_quickly():
    tracker = MessageBurstTracker(window_seconds=30, channel_count=3)
    started = time.perf_counter()

    for index in range(10_000):
        tracker.record(
            guild_id=100,
            user_id=1,
            channel_id=10 + (index % 50),
            content=f"Claim https://example.com/drop/{index}",
            has_attachment=False,
            now=100 + (index * 0.01),
        )

    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
