from dataclasses import replace

import pytest

from antiscam_bot.detectors import BurstResult, ContentSignal, DetectorResult
from antiscam_bot.models import GuildMode
from antiscam_bot.scoring import (
    DetectorHealth,
    ScoreInput,
    aggregate_detector_results,
    decide_action,
)


def test_metadata_only_never_bans(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals=set(),
            metadata_reasons=["burst"],
            reasons=["burst"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"
    assert decision.confidence == "high"


def test_single_ocr_content_signal_does_not_ban(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=95,
            content_signals={ContentSignal.OCR_CRYPTO_GIVEAWAY},
            metadata_reasons=[],
            reasons=["ocr"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"


def test_ocr_plus_qr_can_ban_in_healthy_production(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=90,
            content_signals={
                ContentSignal.OCR_CRYPTO_GIVEAWAY,
                ContentSignal.QR_SUSPICIOUS_DOMAIN,
            },
            metadata_reasons=[],
            reasons=["ocr_crypto_giveaway", "qr_suspicious_domain"],
            detector_names={"ocr_terms", "qr_domains"},
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "ban_delete_log"
    assert decision.detector_names == frozenset({"ocr_terms", "qr_domains"})


def test_degraded_ocr_caps_to_log_unless_exact_fixture(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    health = DetectorHealth.all_healthy().with_degraded("ocr")
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={
                ContentSignal.OCR_CRYPTO_GIVEAWAY,
                ContentSignal.QR_SUSPICIOUS_DOMAIN,
            },
            metadata_reasons=[],
            reasons=["ocr", "qr"],
        ),
        guild,
        health,
    )

    assert decision.action == "log"


def test_log_only_mode_does_not_delete_or_ban(make_guild_config):
    guild = make_guild_config(mode=GuildMode.LOG_ONLY)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
            metadata_reasons=[],
            reasons=["exact_fixture_match"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"


def test_production_mode_requires_allowlisted_guild(make_guild_config):
    guild = replace(
        make_guild_config(mode=GuildMode.PRODUCTION, production=True),
        production_allowed=False,
    )
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
            metadata_reasons=[],
            reasons=["exact_fixture_match"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"
    assert "production_not_allowed" in decision.gate_reasons


def test_quarantine_mode_deletes_and_logs_without_ban(make_guild_config):
    guild = make_guild_config(mode=GuildMode.QUARANTINE, quarantine=True)
    decision = decide_action(
        ScoreInput(
            score=90,
            content_signals={
                ContentSignal.OCR_BRAND_IMPERSONATION,
                ContentSignal.QR_SUSPICIOUS_DOMAIN,
            },
            metadata_reasons=[],
            reasons=["brand", "qr"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "quarantine"


def test_quarantine_mode_requires_allowlisted_guild(make_guild_config):
    guild = replace(
        make_guild_config(mode=GuildMode.QUARANTINE, quarantine=True),
        quarantine_allowed=False,
    )
    decision = decide_action(
        ScoreInput(
            score=90,
            content_signals={
                ContentSignal.OCR_BRAND_IMPERSONATION,
                ContentSignal.QR_SUSPICIOUS_DOMAIN,
            },
            metadata_reasons=[],
            reasons=["brand", "qr"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"
    assert "quarantine_not_allowed" in decision.gate_reasons


def test_high_threshold_is_inclusive_for_production_ban(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=guild.thresholds.high_score,
            content_signals={
                ContentSignal.OCR_BRAND_IMPERSONATION,
                ContentSignal.VISIBLE_SUSPICIOUS_URL,
            },
            metadata_reasons=[],
            reasons=["brand", "url"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "ban_delete_log"
    assert decision.confidence == "high"


def test_one_below_high_threshold_logs_medium_confidence(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=guild.thresholds.high_score - 1,
            content_signals={
                ContentSignal.OCR_BRAND_IMPERSONATION,
                ContentSignal.VISIBLE_SUSPICIOUS_URL,
            },
            metadata_reasons=[],
            reasons=["brand", "url"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"
    assert decision.confidence == "medium"


def test_medium_threshold_is_inclusive_for_logging(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=guild.thresholds.medium_score,
            content_signals=set(),
            metadata_reasons=["burst"],
            reasons=["burst"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "log"
    assert decision.confidence == "medium"


def test_below_medium_threshold_takes_no_action(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=guild.thresholds.medium_score - 1,
            content_signals={ContentSignal.OCR_CRYPTO_GIVEAWAY},
            metadata_reasons=[],
            reasons=["ocr"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "none"
    assert decision.confidence == "low"


def test_exact_fixture_can_ban_when_all_health_is_good(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
            metadata_reasons=[],
            reasons=["exact_fixture_match"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "ban_delete_log"


def test_orb_verified_fixture_can_ban_when_all_health_is_good(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=95,
            content_signals={ContentSignal.ORB_VERIFIED_NEAR_FIXTURE},
            metadata_reasons=[],
            reasons=["near_fixture_phash"],
        ),
        guild,
        DetectorHealth.all_healthy(),
    )

    assert decision.action == "ban_delete_log"


def test_exact_fixture_with_degraded_ocr_gets_delete_log_not_ban(make_guild_config):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
            metadata_reasons=[],
            reasons=["exact_fixture_match"],
        ),
        guild,
        DetectorHealth.all_healthy().with_degraded("ocr"),
    )

    assert decision.action == "delete_log"
    assert "degraded_health" in decision.gate_reasons


@pytest.mark.parametrize(
    "component",
    ["hashing", "persistence", "evidence_logging", "preflight"],
)
def test_exact_fixture_stays_log_only_when_delete_log_safety_is_degraded(
    make_guild_config,
    component,
):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
            metadata_reasons=[],
            reasons=["exact_fixture_match"],
        ),
        guild,
        DetectorHealth.all_healthy().with_degraded(component),
    )

    assert decision.action == "log"


@pytest.mark.parametrize("component", ["qr", "queue"])
def test_non_fixture_degraded_health_caps_high_confidence_to_log(
    make_guild_config,
    component,
):
    guild = make_guild_config(mode=GuildMode.PRODUCTION, production=True)
    decision = decide_action(
        ScoreInput(
            score=100,
            content_signals={
                ContentSignal.OCR_BRAND_IMPERSONATION,
                ContentSignal.QR_SUSPICIOUS_DOMAIN,
            },
            metadata_reasons=[],
            reasons=["brand", "qr"],
        ),
        guild,
        DetectorHealth.all_healthy().with_degraded(component),
    )

    assert decision.action == "log"
    assert "degraded_health" in decision.gate_reasons


def test_score_input_rejects_metadata_content_signal():
    with pytest.raises(ValueError, match="metadata-only"):
        ScoreInput(
            score=100,
            content_signals={ContentSignal.METADATA_BURST},
            metadata_reasons=[],
            reasons=[],
        )


def test_score_input_owns_immutable_collection_copies():
    reasons = ["ocr"]
    metadata_reasons = ["burst"]
    content_signals = {ContentSignal.OCR_CRYPTO_GIVEAWAY}

    score_input = ScoreInput(
        score=50,
        content_signals=content_signals,
        metadata_reasons=metadata_reasons,
        reasons=reasons,
    )
    reasons.append("mutated")
    metadata_reasons.append("mutated")
    content_signals.add(ContentSignal.QR_SUSPICIOUS_DOMAIN)

    assert score_input.reasons == frozenset({"ocr"})
    assert score_input.metadata_reasons == frozenset({"burst"})
    assert score_input.content_signals == frozenset({ContentSignal.OCR_CRYPTO_GIVEAWAY})


@pytest.mark.parametrize("score", [-1, 101, True, 1.5])
def test_score_input_rejects_invalid_scores(score):
    with pytest.raises(ValueError, match="score"):
        ScoreInput(score=score, content_signals=set(), metadata_reasons=[], reasons=[])


def test_detector_health_rejects_unknown_component():
    with pytest.raises(ValueError, match="unknown health component"):
        DetectorHealth.all_healthy().with_degraded("magic")


def test_aggregate_detector_results_caps_score_and_separates_metadata():
    result = aggregate_detector_results(
        [
            DetectorResult(
                score=80,
                reasons={"ocr"},
                content_signals={ContentSignal.OCR_CRYPTO_GIVEAWAY},
                detector_names={"ocr_terms"},
            ),
            BurstResult(
                matched=True,
                score=30,
                reasons={"burst"},
                content_signals=set(),
                detector_names={"burst_tracker"},
                channel_ids={10, 11, 12},
                metadata_reasons={"burst"},
            ),
        ]
    )

    assert result.score == 100
    assert result.reasons == frozenset({"ocr", "burst"})
    assert result.metadata_reasons == frozenset({"burst"})
    assert result.content_signals == frozenset({ContentSignal.OCR_CRYPTO_GIVEAWAY})
