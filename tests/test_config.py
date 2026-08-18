from dataclasses import replace
from pathlib import Path

import pytest

from antiscam_bot.config import load_defaults, validate_runtime_update
from antiscam_bot.models import (
    BurstConfig,
    GuildMode,
    LimitsConfig,
    OcrConfig,
    QueueConfig,
    Thresholds,
)


def _config_with(**changes):
    return replace(load_defaults("config/defaults.toml"), **changes)


def test_load_defaults_uses_repo_default_config_without_path():
    cfg = load_defaults()
    assert cfg.default_mode is GuildMode.LOG_ONLY
    assert cfg.ocr.enabled is False
    assert cfg.limits.max_image_bytes == 8_388_608


def test_defaults_are_log_only_for_unknown_guild():
    cfg = load_defaults("config/defaults.toml")
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.mode is GuildMode.LOG_ONLY
    assert guild_cfg.ocr.enabled is False


def test_load_defaults_can_enable_ocr_from_config(tmp_path):
    config_path = tmp_path / "defaults.toml"
    config_text = Path("config/defaults.toml").read_text()
    config_text = config_text.replace("enabled = false", "enabled = true", 1)
    config_path.write_text(config_text)

    cfg = load_defaults(config_path)

    assert cfg.ocr.enabled is True
    assert cfg.for_guild(123).ocr.enabled is True


def test_quarantine_requires_allowlisted_guild():
    cfg = load_defaults("config/defaults.toml")
    result = validate_runtime_update(cfg, guild_id=123, key="mode", value="quarantine")
    assert result.ok is False
    assert "quarantine_allowed_guild_ids" in result.error


def test_production_requires_allowlisted_guild():
    cfg = load_defaults("config/defaults.toml")
    result = validate_runtime_update(cfg, guild_id=123, key="mode", value="production")
    assert result.ok is False
    assert "production_guild_ids" in result.error


def test_allowed_quarantine_mode_update_succeeds():
    cfg = _config_with(quarantine_allowed_guild_ids=frozenset({123}))
    result = validate_runtime_update(cfg, guild_id=123, key="mode", value="quarantine")
    assert result.ok is True
    assert result.error == ""


def test_allowed_production_mode_update_succeeds():
    cfg = _config_with(production_guild_ids=frozenset({123}))
    result = validate_runtime_update(cfg, guild_id=123, key="mode", value="production")
    assert result.ok is True
    assert result.error == ""


def test_invalid_mode_string_is_rejected():
    cfg = load_defaults("config/defaults.toml")
    result = validate_runtime_update(cfg, guild_id=123, key="mode", value="disabled")
    assert result.ok is False
    assert "invalid mode" in result.error


def test_unknown_runtime_update_key_is_rejected():
    cfg = load_defaults("config/defaults.toml")
    result = validate_runtime_update(cfg, guild_id=123, key="threshold", value="10")
    assert result.ok is False
    assert "unknown runtime config key" in result.error


def test_default_production_is_clamped_for_quarantine_only_guild():
    cfg = _config_with(
        default_mode=GuildMode.PRODUCTION,
        production_guild_ids=frozenset(),
        quarantine_allowed_guild_ids=frozenset({123}),
    )
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.mode is GuildMode.LOG_ONLY


def test_default_quarantine_is_clamped_for_production_only_guild():
    cfg = _config_with(
        default_mode=GuildMode.QUARANTINE,
        production_guild_ids=frozenset({123}),
        quarantine_allowed_guild_ids=frozenset(),
    )
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.mode is GuildMode.LOG_ONLY


def test_allowlisted_production_guild_inherits_production_default():
    cfg = _config_with(
        default_mode=GuildMode.PRODUCTION,
        production_guild_ids=frozenset({123}),
    )
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.mode is GuildMode.PRODUCTION


def test_allowlisted_quarantine_guild_inherits_quarantine_default():
    cfg = _config_with(
        default_mode=GuildMode.QUARANTINE,
        quarantine_allowed_guild_ids=frozenset({123}),
    )
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.mode is GuildMode.QUARANTINE


def test_limits_flow_into_guild_config():
    cfg = load_defaults("config/defaults.toml")
    guild_cfg = cfg.for_guild(123)
    assert guild_cfg.limits.max_image_bytes == 8_388_608
    assert guild_cfg.limits.max_image_pixels == 12_000_000


def test_load_defaults_flows_static_scopes_into_guild_config(tmp_path):
    config_path = tmp_path / "defaults.toml"
    config_text = Path("config/defaults.toml").read_text()
    config_text = config_text.replace("trusted_role_ids = []", "trusted_role_ids = [7]")
    config_text = config_text.replace("ignored_channel_ids = []", "ignored_channel_ids = [8]")
    config_path.write_text(config_text)

    cfg = load_defaults(config_path)
    guild_cfg = cfg.for_guild(123)

    assert guild_cfg.trusted_role_ids == frozenset({7})
    assert guild_cfg.ignored_channel_ids == frozenset({8})


def test_make_guild_config_defaults_to_log_only(make_guild_config):
    guild_cfg = make_guild_config()
    assert guild_cfg.mode is GuildMode.LOG_ONLY
    assert guild_cfg.production_allowed is False
    assert guild_cfg.quarantine_allowed is False


def test_make_guild_config_production_request_is_consistent(make_guild_config):
    guild_cfg = make_guild_config(production=True)
    assert guild_cfg.mode is GuildMode.PRODUCTION
    assert guild_cfg.production_allowed is True
    assert guild_cfg.quarantine_allowed is False


def test_make_guild_config_quarantine_request_is_consistent(make_guild_config):
    guild_cfg = make_guild_config(quarantine=True)
    assert guild_cfg.mode is GuildMode.QUARANTINE
    assert guild_cfg.production_allowed is False
    assert guild_cfg.quarantine_allowed is True


def test_threshold_scores_must_be_ordered():
    with pytest.raises(ValueError, match="medium_score"):
        Thresholds(
            medium_score=90,
            high_score=80,
            max_phash_distance=10,
            max_orb_distance=48,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("medium_score", -1),
        ("high_score", 101),
    ],
)
def test_threshold_scores_must_be_in_sane_range(field, value):
    values = {
        "medium_score": 50,
        "high_score": 85,
        "max_phash_distance": 10,
        "max_orb_distance": 48,
    }
    values[field] = value
    with pytest.raises(ValueError, match=field):
        Thresholds(**values)


@pytest.mark.parametrize("field", ["max_phash_distance", "max_orb_distance"])
def test_threshold_hash_distances_must_be_non_negative(field):
    values = {
        "medium_score": 50,
        "high_score": 85,
        "max_phash_distance": 10,
        "max_orb_distance": 48,
    }
    values[field] = -1
    with pytest.raises(ValueError, match=field):
        Thresholds(**values)


@pytest.mark.parametrize("field", ["channel_count", "window_seconds"])
def test_burst_positive_fields_must_be_positive(field):
    values = {
        "enabled": True,
        "channel_count": 3,
        "window_seconds": 30,
        "max_hash_distance": 6,
    }
    values[field] = 0
    with pytest.raises(ValueError, match=field):
        BurstConfig(**values)


def test_burst_max_hash_distance_must_be_non_negative():
    with pytest.raises(ValueError, match="max_hash_distance"):
        BurstConfig(
            enabled=True,
            channel_count=3,
            window_seconds=30,
            max_hash_distance=-1,
        )


@pytest.mark.parametrize("enabled", [1, "false", None])
def test_ocr_enabled_must_be_bool(enabled):
    with pytest.raises(ValueError, match="enabled"):
        OcrConfig(enabled=enabled)


@pytest.mark.parametrize(
    "field",
    [
        "max_size",
        "max_global_workers",
        "max_per_guild_workers",
        "image_timeout_seconds",
        "ocr_timeout_seconds",
    ],
)
def test_queue_worker_counts_and_timeouts_must_be_positive(field):
    values = {
        "max_size": 100,
        "max_global_workers": 2,
        "max_per_guild_workers": 1,
        "image_timeout_seconds": 10,
        "ocr_timeout_seconds": 20,
    }
    values[field] = 0
    with pytest.raises(ValueError, match=field):
        QueueConfig(**values)


@pytest.mark.parametrize("field", ["max_image_bytes", "max_image_pixels"])
def test_image_limits_must_be_positive(field):
    values = {
        "max_image_bytes": 8_388_608,
        "max_image_pixels": 12_000_000,
    }
    values[field] = 0
    with pytest.raises(ValueError, match=field):
        LimitsConfig(**values)
