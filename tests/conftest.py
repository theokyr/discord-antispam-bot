import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from antiscam_bot.config import load_defaults  # noqa: E402
from antiscam_bot.models import GuildConfig, GuildMode, OcrConfig  # noqa: E402


@pytest.fixture
def make_app_config():
    def _make_app_config():
        return load_defaults("config/defaults.toml")

    return _make_app_config


@pytest.fixture
def make_guild_config(make_app_config):
    def _make_guild_config(
        mode=GuildMode.LOG_ONLY,
        production=False,
        quarantine=False,
        ocr_enabled=True,
    ):
        if mode is GuildMode.PRODUCTION:
            production = True
        elif mode is GuildMode.QUARANTINE:
            quarantine = True
        elif production:
            mode = GuildMode.PRODUCTION
        elif quarantine:
            mode = GuildMode.QUARANTINE
        if production and quarantine:
            raise ValueError("guild config cannot be both production and quarantine")

        cfg = make_app_config()
        return GuildConfig(
            guild_id=1,
            mode=mode,
            mod_log_channel_id=cfg.mod_log_channel_id,
            quarantine_channel_id=cfg.quarantine_channel_id,
            thresholds=cfg.thresholds,
            ocr=OcrConfig(enabled=ocr_enabled),
            burst=cfg.burst,
            queue=cfg.queue,
            limits=cfg.limits,
            production_allowed=production,
            quarantine_allowed=quarantine,
        )

    return _make_guild_config
