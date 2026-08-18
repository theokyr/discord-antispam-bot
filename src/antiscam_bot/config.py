from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import tomllib

from .models import (
    BurstConfig,
    GuildConfig,
    GuildMode,
    LimitsConfig,
    OcrConfig,
    QueueConfig,
    Thresholds,
)


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "defaults.toml"
_VALID_MODE_VALUES = frozenset(mode.value for mode in GuildMode)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class AppConfig:
    default_mode: GuildMode
    production_guild_ids: frozenset[int]
    quarantine_allowed_guild_ids: frozenset[int]
    config_admin_user_ids: frozenset[int]
    config_admin_role_ids: frozenset[int]
    mod_log_channel_id: int
    quarantine_channel_id: int
    thresholds: Thresholds
    ocr: OcrConfig
    burst: BurstConfig
    queue: QueueConfig
    limits: LimitsConfig
    trusted_role_ids: frozenset[int] = frozenset()
    ignored_channel_ids: frozenset[int] = frozenset()

    def for_guild(self, guild_id: int) -> GuildConfig:
        mode = self.default_mode
        if mode == GuildMode.PRODUCTION and guild_id not in self.production_guild_ids:
            mode = GuildMode.LOG_ONLY
        elif mode == GuildMode.QUARANTINE and guild_id not in self.quarantine_allowed_guild_ids:
            mode = GuildMode.LOG_ONLY
        return GuildConfig(
            guild_id=guild_id,
            mode=mode,
            mod_log_channel_id=self.mod_log_channel_id,
            quarantine_channel_id=self.quarantine_channel_id,
            thresholds=self.thresholds,
            ocr=self.ocr,
            burst=self.burst,
            queue=self.queue,
            limits=self.limits,
            production_allowed=guild_id in self.production_guild_ids,
            quarantine_allowed=guild_id in self.quarantine_allowed_guild_ids,
            trusted_role_ids=self.trusted_role_ids,
            ignored_channel_ids=self.ignored_channel_ids,
        )


def _ids(values: Iterable[int]) -> frozenset[int]:
    return frozenset(int(value) for value in values)


def load_defaults(path: str | Path = _DEFAULT_CONFIG_PATH) -> AppConfig:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    scopes = raw.get("scopes", {})
    return AppConfig(
        default_mode=GuildMode(raw["bot"]["default_mode"]),
        production_guild_ids=_ids(raw["bot"]["production_guild_ids"]),
        quarantine_allowed_guild_ids=_ids(raw["bot"]["quarantine_allowed_guild_ids"]),
        config_admin_user_ids=_ids(raw["bot"]["config_admin_user_ids"]),
        config_admin_role_ids=_ids(raw["bot"]["config_admin_role_ids"]),
        mod_log_channel_id=int(raw["channels"]["mod_log_channel_id"]),
        quarantine_channel_id=int(raw["channels"]["quarantine_channel_id"]),
        thresholds=Thresholds(**raw["thresholds"]),
        ocr=OcrConfig(**raw.get("ocr", {"enabled": False})),
        burst=BurstConfig(**raw["burst"]),
        queue=QueueConfig(**raw["queue"]),
        limits=LimitsConfig(**raw["limits"]),
        trusted_role_ids=_ids(scopes.get("trusted_role_ids", [])),
        ignored_channel_ids=_ids(scopes.get("ignored_channel_ids", [])),
    )


def validate_runtime_update(config: AppConfig, guild_id: int, key: str, value: str) -> ValidationResult:
    if key != "mode":
        return ValidationResult(False, f"unknown runtime config key: {key}")
    if value not in _VALID_MODE_VALUES:
        return ValidationResult(False, f"invalid mode: {value}")
    if value == GuildMode.PRODUCTION.value and guild_id not in config.production_guild_ids:
        return ValidationResult(False, "guild is not in production_guild_ids")
    if value == GuildMode.QUARANTINE.value and guild_id not in config.quarantine_allowed_guild_ids:
        return ValidationResult(False, "guild is not in quarantine_allowed_guild_ids")
    return ValidationResult(True)
